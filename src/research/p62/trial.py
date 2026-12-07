"""One-shot, bounded unattended paper trial with an independently readable health journal."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from decimal import Context, localcontext
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from time import monotonic

from ..p61.pit import utc
from .operations import _liquidate, _mark, _performance
from .paper import OPENING, PaperAccount

_SCHEMA = "p62-unattended-health-v1"
_MAX_CLOCK_DRIFT = 1.0
_MAX_ACTION_GAP = 2.0
_MAX_MARK_ATTEMPTS = 3
_MARK_RETRY_DELAY = 0.35
_RETRY_MARK = {
    "market-transport", "market-stale-book", "market-missing-book",
    "mark-predates-last-settlement", "mark-insufficient-bid-depth",
}


class TrialStop(RuntimeError):
    """A safe stop: do not continue through the next paper action."""


class TrialLocked(RuntimeError):
    """A different process currently owns the trial or ledger lock."""


def _normalized(path):
    path = Path(path).absolute()
    if path.resolve() != path:
        raise ValueError("linked trial paths are not permitted")
    return path


@contextmanager
def _os_lock(lock_path, *, create=True):
    path = _normalized(lock_path)
    if not create and not path.exists():
        yield
        return
    handle = path.open("a+b" if create else "r+b")
    try:
        if os.name == "nt":
            import msvcrt

            def acquire():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

        else:
            import fcntl

            def acquire():
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

        try:
            acquire()
        except OSError as exc:
            raise TrialLocked("paper-process-lock-held") from exc
        try:
            yield
        finally:
            release()
    finally:
        handle.close()


def _lock_path(path):
    path = _normalized(path)
    return path.with_name(path.name + ".lock")


def paper_process_lock(account_path):
    """Used by every paper CLI mutation entry point; never delete a lock file."""
    return _os_lock(_lock_path(account_path))


class _Guard:
    def __init__(self, clock, steady, sleep, max_seconds):
        self._clock = clock
        self._steady = steady
        self._sleep = sleep
        self._seconds = max_seconds
        self._start = self._sample()
        self._last = self._start

    def _sample(self):
        try:
            wall = self._clock()
            utc(wall)
            steady = self._steady()
            if not math.isfinite(steady):
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise TrialStop("invalid-trial-clock") from exc
        return wall, steady

    def _check(self, expected):
        wall, steady = self._sample()
        wall_delta = (wall - self._last[0]).total_seconds()
        steady_delta = steady - self._last[1]
        if min(wall_delta, steady_delta) < 0:
            raise TrialStop("trial-clock-regressed")
        elapsed_wall = (wall - self._start[0]).total_seconds()
        elapsed_steady = steady - self._start[1]
        if max(abs(wall_delta - steady_delta), abs(elapsed_wall - elapsed_steady)) > _MAX_CLOCK_DRIFT:
            raise TrialStop("trial-clock-discrepancy")
        if max(wall_delta, steady_delta) > expected + _MAX_ACTION_GAP:
            raise TrialStop("trial-suspend-or-overrun")
        remaining = self._seconds - max(elapsed_wall, elapsed_steady)
        if remaining <= 0:
            raise TrialStop("trial-time-limit")
        self._last = wall, steady
        return wall, remaining

    @property
    def elapsed_ms(self):
        return int((self._last[1] - self._start[1]) * 1000)

    def clock(self):
        return self._check(0)[0]

    def fits(self, seconds):
        return self._check(0)[1] > seconds

    def action(self, fn, *args, budget, **kwargs):
        if not self.fits(budget):
            raise TrialStop("trial-time-limit")
        try:
            return fn(*args, **kwargs)
        finally:
            # Do not allow a stale callback to produce a decision or settlement.
            self._check(budget)

    def sleep(self, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise TrialStop("invalid-trial-sleep")
        self.action(self._sleep, seconds, budget=seconds)


class _GuardedSpot:
    def __init__(self, spot, guard):
        self.spot, self.guard = spot, guard

    def candles(self, symbol):
        return self.guard.action(self.spot.candles, symbol, budget=10)

    def top(self, symbol):
        return self.guard.action(self.spot.top, symbol, budget=10)


class _GuardedAccount:
    def __init__(self, account, guard):
        self.account, self.guard = account, guard

    def status(self):
        return self.guard.action(self.account.status, budget=1)

    def decide(self, *args, **kwargs):
        return self.guard.action(self.account.decide, *args, budget=1, **kwargs)

    def advance(self, *args, **kwargs):
        return self.guard.action(self.account.advance, *args, budget=1, **kwargs)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _event_hash(previous, kind, at, data):
    return _hash(_json([previous, kind, at, data]))


def _connect(path, *, read_only=False):
    return sqlite3.connect(
        path.as_uri() + ("?mode=ro" if read_only else "?mode=rw"), uri=True, timeout=2,
    )


def _create_health(path):
    # Reserve exactly a new path; even an interrupted initialization is not reusable.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    db = _connect(path)
    try:
        db.execute("PRAGMA synchronous=FULL")
        with db:
            db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute(
                "CREATE TABLE events (seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, "
                "at TEXT NOT NULL, body TEXT NOT NULL, digest TEXT NOT NULL)"
            )
            db.executemany("INSERT INTO meta VALUES (?,?)", (
                ("schema", _SCHEMA), ("tail", _json([0, _hash(_SCHEMA)])),
            ))
    except BaseException:
        db.close()
        raise
    return db


def _append(db, kind, at, value):
    with db:
        db.execute("BEGIN IMMEDIATE")
        seq, digest = json.loads(db.execute("SELECT value FROM meta WHERE key='tail'").fetchone()[0])
        payload = _json(value)
        stamp = at.isoformat()
        root = _event_hash(digest, kind, stamp, payload)
        db.execute("INSERT INTO events VALUES (?,?,?,?,?)", (seq + 1, kind, stamp, payload, root))
        db.execute("UPDATE meta SET value=? WHERE key='tail'", (_json([seq + 1, root]),))


def _read_health(db):
    if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        raise ValueError("paper health SQLite check failed")
    meta = dict(db.execute("SELECT key,value FROM meta"))
    if meta.get("schema") != _SCHEMA or set(meta) != {"schema", "tail"}:
        raise ValueError("paper health schema mismatch")
    out = {
        "state": "unfinished", "cycles_started": 0, "cycles_completed": 0,
        "counts": {}, "open_cycle": None, "stop_reason": None, "latest_cycle": None,
        "opening": None, "last_reconciled": None, "pending_manual_reconciliation": False,
        "stop_utc": None, "stop_elapsed_ms": None,
    }
    digest = _hash(_SCHEMA)
    rows = 0
    final = False
    previous_at = None
    previous_elapsed = 0
    for seq, kind, at, body, chain in db.execute(
        "SELECT seq,kind,at,body,digest FROM events ORDER BY seq"
    ):
        rows += 1
        digest = _event_hash(digest, kind, at, body)
        value = json.loads(body)
        when = datetime.fromisoformat(at)
        utc(when)
        if seq != rows or chain != digest or final or (previous_at is not None and when < previous_at):
            raise ValueError("paper health chain mismatch")
        elapsed = value.get("elapsed_ms")
        if type(elapsed) is not int or not previous_elapsed <= elapsed < 3_600_000:
            raise ValueError("invalid trial elapsed clock")
        previous_at, previous_elapsed = when, elapsed
        value["utc"] = at
        if kind == "opening" and rows == 1:
            out["opening"] = value
        elif kind == "cycle-start" and out["opening"] is not None and out["open_cycle"] is None:
            out["cycles_started"] += 1
            if out["cycles_started"] > 40 or value["cycle"] != out["cycles_started"]:
                raise ValueError("invalid trial cycle sequence")
            out["open_cycle"] = value
        elif kind == "cycle-complete" and out["open_cycle"] is not None:
            if value["cycle"] != out["open_cycle"]["cycle"]:
                raise ValueError("invalid trial cycle completion")
            out["cycles_completed"] += 1
            out["counts"] = value["counts"]
            out["open_cycle"] = None
            out["latest_cycle"] = value
            out["last_reconciled"] = value
        elif kind == "trial-stop":
            final = True
            out["stop_reason"] = value["reason"]
            out["stop_utc"] = at
            out["stop_elapsed_ms"] = elapsed
            out["state"] = "finished" if out["open_cycle"] is None else "interrupted-cycle"
        else:
            raise ValueError("invalid paper health event sequence")
    if meta["tail"] != _json([rows, digest]):
        raise ValueError("paper health tail mismatch")
    out["health_sha256"] = digest
    # An unmatched cycle may have mutated the ledger after its last durable witness.
    last = out["last_reconciled"] or out["opening"] or {}
    out["pending_manual_reconciliation"] = out["open_cycle"] is not None or bool(last.get("pending"))
    return out


def trial_status(health_path):
    """Read status without opening or repairing the execution ledger."""
    try:
        path = _normalized(health_path)
        if not path.exists():
            return {"state": "absent"}
        if not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("invalid trial health file")
        db = _connect(path, read_only=True)
        try:
            db.execute("BEGIN")
            status = _read_health(db)
        finally:
            db.close()
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return {"state": "corrupt", "reason": "health-journal-integrity-failure"}
    if status["state"] == "unfinished":
        try:
            with _os_lock(_lock_path(path), create=False):
                pass
        except TrialLocked:
            status["state"] = "active"
        except (OSError, ValueError):
            return {"state": "corrupt", "reason": "health-lock-integrity-failure"}
    return status


def _account_status(path, guard):
    def read():
        with PaperAccount(path) as account:
            return account.status()
    return guard.action(read, budget=2)


def _witness(state):
    return {
        "journal_rows": state["journal_rows"],
        "journal_sha256": state["journal_sha256"],
        "cash": str(state["balance"].cash), "units": str(state["balance"].units),
        "pending": None if state["pending"] is None else state["pending"].decision_id,
    }


def _mark_retry(spot, guard, state, previous=None):
    attempts = []
    for _ in range(_MAX_MARK_ATTEMPTS):
        book, issue = _mark(spot, guard.clock, state, previous)
        attempts.append(issue or "accepted")
        if issue not in _RETRY_MARK or len(attempts) == _MAX_MARK_ATTEMPTS:
            break
        if not guard.fits(10 + _MARK_RETRY_DELAY):
            break
        guard.sleep(_MARK_RETRY_DELAY)
    if book is None:
        return None, issue, attempts
    with localcontext(Context(prec=64)):
        balance = state["balance"]
        equity = _liquidate(balance.cash, balance.units, book.bid)
    return {"book": book, "liquidation_equity": equity}, issue, attempts


def _cycle(path, spot, run_once, guard, previous):
    def execute():
        with PaperAccount(path) as account:
            limited = _GuardedAccount(account, guard)
            if limited.status() != previous:
                raise ValueError("paper ledger changed between trial cycles")
            return run_once(limited, spot, guard.clock, guard.sleep)
    # run_once has its own nested guarded actions; it must not be measured as
    # one opaque blocking action or a valid 10-second fill window could look like suspend.
    guard.clock()
    result = execute()
    guard.clock()
    state = _account_status(path, guard)
    if state != result["account"]:
        raise ValueError("trial ledger failed independent reopen")
    decision = state["last_decision"] if state["last_decision"] != previous["last_decision"] else None
    settlement = state["last_event"] if state["last_event"] != previous["last_event"] else None
    added = int(decision is not None) + int(settlement is not None)
    if state["journal_rows"] - previous["journal_rows"] != added:
        raise ValueError("unexpected trial ledger growth")
    if not added and state["journal_sha256"] != previous["journal_sha256"]:
        raise ValueError("unexpected trial journal digest mutation")
    return state, decision, settlement


def _mark_witness(mark, issue, attempts):
    status = {"issue": issue, "attempts": len(attempts), "attempt_reasons": attempts, "equity": None}
    if mark is None:
        return status
    b = mark["book"]
    return status | {
        "equity": str(mark["liquidation_equity"]),
        "event_at": b.event_at.isoformat(), "received_at": b.received_at.isoformat(),
        "available_at": b.available_at.isoformat(),
        "bid": str(b.bid), "ask": str(b.ask), "bid_size": str(b.bid_size), "ask_size": str(b.ask_size),
    }


def unattended_trial(
    account_path, health_path, spot, run_once, clock, sleep, *, steps=40,
    interval_seconds=65, max_seconds=3600, steady_clock=monotonic,
    require_fresh_account=False,
):
    """One health path, one local paper run; an interrupted cycle never resumes."""
    if any(type(x) is not int for x in (steps, interval_seconds, max_seconds)):
        raise ValueError("trial limits must be integers")
    if not 1 <= steps <= 40 or not 0 <= interval_seconds <= 120 or not 1 <= max_seconds <= 3600:
        raise ValueError("trial limits out of bounds")
    account_path, health_path = map(_normalized, (account_path, health_path))
    if len({account_path, health_path, _lock_path(account_path), _lock_path(health_path)}) != 4:
        raise ValueError("trial paths must be distinct")
    if health_path.exists():
        raise FileExistsError("one-shot trial health path already exists")
    guard = _Guard(clock, steady_clock, sleep, max_seconds)
    gated = _GuardedSpot(spot, guard)
    counts = Counter()
    marks = []
    state = opening = terminal = None
    opening_issue = None
    cycles = 0
    reason = "completed"
    completed_at = guard.clock()
    with paper_process_lock(account_path), _os_lock(_lock_path(health_path)):
        if require_fresh_account and account_path.exists():
            raise FileExistsError("one-shot paper trial account already exists")
        guard.clock()
        db = _create_health(health_path)
        try:
            state = _account_status(account_path, guard)
            if state["pending"] is not None:
                # Do not auto-resume any pre-existing intent in a new unattended run.
                completed_at = guard.clock()
                guard.action(
                    _append, db, "opening", completed_at,
                    _witness(state) | {"elapsed_ms": guard.elapsed_ms}, budget=1,
                )
                raise TrialStop("trial-existing-pending")
            opening, opening_issue, attempts = _mark_retry(gated, guard, state)
            completed_at = guard.clock()
            guard.action(
                _append, db, "opening", completed_at,
                _witness(state) | {
                    "mark": _mark_witness(opening, opening_issue, attempts), "elapsed_ms": guard.elapsed_ms,
                }, budget=1,
            )
            counts["opening_mark_attempts"] = len(attempts)
            if opening is not None:
                marks.append(opening)
            for index in range(1, steps + 1):
                # Logging/valuation can require two extra seconds beyond data call.
                if not guard.fits(15):
                    raise TrialStop("trial-time-limit")
                start_at = guard.clock()
                guard.action(
                    _append, db, "cycle-start", start_at,
                    {"cycle": index, "elapsed_ms": guard.elapsed_ms} | _witness(state), budget=1,
                )
                completed_at = start_at
                state, decision, settlement = _cycle(account_path, gated, run_once, guard, state)
                terminal, issue, attempts = _mark_retry(
                    gated, guard, state, marks[-1]["book"] if marks else None,
                )
                if terminal is not None:
                    marks.append(terminal)
                    counts["valid_mark"] += 1
                else:
                    counts["mark_unavailable:" + issue] += 1
                counts["mark_attempts"] += len(attempts)
                counts["reconciled_steps"] += 1
                if decision is not None:
                    counts["new_decisions"] += 1
                    feed = "unavailable" if decision.reason.startswith("market-") else "usable"
                    counts["decision_feed_" + feed] += 1
                    if decision.action == "abstain":
                        counts["abstain:" + decision.reason] += 1
                if settlement is not None:
                    counts["settlement:" + settlement.reason] += 1
                if decision is None and settlement is None:
                    counts["no_duplicate_journal_write"] += 1
                finished_at = guard.clock()
                cycle = _witness(state) | {
                    "cycle": index, "elapsed_ms": guard.elapsed_ms,
                    "decision": None if decision is None else decision.reason,
                    "settlement": None if settlement is None else settlement.reason,
                    "mark": _mark_witness(terminal, issue, attempts), "counts": dict(sorted(counts.items())),
                }
                guard.action(_append, db, "cycle-complete", finished_at, cycle, budget=1)
                completed_at = finished_at
                cycles += 1
                if state["pending"] is not None:
                    raise TrialStop("trial-pending-manual-reconciliation")
                if index < steps:
                    if not guard.fits(interval_seconds + 15):
                        raise TrialStop("trial-time-limit")
                    guard.sleep(interval_seconds)
        except TrialStop as stop:
            reason = str(stop)
        except (ValueError, sqlite3.Error, OSError):
            reason = "trial-integrity-or-io-failure"
        except BaseException:
            reason = "trial-interrupted"
            raise
        finally:
            # Diagnostic-only write; never touches the paper ledger after a stop.
            # Use last validated timestamp rather than consulting a suspect clock.
            try:
                item = db.execute("SELECT at FROM events ORDER BY seq DESC LIMIT 1").fetchone()
                last_written = datetime.fromisoformat(item[0]) if item else completed_at
                _append(db, "trial-stop", max(last_written, completed_at), {
                    "reason": reason, "elapsed_ms": guard.elapsed_ms,
                })
            finally:
                db.close()
    health = trial_status(health_path)
    mark_trustworthy = (
        health.get("state") == "finished" and cycles > 0
        and reason in {"completed", "trial-time-limit"}
    )
    terminal = terminal if mark_trustworthy else None
    return {
        "mode": "unattended-paper-only", "completed_steps": cycles,
        "stop_reason": reason, "account": state, "health": health, "counts": dict(sorted(counts.items())),
        "opening_mark": opening, "opening_mark_issue": opening_issue, "terminal_mark": terminal,
        "performance": _performance(marks, OPENING.cash, opening is not None, terminal is not None),
    }
