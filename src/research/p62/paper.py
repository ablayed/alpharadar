"""Manually supervised, offline-computable paper policy and durable journal."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from pathlib import Path
from typing import Any, Literal, Self

from ..p61.ledger import Balance, Event, Fill, Order, Policy, Quote, Simulator, replay
from ..p61.pit import Baselines, Observation, utc
from .market import Book, Candle, check_book, check_history, visible_history

D = Decimal
SYMBOL = "BTCUSDT"
OPENING = Balance(D("1000"))
EXECUTION = Policy(timedelta(seconds=2), timedelta(seconds=8), D("0.001"))
CLIP = D("0.001")
MAX_NOTIONAL = D("150")
MAX_SPREAD = D("0.002")
SLIPPAGE = D("0.0005")
DEPTH_FRACTION = D("0.1")
TICK = D("0.00000001")
ENTRY = D("0.000001")
EXIT = D("0.000004")
DECAY = D("0.94")
MIN_CANDLES = 4
# Changing policy fields requires an explicit schema/policy upgrade, not silent replay.
CONFIG_ID = "p62-paper-v1:btc:1000:0.001:150:0.002:0.0005:0.1:0.001:2:8:0.94:4:1e-6:4e-6"
_DECISION_ID = re.compile(r"[A-Za-z0-9:_.+\-]{1,96}\Z")
_REASON = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}\Z")


def _reason(value: str | None) -> str | None:
    if value is not None and (not isinstance(value, str) or not _REASON.fullmatch(value)):
        raise ValueError("invalid abstention reason")
    return value


def _json(value: Any) -> str:
    def convert(item: Any) -> str:
        if isinstance(item, datetime):
            utc(item)
            return item.isoformat()
        if isinstance(item, Decimal) and item.is_finite():
            return str(item)
        raise TypeError("noncanonical journal value")

    return json.dumps(value, default=convert, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chain(previous: str, kind: str, key: str, payload: str) -> str:
    return _digest(_json([previous, kind, key, payload]))


def _dt(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    utc(result)
    return result


@dataclass(frozen=True, slots=True)
class Decision:
    decision_id: str
    at: datetime
    action: Literal["buy", "sell", "abstain"]
    reason: str
    quantity: Decimal
    eligible_at: datetime | None = None
    deadline: datetime | None = None
    ewma: Decimal | None = None


@dataclass(frozen=True, slots=True)
class Settlement:
    decision_id: str
    at: datetime
    reason: str
    event: Event | None


@dataclass(slots=True)
class _State:
    balance: Balance = OPENING
    pending: Decision | None = None
    last_decision: Decision | None = None
    last_event: Settlement | None = None
    last_at: datetime | None = None
    digest: str = _digest(CONFIG_ID)
    rows: int = 0


def _decode_decision(raw: dict[str, Any]) -> Decision:
    action = raw["action"]
    if action not in {"buy", "sell", "abstain"}:
        raise ValueError("invalid journal action")
    val = Decision(
        raw["decision_id"], _dt(raw["at"]), action, raw["reason"], D(raw["quantity"]),
        _dt(raw["eligible_at"]) if raw["eligible_at"] is not None else None,
        _dt(raw["deadline"]) if raw["deadline"] is not None else None,
        D(raw["ewma"]) if raw["ewma"] is not None else None,
    )
    if action == "abstain":
        if val.quantity != 0 or val.eligible_at is not None or val.deadline is not None:
            raise ValueError("invalid persisted abstention")
    elif (
        val.quantity != CLIP
        or val.eligible_at != val.at + EXECUTION.delay
        or val.deadline != val.eligible_at + EXECUTION.gap_limit
        or val.ewma is None or not val.ewma.is_finite() or val.ewma < 0
    ):
        raise ValueError("invalid persisted intent")
    return val


def _order(decision: Decision) -> Order:
    if decision.action == "abstain":
        raise ValueError("cannot order an abstention")
    return Order(decision.decision_id, decision.at, decision.action, decision.quantity)


def _decode_event(raw: dict[str, Any], decision: Decision) -> Event:
    order = _order(decision)
    if _json(asdict(order)) != _json(raw["order"]):
        raise ValueError("ledger order differs from decision")
    value = raw["fill"]
    fill = None
    if value is not None:
        if value["order"] != raw["order"]:
            raise ValueError("fill order differs from ledger")
        fill = Fill(order, _dt(value["at"]), D(value["price"]), D(value["fee"]))
    return Event(order, fill, raw["reason"], _dt(raw["resolved_at"]))


class PaperAccount:
    """Single local SQLite journal. Each method owns one atomic transaction."""

    def __init__(self, path: str | Path) -> None:
        self._db = sqlite3.connect(str(path), isolation_level=None, timeout=5.0)
        try:
            self._db.execute("PRAGMA synchronous = FULL")
            with self._transaction():
                existing = {
                    name for (name,) in self._db.execute(
                        "SELECT name FROM sqlite_master WHERE type IN ('table','view','trigger')"
                    )
                }
                if existing and existing != {"paper_meta", "paper_journal"}:
                    raise ValueError("refusing an unrelated or incomplete database")
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS paper_meta "
                    "(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"
                )
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS paper_journal "
                    "(seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, key TEXT NOT NULL, "
                    "body TEXT NOT NULL, digest TEXT NOT NULL, UNIQUE(kind,key))"
                )
                if not existing:
                    self._db.executemany(
                        "INSERT INTO paper_meta VALUES (?,?)",
                        (("configuration", CONFIG_ID), ("tail", _json([0, _digest(CONFIG_ID)]))),
                    )
                self._restore()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._db.commit()
        except BaseException:
            self._db.rollback()
            raise

    def _restore(self) -> _State:
        if self._db.execute(
            "SELECT value FROM paper_meta WHERE key='configuration'"
        ).fetchone() != (CONFIG_ID,):
            raise ValueError("paper journal has incompatible policy")
        st = _State()
        settlements: list[Event] = []
        for seq, kind, key, body, chain in self._db.execute(
            "SELECT seq,kind,key,body,digest FROM paper_journal ORDER BY seq"
        ):
            if seq != st.rows + 1 or chain != _chain(st.digest, kind, key, body):
                raise ValueError("paper journal chain mismatch")
            payload = json.loads(body)
            if kind == "decision":
                decision = _decode_decision(payload["decision"])
                if decision.decision_id != key or st.pending is not None:
                    raise ValueError("inconsistent journal decision")
                at = decision.at
                st.last_decision = decision
                if decision.action != "abstain":
                    st.pending = decision
            elif kind == "settlement":
                if st.pending is None or st.pending.decision_id != key:
                    raise ValueError("settlement without matching pending decision")
                value = payload["event"]
                event = _decode_event(value, st.pending) if value is not None else None
                at = _dt(payload["at"])
                if (
                    st.pending.eligible_at is None
                    or st.pending.deadline is None
                    or at < st.pending.eligible_at
                    or (event is None and at < st.pending.deadline)
                    or (event is not None and event.resolved_at > at)
                ):
                    raise ValueError("invalid journal settlement clock")
                if event is not None:
                    settlements.append(event)
                st.last_event = Settlement(key, at, payload["reason"], event)
                st.pending = None
            else:
                raise ValueError("invalid paper event kind")
            if st.last_at is not None and at < st.last_at:
                raise ValueError("paper journal time went backwards")
            st.last_at = at
            st.rows = seq
            st.digest = chain
        if self._db.execute(
            "SELECT value FROM paper_meta WHERE key='tail'"
        ).fetchone() != (_json([st.rows, st.digest]),):
            raise ValueError("paper journal tail mismatch")
        st.balance = replay(OPENING, settlements, EXECUTION)
        if st.balance.units not in {D(0), CLIP}:
            raise ValueError("position cap violated during replay")
        return st

    def _append(self, st: _State, kind: str, key: str, payload: dict[str, Any]) -> None:
        encoded = _json(payload)
        chain = _chain(st.digest, kind, key, encoded)
        self._db.execute(
            "INSERT INTO paper_journal VALUES (?,?,?,?,?)",
            (st.rows + 1, kind, key, encoded, chain),
        )
        self._db.execute(
            "UPDATE paper_meta SET value=? WHERE key='tail'", (_json([st.rows + 1, chain]),)
        )
        self._restore()  # Fail and roll back rather than publish an unreconciled journal.

    def _find(self, kind: str, key: str) -> dict[str, Any] | None:
        hit = self._db.execute(
            "SELECT body FROM paper_journal WHERE kind=? AND key=?", (kind, key)
        ).fetchone()
        return json.loads(hit[0]) if hit is not None else None

    def status(self) -> dict[str, Any]:
        with self._transaction():
            st = self._restore()
            return {
                "pending": st.pending, "balance": st.balance, "last_decision": st.last_decision,
                "last_event": st.last_event, "journal_rows": st.rows, "journal_sha256": st.digest,
            }

    def decide(
        self, decision_id: str, as_of: datetime, candles: Sequence[Candle],
        reason: str | None = None,
    ) -> Decision:
        utc(as_of)
        if not isinstance(decision_id, str) or not _DECISION_ID.fullmatch(decision_id):
            raise ValueError("invalid stable paper decision ID")
        issue = _reason(reason) or check_history(candles, as_of, required=MIN_CANDLES)
        selected = () if issue is not None else visible_history(candles, as_of)[-MIN_CANDLES:]
        if issue is None and (
            len(selected) < MIN_CANDLES or any(c.symbol != SYMBOL for c in selected)
        ):
            issue = "unsupported-execution-symbol"
            selected = ()
        witnessed = [
            asdict(c) for c in selected
        ]
        fingerprint = _digest(_json([as_of, issue, witnessed]))
        with self._transaction():
            st = self._restore()
            prior = self._find("decision", decision_id)
            if prior is not None:
                if prior["input_sha256"] != fingerprint:
                    raise ValueError("decision ID collision")
                return _decode_decision(prior["decision"])
            if st.pending is not None:
                raise ValueError("resolve pending intent first")
            if st.last_at is not None and as_of < st.last_at:
                raise ValueError("decision clock went backwards")
            ewma = None
            result = Decision(decision_id, as_of, "abstain", issue or "insufficient-forecast", D(0))
            if issue is None:
                with localcontext(Context(prec=34)):
                    inputs = tuple(
                        Observation(b.event_at, max(a.available_at, b.available_at), 1,
                                    (b.close / a.close) - D(1))
                        for a, b in zip(selected, selected[1:])
                    )
                    seed = max(inputs[0].available_at, inputs[1].available_at)
                    forecast = Baselines(seed, 2, DECAY).forecast(inputs, as_of)
                if forecast is not None:
                    ewma = forecast.ewma
                    action: Literal["buy", "sell", "abstain"] = "abstain"
                    why = "forecast-no-change"
                    if st.balance.units == 0 and ewma <= ENTRY:
                        action, why = "buy", "forecast-under-entry-risk-budget"
                    elif st.balance.units == CLIP and ewma >= EXIT:
                        action, why = "sell", "forecast-over-exit-risk-budget"
                    eligible = None if action == "abstain" else as_of + EXECUTION.delay
                    result = Decision(
                        decision_id, as_of, action, why, D(0) if eligible is None else CLIP,
                        eligible, None if eligible is None else eligible + EXECUTION.gap_limit, ewma,
                    )
            self._append(
                st, "decision", decision_id,
                {"decision": asdict(result), "input_sha256": fingerprint, "candles": witnessed},
            )
            return result

    def advance(
        self, as_of: datetime, book: Book | None = None, reason: str | None = None,
        *, decision_id: str | None = None,
    ) -> Settlement | None:
        utc(as_of)
        supplied_reason = _reason(reason)
        # Capture only admissible book facts; malformed fixtures fail closed.
        issue = supplied_reason or (
            "no-book" if book is None else check_book(book, as_of)
        )
        witnessed = asdict(book) if book is not None and issue is None else None
        identity = _digest(_json([as_of, issue, witnessed]))
        with self._transaction():
            st = self._restore()
            if decision_id is not None:
                prior = self._find("settlement", decision_id)
                if prior is not None:
                    if prior["input_sha256"] != identity:
                        raise ValueError("settlement ID collision")
                    dec = self._find("decision", decision_id)
                    assert dec is not None
                    original = _decode_decision(dec["decision"])
                    raw = prior["event"]
                    event = _decode_event(raw, original) if raw is not None else None
                    return Settlement(decision_id, _dt(prior["at"]), prior["reason"], event)
            pending = st.pending
            if pending is None:
                return None
            if decision_id is not None and pending.decision_id != decision_id:
                raise ValueError("requested decision is not pending")
            if st.last_at is not None and as_of < st.last_at:
                raise ValueError("settlement clock went backwards")
            assert pending.eligible_at is not None and pending.deadline is not None
            if as_of < pending.eligible_at:
                return None
            event = None
            if as_of > pending.deadline:
                issue = "execution-window-expired"
                witnessed = None
            elif issue is None and book is not None:
                if book.symbol != SYMBOL:
                    issue = "wrong-symbol-book"
                elif book.event_at < pending.eligible_at:
                    issue = "pre-eligibility-book"
                else:
                    event, issue = _simulate(pending, book, st.balance)
            if event is None and as_of < pending.deadline:
                return None
            why = event.reason if event is not None else issue or "no-admissible-book"
            self._append(
                st, "settlement", pending.decision_id,
                {"at": as_of, "event": None if event is None else asdict(event), "reason": why,
                 "input_sha256": identity, "book": witnessed},
            )
            return Settlement(pending.decision_id, as_of, why, event)


def _simulate(
    intent: Decision, book: Book, balance: Balance,
) -> tuple[Event | None, str | None]:
    with localcontext(Context(prec=64)):
        if (book.ask - book.bid) / ((book.ask + book.bid) / 2) > MAX_SPREAD:
            return None, "spread-over-cap"
        bid = (book.bid * (1 - SLIPPAGE)).quantize(TICK, rounding=ROUND_FLOOR)
        ask = (book.ask * (1 + SLIPPAGE)).quantize(TICK, rounding=ROUND_CEILING)
        bid_depth = (book.bid_size * DEPTH_FRACTION).quantize(TICK, rounding=ROUND_FLOOR)
        ask_depth = (book.ask_size * DEPTH_FRACTION).quantize(TICK, rounding=ROUND_FLOOR)
        buying = intent.action == "buy"
        depth = ask_depth if buying else bid_depth
        if depth < intent.quantity:
            return None, "insufficient-top-of-book-liquidity"
        if buying and ask * intent.quantity > MAX_NOTIONAL:
            return None, "notional-over-cap"
        try:
            quote = Quote(book.available_at, bid, ask, bid_depth, ask_depth)
        except ValueError:
            return None, "book-outside-accounting-envelope"
        simulate = Simulator(balance, EXECUTION, (quote,))
        event = simulate.submit(_order(intent))
        if replay(balance, (event,), EXECUTION) != simulate.balance:
            raise ValueError("paper fill accounting mismatch")
        return event, None
