"""Paper-only, venue-quoted trade proposals and deterministic replay."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from uuid import uuid4

BPS = Decimal(10_000)
SYMBOL = re.compile(r"[A-Z0-9]{2,20}", re.ASCII)


def money(value: Any) -> Decimal:
    number = Decimal(str(value))
    if not number.is_finite() or number <= 0:
        raise ValueError("expected a finite positive amount")
    return number


@dataclass(frozen=True)
class Quote:
    symbol: str
    timestamp: int
    bid: Decimal
    ask: Decimal

    def __post_init__(self) -> None:
        if (
            not SYMBOL.fullmatch(self.symbol)
            or type(self.timestamp) is not int
            or self.timestamp < 0
            or money(self.bid) > money(self.ask)
        ):
            raise ValueError("invalid spot quote")


@dataclass(frozen=True)
class Proposal:
    symbol: str
    created: int
    expires: int
    entry_low: Decimal
    entry_high: Decimal
    stop: Decimal
    target: Decimal
    source: str

    def __post_init__(self) -> None:
        if (
            not SYMBOL.fullmatch(self.symbol)
            or type(self.created) is not int
            or type(self.expires) is not int
            or not 0 <= self.created < self.expires
            or not money(self.stop) < money(self.entry_low) <= money(self.entry_high)
            or not self.entry_high < money(self.target)
            or not self.source
        ):
            raise ValueError("invalid long spot proposal")


@dataclass(frozen=True)
class Limits:
    budget: Decimal = Decimal(100)
    order_size: Decimal = Decimal(25)
    fee_bps: Decimal = Decimal(10)
    slip_bps: Decimal = Decimal(5)
    max_spread_bps: Decimal = Decimal(35)
    max_hold_seconds: int = 86_400
    max_loss: Decimal = Decimal(10)
    max_quote_age_seconds: int = 15

    def __post_init__(self) -> None:
        if (
            money(self.order_size) > money(self.budget)
            or not money(self.max_loss) <= self.budget
            or not 0 < money(self.fee_bps) < BPS
            or not 0 < money(self.slip_bps) < BPS
            or not 0 < money(self.max_spread_bps) < BPS
            or type(self.max_hold_seconds) is not int
            or self.max_hold_seconds <= 0
            or type(self.max_quote_age_seconds) is not int
            or self.max_quote_age_seconds <= 0
        ):
            raise ValueError("invalid paper limits")


@dataclass(frozen=True)
class Result:
    status: str
    reason: str
    fill_price: Decimal | None = None


def entry_fill(
    p: Proposal,
    decision_time: int,
    quote: Quote,
    now: int,
    limits: Limits,
) -> Result:
    if now >= p.expires or decision_time >= p.expires:
        return Result("expired", "approval window ended")
    if (
        quote.symbol != p.symbol
        or decision_time < p.created
        or not decision_time <= quote.timestamp <= now
        or now - quote.timestamp > limits.max_quote_age_seconds
    ):
        return Result("skipped", "quote was not fresh and observed after approval")
    if (quote.ask - quote.bid) * BPS / quote.bid > limits.max_spread_bps:
        return Result("skipped", "spread too wide")
    fill = quote.ask * (1 + limits.slip_bps / BPS)
    if not p.entry_low <= fill <= p.entry_high:
        return Result("skipped", "simulated entry outside range")
    net_target = p.target * (1 - limits.slip_bps / BPS) * (1 - limits.fee_bps / BPS)
    if net_target <= fill * (1 + limits.fee_bps / BPS):
        return Result("skipped", "target does not clear estimated costs")
    return Result("filled", "paper entry only", fill)


def exit_fill(
    p: Proposal,
    entry: Decimal,
    entry_time: int,
    quote: Quote,
    limits: Limits,
) -> tuple[str, Decimal, Decimal] | None:
    if quote.symbol != p.symbol or quote.timestamp <= entry_time:
        return None
    if quote.bid <= p.stop:
        reason = "stop"
    elif quote.bid >= p.target:
        reason = "target"
    elif quote.timestamp - entry_time >= limits.max_hold_seconds:
        reason = "time limit"
    else:
        return None
    price = quote.bid * (1 - limits.slip_bps / BPS)
    amount = limits.order_size / (1 + limits.fee_bps / BPS) / entry
    pnl = amount * price * (1 - limits.fee_bps / BPS) - limits.order_size
    return reason, price, pnl


class PaperBook:
    """SQLite audit trail. One write transaction per state transition."""

    def __init__(self, filename: str | Path, limits: Limits | None = None) -> None:
        self.filename = str(filename)
        self.limits = limits or Limits()

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.filename, timeout=5)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS paper_proposals (
                id TEXT PRIMARY KEY, symbol TEXT NOT NULL, created INTEGER NOT NULL,
                expires INTEGER NOT NULL, entry_low TEXT NOT NULL, entry_high TEXT NOT NULL,
                stop TEXT NOT NULL, target TEXT NOT NULL, source TEXT NOT NULL,
                status TEXT NOT NULL, decided INTEGER, fill_time INTEGER, fill_price TEXT,
                exit_time INTEGER, exit_price TEXT, pnl TEXT
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS paper_events (
                seq INTEGER PRIMARY KEY, proposal_id TEXT NOT NULL,
                timestamp INTEGER NOT NULL, event TEXT NOT NULL, detail TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS paper_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1), limits_json TEXT NOT NULL
            )""")
            configured = json.dumps(asdict(self.limits), default=str, sort_keys=True)
            db.execute("INSERT OR IGNORE INTO paper_settings VALUES (1, ?)", (configured,))
            if (
                db.execute("SELECT limits_json FROM paper_settings WHERE id=1").fetchone()[0]
                != configured
            ):
                raise ValueError("configured paper limits differ from existing book; use a new DB")

    @staticmethod
    def _event(db: sqlite3.Connection, ident: str, ts: int, name: str, detail: str) -> None:
        db.execute(
            "INSERT INTO paper_events (proposal_id,timestamp,event,detail) VALUES (?,?,?,?)",
            (ident, ts, name, detail),
        )

    @staticmethod
    def _proposal(row: sqlite3.Row) -> Proposal:
        return Proposal(
            row["symbol"],
            row["created"],
            row["expires"],
            money(row["entry_low"]),
            money(row["entry_high"]),
            money(row["stop"]),
            money(row["target"]),
            row["source"],
        )

    @staticmethod
    def _expire(db: sqlite3.Connection, now: int) -> None:
        for row in db.execute(
            "SELECT id FROM paper_proposals WHERE status='pending' AND expires<=?",
            (now,),
        ).fetchall():
            db.execute(
                "UPDATE paper_proposals SET status='expired', decided=? WHERE id=?",
                (now, row["id"]),
            )
            PaperBook._event(db, row["id"], now, "expired", "approval window ended")

    def propose(self, p: Proposal) -> tuple[str, bool]:
        ident = uuid4().hex
        with self._db() as db:
            self._expire(db, p.created)
            same = db.execute(
                "SELECT id FROM paper_proposals WHERE symbol=? AND source=? AND created<=? "
                "AND expires>=? ORDER BY created DESC LIMIT 1",
                (p.symbol, p.source, p.created, p.created - 4 * 3600),
            ).fetchone()
            if same:
                return same["id"], False
            duplicate = db.execute(
                "SELECT 1 FROM paper_proposals WHERE symbol=? AND status IN ('pending','filled')",
                (p.symbol,),
            ).fetchone()
            status = "skipped" if duplicate else "pending"
            db.execute(
                """INSERT INTO paper_proposals
                (id,symbol,created,expires,entry_low,entry_high,stop,target,source,status)
                VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    ident,
                    p.symbol,
                    p.created,
                    p.expires,
                    str(p.entry_low),
                    str(p.entry_high),
                    str(p.stop),
                    str(p.target),
                    p.source,
                    status,
                ),
            )
            self._event(db, ident, p.created, "proposed", p.source)
            if duplicate:
                self._event(db, ident, p.created, status, "existing pending or open position")
        return ident, not duplicate

    def get(self, ident: str) -> Proposal | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM paper_proposals WHERE id=?", (ident,)).fetchone()
            return self._proposal(row) if row else None

    def record(self, ident: str, now: int, event: str, message: str) -> None:
        with self._db() as db:
            self._event(db, ident, now, event, message)

    def decide(
        self,
        ident: str,
        approve: bool,
        decision_time: int,
        now: int,
        quote: Quote | None = None,
    ) -> Result:
        with self._db() as db:
            self._expire(db, now)
            row = db.execute("SELECT * FROM paper_proposals WHERE id=?", (ident,)).fetchone()
            if row is None:
                return Result("unknown", "proposal not found")
            if row["status"] != "pending":
                return Result(row["status"], "already processed")
            p = self._proposal(row)
            if decision_time < p.created or decision_time > now:
                return Result("pending", "invalid decision timestamp")
            self._event(
                db, ident, decision_time, "approve_requested" if approve else "pass_requested", ""
            )
            if not approve:
                result = Result("passed", "user passed")
            elif quote is None:
                result = Result("skipped", "venue quote unavailable")
            else:
                result = entry_fill(p, decision_time, quote, now, self.limits)
                if result.status == "filled":
                    realized = sum(
                        (
                            Decimal(r["pnl"])
                            for r in db.execute(
                                "SELECT pnl FROM paper_proposals WHERE status='closed'",
                            )
                        ),
                        Decimal(0),
                    )
                    open_count = db.execute(
                        "SELECT count(*) FROM paper_proposals WHERE status='filled'",
                    ).fetchone()[0]
                    if realized <= -self.limits.max_loss:
                        result = Result("skipped", "paper loss limit reached")
                    elif (open_count + 1) * self.limits.order_size > (
                        self.limits.budget + min(realized, Decimal(0))
                    ):
                        result = Result("skipped", "paper exposure limit reached")
            db.execute(
                """UPDATE paper_proposals
                SET status=?,decided=?,fill_time=?,fill_price=? WHERE id=?""",
                (
                    result.status,
                    decision_time,
                    quote.timestamp if result.fill_price and quote else None,
                    str(result.fill_price) if result.fill_price else None,
                    ident,
                ),
            )
            if quote is not None and approve:
                self._event(db, ident, now, "entry_quote", json.dumps(asdict(quote), default=str))
            self._event(db, ident, now, result.status, result.reason)
            return result

    def open_symbols(self, now: int) -> list[str]:
        with self._db() as db:
            self._expire(db, now)
            return [
                row["symbol"]
                for row in db.execute(
                    "SELECT DISTINCT symbol FROM paper_proposals WHERE status='filled'",
                )
            ]

    def mark(self, quote: Quote, now: int) -> list[tuple[str, str, Decimal, Decimal]]:
        if not 0 <= now - quote.timestamp <= self.limits.max_quote_age_seconds:
            return []
        closed: list[tuple[str, str, Decimal, Decimal]] = []
        with self._db() as db:
            for row in db.execute(
                "SELECT * FROM paper_proposals WHERE symbol=? AND status='filled'",
                (quote.symbol,),
            ).fetchall():
                result = exit_fill(
                    self._proposal(row),
                    money(row["fill_price"]),
                    row["fill_time"],
                    quote,
                    self.limits,
                )
                if result is None:
                    continue
                reason, price, pnl = result
                ident = row["id"]
                db.execute(
                    """UPDATE paper_proposals SET status='closed',exit_time=?,exit_price=?,pnl=?
                    WHERE id=?""",
                    (quote.timestamp, str(price), str(pnl), ident),
                )
                self._event(db, ident, now, "exit_quote", json.dumps(asdict(quote), default=str))
                self._event(db, ident, now, "closed", reason)
                closed.append((ident, reason, price, pnl))
        return closed

    def summary(self) -> dict[str, object]:
        with self._db() as db:
            counts = {
                r[0]: r[1]
                for r in db.execute(
                    "SELECT status,count(*) FROM paper_proposals GROUP BY status",
                )
            }
            pnl = Decimal(0)
            peak = Decimal(0)
            drawdown = Decimal(0)
            for row in db.execute(
                "SELECT pnl FROM paper_proposals WHERE status='closed' ORDER BY exit_time,id",
            ):
                pnl += Decimal(row[0])
                peak = max(peak, pnl)
                drawdown = max(drawdown, peak - pnl)
            return {
                "counts": counts,
                "realized_pnl_usdt": str(pnl.quantize(Decimal(".01"))),
                "closed_trade_drawdown_usdt": str(drawdown.quantize(Decimal(".01"))),
            }


def replay(events: Iterable[dict[str, Any]], book: PaperBook) -> dict[str, object]:
    """Replay explicit JSONL events without future information or assumed fills."""
    ids: dict[str, str] = {}
    approvals: dict[str, tuple[str, int]] = {}
    last = 0
    for event in events:
        now = event["ts"]
        if type(now) is not int or now < last:
            raise ValueError("events must have nondecreasing integer UTC epoch seconds")
        last = now
        kind = event["type"]
        if kind == "propose":
            key = event["id"]
            if key in ids:
                raise ValueError("duplicate replay id")
            proposal = Proposal(
                event["symbol"],
                now,
                event["expires"],
                money(event["entry_low"]),
                money(event["entry_high"]),
                money(event["stop"]),
                money(event["target"]),
                event["source"],
            )
            ids[key] = book.propose(proposal)[0]
        elif kind == "pass":
            approvals.pop(event["id"], None)
            book.decide(ids[event["id"]], False, now, now)
        elif kind == "approve":
            key = event["id"]
            candidate = book.get(ids[key])
            if candidate and now < candidate.expires:
                approvals.setdefault(key, (candidate.symbol, now))
        elif kind == "quote":
            quote = Quote(event["symbol"], now, money(event["bid"]), money(event["ask"]))
            book.mark(quote, now)
            for key, (symbol, decision_time) in list(approvals.items()):
                if symbol == quote.symbol:
                    book.decide(ids[key], True, decision_time, now, quote)
                    del approvals[key]
        else:
            raise ValueError(f"unknown event type: {kind}")
        book.open_symbols(now)
    return book.summary()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("--db", required=True, type=Path, help="new database for a single replay")
    args = parser.parse_args()
    try:
        with args.db.open("x"):
            pass
        book = PaperBook(args.db)
        book.initialize()
        with args.events.open() as stream:
            result = replay((json.loads(line) for line in stream if line.strip()), book)
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation) as exc:
        parser.exit(2, f"Paper replay failed: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
