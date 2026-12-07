"""Supervised AlphaRadar paper operations; never connects to private APIs."""
import argparse
import json
import time
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from .market import BitgetSpot, Book, Candle, MarketError, check_history
from .paper import PaperAccount

BTC = "BTCUSDT"
WATCHLIST = ("TAOUSDT", "PENDLEUSDT", "AAVEUSDT")
POLL_SECONDS = 0.5
MAX_POLLS = 12


def utc_now():
    return datetime.now(UTC)


def run_once(account, spot, clock=utc_now, sleep=time.sleep):
    before = account.status()
    pending = before["pending"]
    decision = before["last_decision"]
    settlement = None
    if pending is None:
        reason = None
        try:
            candles = spot.candles(BTC)
        except MarketError as exc:
            candles, reason = (), exc.reason
        now = clock()
        decision_id = f"{BTC}:{now.replace(second=0, microsecond=0).isoformat()}"
        if decision is None or decision.decision_id != decision_id:
            decision = account.decide(decision_id, now, candles, reason=reason)
        pending = account.status()["pending"]
    if pending is not None:
        for _ in range(MAX_POLLS):
            now = clock()
            if now >= pending.deadline:
                settlement = account.advance(now, decision_id=pending.decision_id)
                break
            if now >= pending.eligible_at:
                reason = None
                try:
                    book = spot.top(BTC)
                except MarketError as exc:
                    book, reason = None, exc.reason
                settlement = account.advance(
                    clock(), book, reason, decision_id=pending.decision_id,
                )
                if settlement is not None:
                    break
            sleep(min(POLL_SECONDS, max(0, (pending.deadline - clock()).total_seconds())))
    return {"mode": "paper-only", "decision": decision, "settlement": settlement,
            "account": account.status()}


def descriptive_watchlist(spot, clock=utc_now):
    report = {}
    for symbol in WATCHLIST:
        try:
            rows = spot.candles(symbol)
            now = clock()
            reason = check_history(rows, now)
            if reason:
                report[symbol] = {"status": "unavailable", "reason": reason}
            else:
                newest = max(rows, key=lambda row: row.event_at)
                report[symbol] = {
                    "status": "descriptive-only", "last_closed_at": newest.event_at,
                    "last_close": newest.close, "received_at": newest.received_at,
                }
        except MarketError as exc:
            report[symbol] = {"status": "unavailable", "reason": exc.reason}
    return report


def _local_database():
    root = Path(__file__).resolve().parents[3]
    folder = root / ".tmp" / "p62-paper"
    file = folder / "pilot.db"
    if folder.resolve() != folder or file.resolve() != file:
        raise RuntimeError("linked paper state is not permitted")
    folder.mkdir(parents=True, exist_ok=True)
    return file


def fixture_smoke():
    anchor = datetime(2040, 1, 1, 0, 6, 2, tzinfo=UTC)
    now = anchor
    start = anchor.replace(second=0)
    candles = tuple(
        Candle(BTC, start - timedelta(minutes=i), anchor, anchor, Decimal("60000") + 10 * i)
        for i in reversed(range(6))
    )

    def clock():
        return now

    def sleep(seconds):
        nonlocal now
        now += timedelta(seconds=seconds)

    class Fixture:
        def candles(self, symbol):
            if symbol != BTC:
                raise AssertionError("unexpected fixture symbol")
            return candles

        def top(self, symbol):
            if symbol != BTC:
                raise AssertionError("unexpected fixture symbol")
            return Book(BTC, now, now, now, Decimal("59999"), Decimal("60001"),
                        Decimal("1"), Decimal("1"))

    with TemporaryDirectory(prefix="alpharadar-p62-") as temp:
        with PaperAccount(Path(temp) / "synthetic.db") as account:
            result = run_once(account, Fixture(), clock, sleep)
        with PaperAccount(Path(temp) / "synthetic.db") as reopened:
            if reopened.status() != result["account"]:
                raise RuntimeError("paper state failed restart reconciliation")
        return result


def _json_default(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(type(value).__name__)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--public-once", action="store_true")
    mode.add_argument("--descriptive-watchlist", action="store_true")
    mode.add_argument("--public-session", action="store_true")
    mode.add_argument("--descriptive-radar", action="store_true")
    parser.add_argument("--session-steps", type=int, choices=range(2, 9))
    args = parser.parse_args(argv)
    if args.session_steps is not None and not args.public_session:
        parser.error("--session-steps requires --public-session")
    if args.synthetic:
        result = fixture_smoke()
    elif args.descriptive_watchlist:
        result = {"mode": "descriptive-only", "watchlist": descriptive_watchlist(BitgetSpot())}
    elif args.descriptive_radar:
        from .radar import radar_report

        result = radar_report(BitgetSpot(), utc_now)
    elif args.public_session:
        from .operations import supervised_session

        steps = args.session_steps or 4
        result = supervised_session(
            _local_database(), BitgetSpot(), run_once, utc_now, time.sleep,
            steps=steps, max_seconds=steps * 65 + 40,
        )
    else:
        with PaperAccount(_local_database()) as account:
            result = run_once(account, BitgetSpot())
    print(json.dumps(result, default=_json_default, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
