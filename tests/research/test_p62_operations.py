"""Offline operational acceptance tests using the real P6.2 CLI entry point."""
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from src.research.p62.__main__ import run_once
from src.research.p62.market import Book, Candle, MarketError
from src.research.p62.operations import _costs, _mark, _performance, supervised_session
from src.research.p62.paper import PaperAccount

D = Decimal
START = datetime(2040, 1, 1, 0, 8, 5, tzinfo=UTC)
SYMBOL = "BTCUSDT"


class Feed:
    def __init__(self):
        self.now = START
        self.mark_offset = 0
        self.candle_problem = None
        self.book_problem = None
        self.first_book_problem = None
        self.book_calls = 0

    def clock(self):
        return self.now

    def steady(self):
        return (self.now - START).total_seconds()

    def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)

    def candles(self, symbol):
        if self.candle_problem:
            raise MarketError(self.candle_problem)
        end = self.now.replace(second=0, microsecond=0)
        return tuple(Candle(symbol, end - timedelta(minutes=i), self.now, self.now, D("60000"))
                     for i in reversed(range(6)))

    def top(self, symbol):
        self.book_calls += 1
        if self.book_calls == 1 and self.first_book_problem:
            raise MarketError(self.first_book_problem)
        if self.book_problem:
            raise MarketError(self.book_problem)
        event = self.now + timedelta(seconds=self.mark_offset)
        # Future quote availability is explicit, not silently rewritten.
        received = max(event, self.now)
        mid = D("60000") + D(10) * (self.now.minute - START.minute)
        return Book(symbol, event, received, received, mid - 1, mid + 1, D(1), D(1))


class OperationsTest(unittest.TestCase):
    def execute(self, path, feed, **kwargs):
        return supervised_session(
            path, feed, run_once, feed.clock, feed.sleep, steady_clock=feed.steady, **kwargs,
        )

    def test_repeated_reopens_reconcile_and_same_minute_does_not_duplicate(self):
        feed = Feed()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pilot.db"
            result = self.execute(path, feed, steps=2, interval_seconds=0)
            with PaperAccount(path) as reopened:
                self.assertEqual(reopened.status(), result["account"])
        self.assertEqual(result["counts"], {
            "decision_feed_usable": 1, "new_decisions": 1, "no_duplicate_journal_write": 1,
            "reconciled_steps": 2, "settlement:filled": 1, "valid_mark": 2,
            "valid_opening_mark": 1,
        })
        self.assertEqual(result["steps"][0]["journal_sha256"], result["steps"][1]["journal_sha256"])
        self.assertEqual(result["steps"][0]["journal_rows"], result["steps"][1]["journal_rows"])
        self.assertEqual(result["account"]["journal_rows"], 2)
        performance = result["performance"]
        self.assertEqual(performance["strategy_marked_equity"], D("999.81799999900000"))
        self.assertEqual(performance["net_marked_pnl_since_account_open"], D("-0.18200000100000"))
        self.assertEqual(performance["strategy_marked_change"], D("-0.182000001"))
        self.assertEqual(performance["max_drawdown_on_observed_marks"], D("0.000182000001"))
        self.assertLess(
            performance["costed_one_clip_buy_hold_terminal_equity"],
            performance["passive_cash_terminal_equity"],
        )
        self.assertEqual(result["lifetime_costs"]["fees"], D("0.06003100050000"))
        self.assertEqual(result["lifetime_costs"]["turnover_notional"], D("60.03100050000"))
        sensitivity = result["lifetime_costs"]["fixed_fill_friction_vs_mid"]
        self.assertEqual(sensitivity["zero-modeled-fee-and-slippage"], D("0.001"))
        self.assertEqual(sensitivity["configured"], D("0.09103150050000"))
        self.assertGreater(sensitivity["double-modeled-fee-and-slippage"], sensitivity["configured"])

    def test_restarts_pending_intent_and_valid_distinct_minute_decision(self):
        feed = Feed()
        stamp = f"{SYMBOL}:{START.replace(second=0).isoformat()}"
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pilot.db"
            with PaperAccount(path) as before:
                intent = before.decide(stamp, START, feed.candles(SYMBOL))
                self.assertEqual(intent.action, "buy")
                self.assertIsNotNone(before.status()["pending"])
            result = self.execute(path, feed, steps=2)
        self.assertIsNone(result["steps"][0]["decision"])
        self.assertEqual(result["steps"][0]["settlement"].decision_id, stamp)
        self.assertEqual(result["steps"][1]["decision"].reason, "forecast-no-change")
        self.assertEqual(result["counts"]["settlement:filled"], 1)
        self.assertEqual(result["counts"]["abstain:forecast-no-change"], 1)
        self.assertEqual(result["account"]["journal_rows"], 3)
        self.assertIsNone(result["account"]["pending"])
        self.assertGreater(result["performance"]["strategy_marked_equity"], D("999.818"))

    def test_unavailable_and_genuinely_future_marks_are_never_invented(self):
        scenarios = (
            ("market-transport", 0, "market-transport"),
            (None, -6, "market-stale-book"),
            (None, 1, "market-future-book"),
        )
        for problem, offset, want in scenarios:
            with self.subTest(want=want), TemporaryDirectory() as tmp:
                feed = Feed()
                feed.candle_problem = "market-transport"
                feed.book_problem = problem
                feed.mark_offset = offset
                result = self.execute(Path(tmp) / "paper.db", feed, steps=1)
                self.assertEqual(result["counts"]["decision_feed_unavailable"], 1)
                self.assertEqual(result["counts"]["abstain:market-transport"], 1)
                self.assertEqual(result["counts"]["mark_unavailable:" + want], 1)
                self.assertEqual(result["performance"]["valid_marks"], 0)
                self.assertIsNone(result["performance"]["strategy_marked_equity"])
                self.assertEqual(result["lifetime_costs"]["fills"], 0)

    def test_missing_opening_mark_does_not_reanchor_benchmarks_after_entry(self):
        feed = Feed()
        feed.first_book_problem = "market-transport"
        with TemporaryDirectory() as tmp:
            result = self.execute(Path(tmp) / "paper.db", feed, steps=1)
        perf = result["performance"]
        self.assertEqual(perf["valid_marks"], 1)
        self.assertIsNone(perf["strategy_marked_change"])
        self.assertIsNone(perf["passive_cash_terminal_equity"])
        self.assertIsNone(perf["costed_one_clip_buy_hold_terminal_equity"])
        self.assertEqual(perf["strategy_marked_equity"], D("999.81799999900000"))

    def test_marks_cannot_predate_unfilled_settlement_or_prior_observation(self):
        feed = Feed()
        prior = feed.top(SYMBOL)
        feed.mark_offset = -1
        state = {"last_event": SimpleNamespace(at=START, event=None)}
        self.assertEqual(_mark(feed, feed.clock, state)[1], "mark-predates-last-settlement")
        self.assertEqual(
            _mark(feed, feed.clock, {"last_event": None}, prior)[1],
            "mark-clock-regression",
        )

    def test_window_budget_caps_steps_without_sleeping_to_deadline(self):
        feed = Feed()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pilot.db"
            result = self.execute(path, feed, steps=8, max_seconds=60)
            self.assertEqual(result["completed_steps"], 1)
            self.assertLess(feed.steady(), 60)
            for limits in ({"steps": 9}, {"interval_seconds": 121}, {"max_seconds": 601},
                           {"steps": True}):
                with self.subTest(limits=limits), self.assertRaises(ValueError):
                    self.execute(path, feed, **limits)

    def test_friction_rejects_data_inconsistent_with_configured_execution(self):
        with self.assertRaisesRegex(ValueError, "did not reconcile"):
            _costs([("buy", D("0.001"), D("100"), D("0.01"), D("100"), D("101"))])

    def test_terminal_mark_missing_does_not_report_prior_equity_as_current(self):
        mark = {"book": Feed().top(SYMBOL), "liquidation_equity": D("999")}
        result = _performance([mark], D("1000"), True, False)
        self.assertFalse(result["terminal_mark_available"])
        self.assertEqual(result["last_valid_marked_equity"], D("999"))
        for key in ("strategy_marked_equity", "net_marked_pnl_since_account_open",
                    "strategy_marked_change", "passive_cash_terminal_equity",
                    "costed_one_clip_buy_hold_terminal_equity"):
            self.assertIsNone(result[key])


if __name__ == "__main__":
    unittest.main()
