"""Synthetic-only regression tests for the parallel policy harness."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.research.p62.comparison import Frame, compare
from src.research.p62.market import Book, Candle
from src.research.p62.paper import PaperAccount


D = Decimal
AT = datetime(2040, 1, 1, 1, 0, 1, tzinfo=UTC)


def _book(at, price=D("60000"), units=D(1)):
    return Book("BTCUSDT", at, at, at, price - 1, price + 1, units, units)


def _frame(at=AT, prices=(60000,) * 6):
    last_close = at.replace(second=0, microsecond=0)
    bars = []
    for offset, price in enumerate(reversed(prices)):
        event = last_close - timedelta(minutes=offset)
        bars.append(Candle("BTCUSDT", event, event, event, D(price)))
    return Frame(at, tuple(reversed(bars)), (_book(at + timedelta(seconds=3)),),
                 at + timedelta(seconds=10), _book(at + timedelta(seconds=10)))


class ComparisonTests(unittest.TestCase):
    def test_ewma_reuses_policy_and_accounting_at_exact_causal_cutoff(self):
        frame = _frame()
        outcome = compare([frame])
        with TemporaryDirectory() as tmp, PaperAccount(Path(tmp) / "parity.db") as account:
            decision = account.decide("parity", frame.at, frame.candles)
            book = frame.execution_books[0]
            account.advance(book.available_at, book, decision_id=decision.decision_id)
            self.assertEqual(outcome["variants"]["p62-ewma"]["units"], account.status()["balance"].units)
        self.assertEqual(outcome["variants"]["p62-ewma"]["trace"][0]["reason"], decision.reason)
        self.assertEqual(outcome["variants"]["cash"]["net_pnl"], D(0))
        self.assertGreater(outcome["variants"]["btc-hold-0.002"]["fees"],
                           outcome["variants"]["btc-hold-0.001"]["fees"])
        self.assertEqual(outcome["variants"]["original-btc-trend"]["status"], "unavailable")
        self.assertEqual(outcome, compare([frame]))

    def test_future_input_cannot_affect_decision_and_future_book_does_not_fill(self):
        frame = _frame()
        late = frame.at + timedelta(seconds=11)
        original = compare([replace(frame, execution_books=())])
        late_candle = replace(frame.candles[-1], received_at=late, available_at=late, close=D("100"))
        contaminated = replace(frame, candles=frame.candles + (late_candle,),
                               execution_books=(_book(late),))
        self.assertEqual(original, compare([contaminated]))
        self.assertEqual(original["variants"]["p62-ewma"]["fills"], 0)

    def test_frozen_shadow_metrics_only_when_paired_and_exclude_bad_market(self):
        first = _frame()
        second = _frame(AT + timedelta(minutes=1))
        third = replace(_frame(AT + timedelta(minutes=2)), candles=())
        fourth = replace(_frame(AT + timedelta(minutes=3)), execution_books=())
        result = compare([first, second, third, fourth])
        shadow = result["shadow"]
        self.assertEqual(shadow["counts"], {"forecast": 2, "data_quality_excluded": 1,
                                            "paired_unavailable": 1})
        self.assertEqual(len(shadow["pairs"]), 1)
        self.assertEqual(shadow["pairs"][0]["decision_at"], second.at)
        self.assertEqual(result["variants"]["p62-ewma"]["fills"], 1)

    def test_filtered_momentum_is_an_ablation_and_records_negative_results(self):
        frame = _frame(prices=(59000, 60500, 59000, 60500, 59000, 60500))
        result = compare([frame])["variants"]
        regular, filtered = result["cost-aware-momentum"], result["volatility-filtered-momentum"]
        self.assertEqual(regular["fills"], 1)
        self.assertLess(regular["net_pnl"], 0)
        self.assertEqual(filtered["fills"], 0)
        self.assertEqual(filtered["decisions"], {"volatility-filter": 1})

    def test_terminal_depth_failure_not_presented_as_zero_or_old_mark(self):
        a, b = _frame(), _frame(AT + timedelta(minutes=1))
        b = replace(b, mark_book=_book(b.mark_at, units=D("0.0001")))
        result = compare([a, b])["variants"]["p62-ewma"]
        self.assertIsNone(result["net_pnl"])
        self.assertEqual(result["valuation_coverage"], {"admitted": 1, "scheduled": 2})
        self.assertIsNone(result["trace"][-1]["equity"])

    def test_pre_deadline_quote_never_marks_even_without_an_execution(self):
        frame = _frame()
        book = replace(frame.mark_book, event_at=frame.mark_at - timedelta(milliseconds=1))
        result = compare([replace(frame, execution_books=(), mark_book=book)])
        self.assertIsNone(result["variants"]["cash"]["equity"])
        self.assertIsNone(result["variants"]["p62-ewma"]["equity"])

    def test_replay_checks_actual_mark_clock_against_complete_window(self):
        frame = _frame()
        cap = frame.at + timedelta(seconds=18)
        at_cap = replace(frame, mark_at=cap, mark_book=_book(cap))
        valid = compare([at_cap])["variants"]
        self.assertEqual(valid["cash"]["equity"], D(1000))
        # The quote itself was fresh and available in-window. Receiving the
        # mark later still breaches the common valuation clock.
        late_observation = replace(at_cap, mark_at=cap + timedelta(microseconds=1))
        rejected = compare([late_observation])["variants"]
        self.assertIsNone(rejected["cash"]["equity"])
        self.assertIsNone(rejected["btc-hold-0.001"]["equity"])

    def test_replay_rejects_thin_shared_mark_even_for_cash_and_smaller_clip(self):
        frame = _frame()
        thin = replace(frame.mark_book, bid_size=D("0.015"))
        rejected = compare([replace(frame, mark_book=thin)])["variants"]
        for name in ("cash", "btc-hold-0.001", "btc-hold-0.002", "p62-ewma"):
            self.assertIsNone(rejected[name]["equity"])
            self.assertEqual(rejected[name]["valuation_coverage"], {"admitted": 0, "scheduled": 1})
        boundary = replace(frame.mark_book, bid_size=D("0.020"))
        accepted = compare([replace(frame, mark_book=boundary)])["variants"]
        self.assertIsNotNone(accepted["btc-hold-0.002"]["equity"])

    def test_frame_ordering_and_quote_conflicts_fail_closed(self):
        frame = _frame()
        with self.assertRaisesRegex(ValueError, "overlapping"):
            compare([frame, frame])
        with self.assertRaisesRegex(ValueError, "conflicting execution"):
            compare([replace(frame, execution_books=frame.execution_books + (
                _book(frame.execution_books[0].event_at, D("60500")),))])
