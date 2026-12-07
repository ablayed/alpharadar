"""Synthetic timing, cost and missing coverage tests for exploratory replay."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from unittest import TestCase

from src.research.p62.exploratory_replay import (
    HourlyOpen,
    LabelWindow,
    OneWayCosts,
    chronological_fold,
    long_round_trip,
)

START = datetime(2025, 1, 1, tzinfo=UTC)


def at(hours: int) -> datetime:
    return START + timedelta(hours=hours)


class ReplayTest(TestCase):
    def test_fold_purges_touching_training_and_evaluation_labels(self):
        rows = [LabelWindow(at(i), at(i + 2)) for i in range(8)]
        train, evaluation = chronological_fold(
            reversed(rows), train_start=at(0), evaluation_start=at(4), evaluation_end=at(8),
        )
        self.assertEqual(train, tuple(rows[:2]))
        self.assertEqual(evaluation, tuple(rows[4:6]))

    def test_trade_never_executes_at_same_boundary_or_uses_future_price(self):
        result = self.trade([HourlyOpen(at(i), D(price))
                             for i, price in enumerate(("1", "2", "100", "105", "900"))])
        self.assertIsNotNone(result)
        self.assertEqual((result.entry_at, result.exit_at), (at(2), at(3)))
        self.assertEqual(result.gross_pnl, D("5"))
        self.assertEqual(result.net_pnl, D("4.48750750"))
        self.assertEqual(result.modeled_cost, D("0.51249250"))

    def test_first_eligible_open_changes_only_after_decision_is_available(self):
        opens = [HourlyOpen(at(i), D("100")) for i in range(6)]
        result = self.trade(opens, decision_at=at(2) + timedelta(seconds=1))
        self.assertEqual(result.entry_at, at(3))

    def test_any_missing_prefix_or_middle_hour_abstains(self):
        opens = [HourlyOpen(at(i), D("100")) for i in (1, 3, 4, 5)]
        self.assertIsNone(self.trade(opens))
        opens = [HourlyOpen(at(i), D("100")) for i in (2, 4, 5)]
        self.assertIsNone(self.trade(opens, hold_hours=2))

    def test_no_exit_on_or_after_end(self):
        opens = [HourlyOpen(at(i), D("100")) for i in range(6)]
        self.assertIsNone(self.trade(opens, evaluation_end=at(3)))

    def test_fee_and_friction_can_reverse_positive_gross(self):
        opens = (HourlyOpen(at(2), D("100")), HourlyOpen(at(3), D("100.20")))
        result = self.trade(opens)
        self.assertGreater(result.gross_pnl, 0)
        self.assertLess(result.net_pnl, 0)
        stressed = self.trade(opens, costs=OneWayCosts(D(10), D(40)))
        self.assertLess(stressed.net_pnl, result.net_pnl)

    def test_duplicate_and_invalid_candle_rejected(self):
        b = HourlyOpen(at(2), D(100))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.trade([b, b])
        with self.assertRaises(ValueError):
            HourlyOpen(at(2), D("NaN"))
        with self.assertRaises(ValueError):
            HourlyOpen(at(2).replace(tzinfo=None), D("100"))

    def test_invalid_trade_fold_and_cost(self):
        with self.assertRaises(ValueError):
            self.trade([], hold_hours=0)
        with self.assertRaises(ValueError):
            self.trade([], units=D("Infinity"))
        with self.assertRaises(ValueError):
            chronological_fold([], train_start=at(1), evaluation_start=at(1),
                               evaluation_end=at(5))
        with self.assertRaises(ValueError):
            OneWayCosts(D(10), D(-1))

    def trade(self, bars, **overrides):
        inputs = {"decision_at": at(1), "hold_hours": 1, "evaluation_end": at(6),
                  "units": D(1), "costs": OneWayCosts(D(10), D(15))}
        return long_round_trip(bars, **(inputs | overrides))
