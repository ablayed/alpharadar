"""Synthetic fixtures for the frozen daily allocation rules."""

from datetime import UTC, datetime, timedelta
import unittest

from src.research.p62.allocation_ablation import CAP, VARIANTS, _Persistent, run_allocation_ablation
from src.research.p62.strategy_screen import SYMBOLS, ReplayBar

START = datetime(2025, 4, 1, tzinfo=UTC)
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
FOLDS = (("fixture", START, START + 3 * DAY),)


def tape(*, missing=None, volume=1_000_000):
    return [
        ReplayBar(symbol, START + i * HOUR, 150 + i, 151 + i, volume)
        for symbol in SYMBOLS for i in range(-26, 72) if (symbol, i) != missing
    ]


class AllocationAblationTests(unittest.TestCase):
    def test_two_confirmation_changes_both_sides_and_missing_breaks_streak(self):
        gate = _Persistent()
        btc = frozenset({"BTCUSDT"})
        self.assertEqual(gate.observe(btc), frozenset())
        gate.observe(None)
        self.assertEqual(gate.observe(btc), frozenset())
        self.assertEqual(gate.observe(btc), btc)
        self.assertEqual(gate.observe(frozenset()), btc)
        self.assertEqual(gate.observe(frozenset()), frozenset())

    def test_all_ablation_dimensions_and_equal_controls_are_reported(self):
        result = run_allocation_ablation(tape(), folds=FOLDS)
        reports = result["folds"]["fixture"]["scenarios"]["base"]
        self.assertEqual(reports["cash"]["net_pnl"], 0)
        self.assertLess(reports["partial"]["turnover_quote"], reports["instant"]["turnover_quote"])
        self.assertLess(reports["penalty"]["turnover_quote"], reports["instant"]["turnover_quote"])
        self.assertLess(reports["persistence"]["mean_planned_exposure"], CAP * len(SYMBOLS))
        for name in VARIANTS:
            self.assertAlmostEqual(reports[name]["mean_planned_exposure"],
                                   reports[name + "_exposure_matched_equal"]["mean_planned_exposure"])
            self.assertEqual(reports[name]["events"]["decision_ticks"], 3)

    def test_bad_prior_volume_cannot_fill_and_missing_history_breaks_cadence(self):
        blocked = run_allocation_ablation(tape(volume=0), folds=FOLDS)["folds"]["fixture"]
        for archive in blocked["scenarios"].values():
            for name in VARIANTS:
                self.assertEqual(archive[name]["turnover_quote"], 0)
        gaps = run_allocation_ablation(tape(missing=("BTCUSDT", -1)), folds=FOLDS)
        self.assertGreater(gaps["folds"]["fixture"]["scenarios"]["base"]["instant"]
                           ["events"]["feature_abstentions"], 0)

    def test_inputs_order_does_not_change_outputs_and_duplicate_fails(self):
        rows = tape()
        self.assertEqual(run_allocation_ablation(rows, folds=FOLDS),
                         run_allocation_ablation(reversed(rows), folds=FOLDS))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            run_allocation_ablation(rows + [rows[0]], folds=FOLDS)
