from datetime import timedelta
from unittest import TestCase

from test_p62_strategy_screen import HOUR, START, tape

from src.research.p62.strategy_screen import (
    ABLATION_POLICIES,
    SYMBOLS,
    ReplayBar,
    run_lower_turnover_ablation,
    run_screen,
)


class TurnoverAblationTests(TestCase):
    @staticmethod
    def rows():
        return [
            ReplayBar(s, START + i * HOUR, 100 + i, 101 + i, 1_000_000)
            for s in SYMBOLS for i in range(-26, 74)
        ]

    def test_native_baseline_parity_and_distinct_scheduled_cadence(self):
        rows = self.rows()
        folds = (("case", START, START + 72 * HOUR),)
        native = run_screen(rows, folds=folds)["folds"]["case"]["scenarios"]
        variants = run_lower_turnover_ablation(iter(rows), folds=iter(folds))["variants"]
        reports = {
            k: v["screen"]["folds"]["case"]["scenarios"]["base"] for k, v in variants.items()
        }
        for name, report in reports["baseline"].items():
            self.assertEqual(report, native["base"][name])
        count = reports["baseline"]["momentum_24h"]["events"]["mark_attempts"]
        for v in reports.values():
            self.assertEqual(v["momentum_24h"]["events"]["mark_attempts"], count)
            self.assertEqual(v["static_five_equal"], reports["baseline"]["static_five_equal"])
        for name in ABLATION_POLICIES:
            baseline = reports["baseline"][name]
            cadence = reports["cadence_only"][name]
            band = reports["band_only"][name]
            both = reports["both"][name]
            self.assertEqual(baseline["events"]["decision_ticks"], 18)
            self.assertEqual(cadence["events"]["decision_ticks"], 3)
            self.assertEqual(band["events"]["decision_ticks"], 18)
            self.assertEqual(both["events"]["decision_ticks"], 3)
            self.assertLess(cadence["turnover_quote"], baseline["turnover_quote"])
            self.assertLess(band["turnover_quote"], baseline["turnover_quote"])
            self.assertGreater(band["events"]["weight_band_suppressed_orders"], 0)
            control = f"{name}_planned_exposure_dynamic_equal_weight"
            self.assertEqual(reports["baseline"][control], reports["band_only"][control])

    def test_missing_first_cohort_bar_does_not_change_static_benchmark_by_cadence(self):
        rows = [
            b for b in self.rows()
            if (b.symbol, b.opened_at) != (SYMBOLS[0], START - 24 * HOUR)
        ]
        folds = (("case", START, START + 72 * HOUR),)
        variants = run_lower_turnover_ablation(rows, folds=folds)["variants"]
        for scenario in ("low", "base", "stress"):
            controls = [
                v["screen"]["folds"]["case"]["scenarios"][scenario]["static_five_equal"]
                for v in variants.values()
            ]
            self.assertTrue(all(x == controls[0] for x in controls))

    def test_no_cadence_changes_to_short_base_fixture(self):
        folds = (("case", START, START + timedelta(hours=12)),)
        reports = run_lower_turnover_ablation(tape(), folds=folds)
        self.assertFalse(reports["confirmatory"])
        both = reports["variants"]["both"]
        self.assertEqual(both["decision_cadence_hours"], 24)
        self.assertEqual(both["no_trade_weight_band_pct_points"], 5)
