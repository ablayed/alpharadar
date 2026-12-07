"""Synthetic-only causal and numerical checks for payoff/downside comparison."""
from datetime import UTC, datetime, timedelta
import importlib.util
import unittest

from src.research.p62.payoff_screen import (
    _fit_linear,
    run_payoff_screen,
)
from src.research.p62.strategy_screen import SYMBOLS, ReplayBar

HOUR = timedelta(hours=1)
START = datetime(2025, 1, 1, tzinfo=UTC)
EVAL = START + 17 * timedelta(days=1)
END = EVAL + 5 * timedelta(days=1)


def fixture(late_multiplier=1.0):
    for i in range(-26, int((END - START) / HOUR)):
        t = START + i * HOUR
        for j, symbol in enumerate(SYMBOLS):
            # Distinct but finite features, close/open values and later outcomes.
            multiplier = late_multiplier if t >= EVAL else 1.0
            price = (100 + 0.15 * i + j + (i % (j + 3)) * 0.20) * multiplier
            yield ReplayBar(symbol, t, price, price * 1.001, 1_000_000)


class PayoffScreenTests(unittest.TestCase):
    def test_purge_and_train_only_transforms_count_unknown_outcomes(self):
        reports = [
            run_payoff_screen(fixture(mult), folds=(("synthetic", EVAL, END),), include_booster=False)
            for mult in (1.0, 2.0)
        ]
        first, changed = (result["folds"]["synthetic"] for result in reports)
        self.assertEqual(first["training_rows"], 16 * len(SYMBOLS))
        self.assertEqual(first["training_purged"], len(SYMBOLS))
        self.assertEqual(first["eval_boundary_purges"], len(SYMBOLS))
        self.assertLess(datetime.fromisoformat(first["last_label_at"]), EVAL)
        for name in ("empirical", "trailing_symbol_empirical", "ridge_mean_linear_q20"):
            self.assertEqual(first["models"][name]["model_details"],
                             changed["models"][name]["model_details"])
            self.assertEqual(first["models"][name]["scored"], 4 * len(SYMBOLS))
            self.assertGreaterEqual(first["models"][name]["downside_q20_pinball"], 0)
            result = first["models"][name]
            self.assertAlmostEqual(result["avg_forecast_expected_gain_residual_shift"]
                                   - result["avg_forecast_expected_loss_residual_shift"],
                                   result["average_forecast_mean"], places=12)
            self.assertEqual(result["paired_date_cluster_losses"]["paired_dates"], 4)
            forced = result["ranking_diagnostic"]
            self.assertTrue(forced["diagnostic_forced_pick_not_trading_policy"])
            self.assertEqual(forced["same_action_day_same_notional_btc_reference"]
                             ["base_pair_completed_dates"], 4)
        self.assertEqual(first["models"]["lightgbm_shallow"]["status"], "not_run")
        self.assertEqual(first["cash_net"], 0.0)

    def test_missing_future_hours_not_zero_and_allowed_date_bounds(self):
        cut = EVAL + 4 * HOUR
        raw = [row for row in fixture() if row.opened_at != cut or row.symbol != "BTCUSDT"]
        first = run_payoff_screen(raw, folds=(("synthetic", EVAL, END),),
                                  include_booster=False)["folds"]["synthetic"]
        self.assertEqual(first["models"]["empirical"]["unavailable_labels"], 1)
        with self.assertRaisesRegex(ValueError, "chronological"):
            run_payoff_screen(raw, folds=(("outside", EVAL, datetime(2026, 1, 2, tzinfo=UTC)),),
                              include_booster=False)

    def test_constant_target_linear_baselines_and_reproducibility(self):
        data = [((i / 100.0, 0.0, 1.0), -1.0) for i in range(100)]
        prediction, state = _fit_linear(data)
        self.assertEqual(prediction([(0.1, 1.0, 2.0)]), [(-1.0, -1.0)])
        self.assertEqual(state["train_feature_scales"][1:], (1.0, 1.0))

    def test_negative_payoffs_keep_cash_and_do_not_hide_forced_failures(self):
        rows = [ReplayBar(r.symbol, r.opened_at, 100.0, 100.0, r.quote_volume)
                for r in fixture() if r.opened_at != EVAL + 2 * HOUR]
        result = run_payoff_screen(rows, folds=(("synthetic", EVAL, END),),
                                  include_booster=False)["folds"]["synthetic"]
        empir = result["models"]["empirical"]
        self.assertEqual(result["scheduled_evaluable_decision_days"], 4)
        self.assertEqual(result["zero_candidate_days"], 1)
        self.assertEqual(result["missing_features_on_evaluable_days"], len(SYMBOLS))
        self.assertEqual(empir["completed_trips"], 0)
        self.assertEqual(empir["risk_gate_abstentions"], 3)
        self.assertEqual(empir["same_action_day_same_notional_btc_reference"]
                         ["base_pair_completed_dates"], 0)
        self.assertIsNone(empir["scenarios"]["base"]["marked_portfolio_drawdown"])
        forced = empir["ranking_diagnostic"]
        self.assertEqual(forced["unresolved_exits"], 1)
        self.assertIsNone(forced["scenarios"]["base"]["net_if_all_exits_resolved"])

    def test_reference_without_features_or_liquidity_is_not_substituted(self):
        absent, thin = EVAL - HOUR, EVAL + 2 * timedelta(days=1) - HOUR
        rows = [
            ReplayBar(r.symbol, r.opened_at, r.open_price, r.close_price,
                      0.0 if r.symbol == "BTCUSDT" and r.opened_at == thin else r.quote_volume)
            for r in fixture() if r.symbol != "BTCUSDT" or r.opened_at != absent
        ]
        model = run_payoff_screen(rows, folds=(("synthetic", EVAL, END),),
                                  include_booster=False)["folds"]["synthetic"]["models"]["empirical"]
        ref = model["ranking_diagnostic"]["same_action_day_same_notional_btc_reference"]
        self.assertEqual(ref["scheduled_reference_days"], 4)
        self.assertEqual(ref["reference_execution_counts"]["reference_features_unavailable"], 2)
        self.assertEqual(ref["reference_execution_counts"]["entry_liquidity_insufficient_or_unavailable"], 1)
        self.assertEqual(ref["base_pair_completed_dates"], 1)

    @unittest.skipUnless(importlib.util.find_spec("lightgbm"), "optional LightGBM unavailable")
    def test_shallow_booster_runs_repeatably_without_refit_at_evaluation(self):
        data = list(fixture())
        kwargs = {"folds": (("synthetic", EVAL, END),), "include_booster": True}
        first, second = run_payoff_screen(data, **kwargs), run_payoff_screen(data, **kwargs)
        self.assertEqual(first, second)
        model = first["folds"]["synthetic"]["models"]["lightgbm_shallow"]
        self.assertEqual(model["model_details"]["max_depth"], 2)
        self.assertGreater(model["scored"], 0)
