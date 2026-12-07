from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest import TestCase

from src.research.p62.probability_screen import (
    SYMBOLS,
    TRAIN_START,
    ReplayBar,
    run_probability_screen,
)

HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
START = datetime(2025, 1, 21, tzinfo=UTC)
END = START + 3 * DAY
FOLDS = (("case", START, END),)


def tape():
    return [
        ReplayBar(symbol, TRAIN_START + i * HOUR, 100 * (1.001 ** i),
                  100 * (1.001 ** (i + 1)), 1_000_000)
        for symbol in SYMBOLS for i in range(24 * 24)
    ]


def result(rows):
    return run_probability_screen(rows, folds=FOLDS)["folds"]["case"]


class ProbabilityScreenTests(TestCase):
    def test_boundary_purges_and_one_per_day(self):
        run = result(tape())
        self.assertEqual(run["train_boundary_purges"], 5)
        self.assertEqual(run["eval_boundary_purges"], 5)
        self.assertLess(datetime.fromisoformat(run["last_train_label_available_at"]), START)
        prior = run["models"]["empirical_frequency"]
        logistic = run["models"]["ridge_logistic"]
        for model in (prior, logistic):
            self.assertEqual(model["forecast_count"], 10)
            self.assertEqual(model["scored_count"], 10)
            self.assertEqual(model["action_count"], 2)
            self.assertEqual(model["completed_round_trips"], 2)
            self.assertEqual(model["opening_notional_across_entries_not_equity"], 200)
            self.assertGreater(model["scenarios"]["base"]["completed_net_pnl"], 0)
            self.assertLess(model["scenarios"]["stress"]["completed_net_pnl"],
                            model["scenarios"]["base"]["completed_net_pnl"])
        self.assertTrue(all(a["symbol"] == "AAVEUSDT" for a in prior["actions"]))
        f = prior["forecasts"][0]
        self.assertAlmostEqual(f["brier"], (1 - f["probability"]) ** 2)
        self.assertGreater(f["log_loss"], 0)

    def test_missing_entry_and_exit_do_not_select_another_candidate(self):
        rows = tape()
        missing_entry = [
            b for b in rows if (b.symbol, b.opened_at) != ("AAVEUSDT", START + HOUR)
        ]
        action = result(missing_entry)["models"]["empirical_frequency"]["actions"][0]
        self.assertEqual((action["symbol"], action["status"]), ("AAVEUSDT", "entry_open_unavailable"))
        missing_exit = [
            b for b in rows if (b.symbol, b.opened_at) != ("AAVEUSDT", START + DAY + HOUR)
        ]
        prior = result(missing_exit)["models"]["empirical_frequency"]
        self.assertEqual(prior["actions"][0]["status"], "exit_open_unavailable")
        self.assertEqual(prior["unresolved_exits"], 1)
        self.assertIsNone(prior["scenarios"]["base"]["total_net_pnl_if_no_unresolved_exit"])

    def test_future_evaluation_candles_do_not_change_training_or_same_day_probabilities(self):
        rows = tape()
        altered = [
            replace(b, open_price=b.open_price * 0.8, close_price=b.close_price * 1.1)
            if b.opened_at > START else b for b in rows
        ]
        a, b = result(rows), result(altered)
        for k in ("logistic_coefficients", "logistic_train_only_means",
                  "logistic_train_only_scales", "train_rows", "empirical_prior"):
            self.assertEqual(a[k], b[k])
        f1 = a["models"]["ridge_logistic"]["forecasts"][:5]
        f2 = b["models"]["ridge_logistic"]["forecasts"][:5]
        self.assertEqual([x["probability"] for x in f1], [x["probability"] for x in f2])

    def test_intermediate_gap_nulls_label_but_does_not_cancel_entered_position(self):
        rows = [
            b for b in tape()
            if (b.symbol, b.opened_at) != ("AAVEUSDT", START + 3 * HOUR)
        ]
        prior = result(rows)["models"]["empirical_frequency"]
        self.assertEqual(prior["actions"][0]["symbol"], "AAVEUSDT")
        self.assertEqual(prior["actions"][0]["status"], "exit_unresolved_intermediate_gap")
        self.assertEqual(prior["unresolved_exits"], 1)
        self.assertIsNone(prior["scenarios"]["base"]["total_net_pnl_if_no_unresolved_exit"])
        first_aave = next(f for f in prior["forecasts"] if f["symbol"] == "AAVEUSDT")
        self.assertIsNone(first_aave["outcome"])
        self.assertIsNone(first_aave["brier"])

    def test_same_hour_volume_does_not_count_at_exit(self):
        rows = [
            replace(b, quote_volume=0)
            if (b.symbol, b.opened_at) == ("AAVEUSDT", START + DAY - HOUR) else b
            for b in tape()
        ]
        prior = result(rows)["models"]["empirical_frequency"]
        self.assertEqual(prior["actions"][0]["status"], "exit_liquidity_insufficient_or_unavailable")
        self.assertEqual(prior["actions"][1]["status"], "entry_liquidity_insufficient_or_unavailable")

    def test_insufficient_training_does_not_forecast_or_trade(self):
        run = run_probability_screen(tape(), folds=(("cold", TRAIN_START + DAY,
                                                     TRAIN_START + 4 * DAY),))["folds"]["cold"]
        self.assertEqual(run["status"], "insufficient_train_rows")
        self.assertEqual(run["models"], {})
