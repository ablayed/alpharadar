from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest import TestCase

from src.research.p62.strategy_screen import (
    SYMBOLS,
    ReplayBar,
    _features,
    run_screen,
)

START = datetime(2025, 4, 1, tzinfo=UTC)
HOUR = timedelta(hours=1)


def tape(*, drop=None, volume=1_000_000.0):
    return [
        ReplayBar(s, START + i * HOUR, (100 + i) * (1 + n / 10),
                  (101 + i) * (1 + n / 10), volume)
        for n, s in enumerate(SYMBOLS)
        for i in range(-26, 12)
        if (s, i) != drop
    ]


def scenarios(rows):
    result = run_screen(rows, folds=(("case", START, START + 12 * HOUR),))
    return result["folds"]["case"]["scenarios"]


class StrategyScreenTests(TestCase):
    def test_availability_lag_separates_feature_boundaries(self):
        bars = {b.opened_at: b for b in tape() if b.symbol == SYMBOLS[0]}
        before = _features(bars, START + timedelta(minutes=14))
        at = _features(bars, START + timedelta(minutes=15))
        self.assertEqual(before.previous_close, 99)
        self.assertEqual(at.previous_close, 100)

    def test_cash_and_cost_stress(self):
        r = scenarios(tape())
        self.assertEqual(r["base"]["cash"]["net_pnl"], 0)
        low = r["low"]["momentum_24h"]
        stress = r["stress"]["momentum_24h"]
        self.assertGreater(low["net_pnl"], stress["net_pnl"])
        self.assertGreater(low["same_fills_gross_pnl"], low["net_pnl"])
        self.assertEqual(low["events"]["decision_ticks"], 3)

    def test_next_open_only_and_prior_liquidity(self):
        r = scenarios(tape(drop=(SYMBOLS[0], 1)))["base"]["static_five_equal"]
        self.assertNotIn(SYMBOLS[0], r["open_units"])
        self.assertEqual(r["events"]["execution_open_unavailable"], 1)
        self.assertEqual(r["events"]["fills"], 4)
        blocked = scenarios(tape(volume=0))["base"]["static_five_equal"]
        self.assertEqual(blocked["events"]["prior_liquidity_unavailable"], 5)
        self.assertNotIn("fills", blocked["events"])

    def test_execution_candle_close_and_volume_never_size_its_own_fill(self):
        rows = tape()
        altered = [
            replace(b, close_price=1e9, quote_volume=0)
            if b.opened_at == START + HOUR else b for b in rows
        ]
        a = run_screen(rows, folds=(("case", START, START + 4 * HOUR),))
        b = run_screen(altered, folds=(("case", START, START + 4 * HOUR),))
        self.assertEqual(a, b)

    def test_missing_terminal_open_nulls_result_without_dropping_account(self):
        r = scenarios(tape(drop=(SYMBOLS[0], 10)))["base"]["static_five_equal"]
        self.assertIsNone(r["net_pnl"])
        self.assertGreater(r["open_units"][SYMBOLS[0]], 0)
        self.assertGreater(r["events"]["mark_unavailable"], 0)

    def test_rank_match_uses_common_planned_exposure(self):
        r = scenarios(tape())["base"]
        rank, matched = r["relative_strength"], r["relative_strength_planned_exposure_dynamic_equal_weight"]
        self.assertEqual(len(rank["open_units"]), 2)
        self.assertEqual(len(matched["open_units"]), 5)
        self.assertAlmostEqual(rank["mean_planned_exposure"], matched["mean_planned_exposure"])

    def test_missing_lookback_abstains(self):
        r = scenarios(tape(drop=(SYMBOLS[0], -2)))["base"]
        self.assertEqual(r["momentum_4h"]["events"]["feature_abstentions"], 3)

    def test_duplicate_rejected_and_deterministic_input_order(self):
        rows = tape()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            scenarios(rows + [rows[0]])
        self.assertEqual(scenarios(rows), scenarios(reversed(rows)))
