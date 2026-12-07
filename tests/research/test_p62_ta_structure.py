"""Hand-calculated and causality fixtures; no market data."""
import unittest
from dataclasses import dataclass

from src.research.p62.ta_structure import calculate


@dataclass(frozen=True)
class Bar:
    open: float
    high: float
    low: float
    close: float


def bars(values: list[float]) -> list[Bar]:
    return [Bar(v - 0.3, v + 1, v - 1, v) for v in values]


class StructureTests(unittest.TestCase):
    def test_empty_and_flat(self):
        self.assertIsNone(calculate([])["market_structure"])
        out = calculate(bars([100] * 21))
        self.assertIsNone(out["support"])
        self.assertIsNone(out["resistance"])
        self.assertTrue(out["consolidation"])
        self.assertEqual(out["breakout"], "inside")

    def test_pivot_published_only_after_two_right_bars(self):
        b = bars([100, 103, 112, 108, 106])
        self.assertIsNone(calculate(b[:3])["swing_high"])
        self.assertIsNone(calculate(b[:4])["swing_high"])
        out = calculate(b)
        self.assertEqual((out["swing_high"], out["swing_high_anchor_index"],
                          out["swing_high_known_at_index"]), (113, 2, 4))
        adversarial = b[:4] + bars([125, 126, 127])
        self.assertIsNone(calculate(adversarial)["swing_high"])
        self.assertEqual(calculate(b[:4]), calculate(adversarial[:4]))

    def test_signed_fibonacci_and_registration(self):
        b = bars([105, 104, 101, 105, 110, 119, 115, 112, 108, 100, 104, 108])
        self.assertIsNone(calculate(b[:7])["fib_direction"])
        up = calculate(b[:8])
        self.assertEqual((up["fib_direction"], up["fib_start_price"], up["fib_end_price"],
                          up["fib_known_at_index"]), ("up", 100, 120, 7))
        self.assertAlmostEqual(up["fib_retracement_618"], 107.64)
        self.assertAlmostEqual(up["fib_extension_1618"], 132.36)
        down = calculate(b)
        self.assertEqual((down["fib_direction"], down["fib_start_price"], down["fib_end_price"],
                          down["fib_known_at_index"]), ("down", 120, 99, 11))
        self.assertAlmostEqual(down["fib_retracement_500"], 109.5)
        self.assertAlmostEqual(down["fib_extension_1272"], 93.288)

    def test_breakout_excludes_current_high_and_requires_close(self):
        b = bars([100] * 20)
        self.assertIsNone(calculate(b)["breakout"])
        up = calculate(b + [Bar(100, 150, 98, 120)])
        self.assertEqual((up["range_prior_high"], up["breakout"]), (101, "up"))
        self.assertFalse(up["consolidation"])
        self.assertEqual(calculate(b + [Bar(100, 150, 98, 100)])["breakout"], "inside")
        self.assertEqual(calculate(b + bars([95]))["breakout"], "down")

    def test_divergence_uses_two_confirmed_anchor_momenta(self):
        b = bars([118, 117, 116, 115, 111, 105, 100, 102, 107, 106, 104, 102,
                  99, 101, 103])
        self.assertIsNone(calculate(b[:-1])["bullish_divergence"])
        out = calculate(b)
        self.assertTrue(out["bullish_divergence"])
        self.assertEqual(out["bullish_divergence_known_at_index"], 14)
        mirrored = bars([200 - x.close for x in b])
        self.assertTrue(calculate(mirrored)["bearish_divergence"])

    def test_higher_highs_and_lows(self):
        b = bars([101, 102, 105, 103, 100, 103, 107, 105, 102, 104, 106])
        self.assertEqual(calculate(b)["market_structure"], "higher_highs_higher_lows")

    def test_candle_rules(self):
        a = Bar(10, 11, 7, 8)
        b = Bar(7.5, 12, 7, 10.5)
        self.assertEqual(calculate([a, b])["candlestick_pattern"], "bullish_engulfing")
        self.assertEqual(calculate([b, Bar(11, 12, 7, 7.5)])["candlestick_pattern"],
                         "bearish_engulfing")
        self.assertEqual(calculate([Bar(10, 11, 9, 10.04)])["candlestick_pattern"], "doji")
        self.assertEqual(calculate([Bar(10, 10, 10, 10)])["candlestick_pattern"], "none")

    def test_double_top_and_bottom_register_before_confirmation(self):
        b = bars([100, 102, 110, 106, 101, 104, 109, 105, 103, 98, 96])
        self.assertIsNone(calculate(b[:8])["chart_formation"])
        detected = calculate(b[:9])
        self.assertEqual((detected["chart_formation"], detected["chart_neckline"],
                          detected["chart_formation_known_at_index"]), ("double_top", 100, 8))
        self.assertIsNone(detected["chart_formation_confirmed_at_index"])
        self.assertEqual(calculate(b)["chart_formation_confirmed_at_index"], 9)
        mirrored = bars([200 - x.close for x in b])
        self.assertEqual(calculate(mirrored)["chart_formation"], "double_bottom")

    def test_neck_breach_before_confirmation_never_backdates_event(self):
        b = bars([100, 102, 110, 106, 101, 104, 109, 98, 97])
        self.assertIsNone(calculate(b[:-1])["chart_formation_confirmed_at_index"])
        out = calculate(b)
        self.assertEqual(out["chart_formation_known_at_index"], 8)
        self.assertEqual(out["chart_formation_confirmed_at_index"], 8)
