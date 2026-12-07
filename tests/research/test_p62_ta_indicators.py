"""Independent hand values and edge cases for the TA indicator kernel."""

from collections import namedtuple
from math import sqrt
import unittest

from src.research.p62.ta_indicators import calculate

Bar = namedtuple("Bar", "open high low close volume")


def rows(values, volumes=None):
    if volumes is None:
        volumes = [1] * len(values)
    return [Bar(c, c + 1, c - 1, c, v) for c, v in zip(values, volumes)]


class IndicatorsTest(unittest.TestCase):
    def test_linear_hand_values(self):
        out = calculate(rows(range(100, 160)))
        self.assertEqual(out["sma_20"], 149.5)
        self.assertEqual(out["ema_20"], 149.5)
        self.assertAlmostEqual(out["roc_10_pct"], 1000 / 149)
        self.assertEqual(out["rsi_14"], 100)
        self.assertEqual(out["macd_12_26"], 7)
        self.assertEqual(out["macd_signal_9"], 7)
        self.assertEqual(out["macd_histogram"], 0)
        self.assertAlmostEqual(out["bb_upper_20"], 149.5 + 2 * sqrt(33.25))
        self.assertAlmostEqual(out["bb_lower_20"], 149.5 - 2 * sqrt(33.25))
        self.assertEqual(out["atr_14"], 2)
        self.assertEqual(out["plus_di_14"], 50)
        self.assertEqual(out["minus_di_14"], 0)
        self.assertEqual(out["adx_14"], 100)
        self.assertEqual(out["ichimoku_tenkan_9"], 155)
        self.assertEqual(out["ichimoku_kijun_26"], 146.5)
        self.assertEqual(out["ichimoku_span_a_unshifted"], 150.75)
        self.assertEqual(out["ichimoku_span_b_unshifted_52"], 133.5)
        self.assertEqual(out["supertrend_10_3"], 153)
        self.assertEqual(out["vwap_typical_20"], 149.5)
        self.assertEqual(out["obv"], 59)
        self.assertEqual(out["mfi_14"], 100)
        self.assertEqual(out["volume_ratio_20"], 1)
        self.assertIsNone(out["stoch_rsi_14"])

    def test_indicator_warmup_boundaries(self):
        data = rows(range(100, 155))
        for name, first in {"ema_20": 20, "rsi_14": 15, "atr_14": 15,
                            "adx_14": 28, "macd_12_26": 26, "macd_signal_9": 34,
                            "ichimoku_span_b_unshifted_52": 52, "vwap_typical_20": 20,
                            "bb_width_ratio_20": 40, "supertrend_10_3": 11}.items():
            with self.subTest(name=name):
                self.assertIsNone(calculate(data[:first - 1])[name])
                self.assertIsNotNone(calculate(data[:first])[name])

    def test_wilder_seed_and_update(self):
        data = rows(list(range(100, 115)) + [100])
        out = calculate(data)
        self.assertAlmostEqual(out["rsi_14"], 100 * 13 / 27)
        self.assertAlmostEqual(out["atr_14"], (13 * 2 + 15) / 14)

    def test_stoch_rsi_uses_only_prior_values(self):
        data = rows([100 + (i * 13) % 29 for i in range(59)])
        calc = [calculate(data[:i])["rsi_14"] for i in range(46, 60)]
        expected = 100 * (calc[-1] - min(calc)) / (max(calc) - min(calc))
        actual = calculate(data)
        self.assertAlmostEqual(actual["stoch_rsi_14"], expected)
        self.assertIsNotNone(actual["stoch_rsi_k_3"])
        self.assertIsNotNone(actual["stoch_rsi_d_3"])

    def test_flat_and_zero_volume(self):
        out = calculate([Bar(100, 100, 100, 100, 0)] * 60)
        self.assertEqual(out["rsi_14"], 50)
        self.assertEqual(out["obv"], 0)
        self.assertEqual(out["adx_14"], 0)
        self.assertEqual(out["atr_14"], 0)
        self.assertEqual(out["bb_width_20"], 0)
        for key in ("vwap_typical_20", "mfi_14", "volume_ratio_20", "bb_width_ratio_20",
                    "stoch_rsi_14", "stoch_rsi_d_3"):
            self.assertIsNone(out[key])

    def test_volume_weight_and_zero_move(self):
        data = rows([100] * 19 + [110, 110, 105], [1] * 19 + [2, 8, 3])
        self.assertAlmostEqual(calculate(data[:20])["vwap_typical_20"], 2120 / 21)
        self.assertEqual(calculate(data[:20])["obv"], 2)
        self.assertEqual(calculate(data[:21])["obv"], 2)
        self.assertEqual(calculate(data)["obv"], -1)
        self.assertEqual(calculate(data[:21])["mfi_14"], 100)
        self.assertAlmostEqual(calculate(data)["mfi_14"], 100 * 220 / 535)

    def test_prefix_repeatability_and_unshifted_bands(self):
        base = rows(list(range(100, 160)))
        advanced = base + rows([190, 180, 170])
        frozen = calculate(base)
        self.assertEqual(frozen, calculate(advanced[:len(base)]))
        self.assertEqual(frozen["ichimoku_span_b_unshifted_52"], 133.5)
        self.assertNotEqual(frozen["ichimoku_span_b_unshifted_52"],
                            calculate(advanced)["ichimoku_span_b_unshifted_52"])


if __name__ == "__main__":
    unittest.main()
