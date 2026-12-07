"""Numeric equivalence with independent NumPy calculations on synthetic bars.

This is not blanket TA-Lib parity. Bollinger bands use population SD; OBV
is zero-origin. MACD uses independent SMA seeds for both EMAs, and VWAP
uses a rolling typical-price approximation, not an anchored or trade VWAP.
"""

from collections import namedtuple
import unittest

import numpy as np

from src.research.p62.ta_indicators import calculate

Bar = namedtuple("Bar", "open high low close volume")


def _geometric_smoother(values, period, alpha):
    """Closed form for an SMA seed followed by geometric weights."""
    seed = np.mean(values[:period])
    tail = np.asarray(values[period:])
    decay = 1 - alpha
    return np.array([
        decay ** n * seed + alpha * np.dot(tail[:n], decay ** np.arange(n - 1, -1, -1))
        for n in range(len(tail) + 1)
    ])


class IndicatorReferenceTest(unittest.TestCase):
    def test_nontrivial_synthetic_series_against_numpy(self):
        i = np.arange(92, dtype=float)
        close = 83 + 0.08 * i + 5 * np.sin(i * 0.42) + 1.7 * np.cos(i * 0.17)
        close[51] = close[50]
        close[64:] += 7  # A gap exercises true range versus high-low range.
        hi = close + 0.3 + i % 5 / 4
        lo = close - 0.2 - i % 7 / 5
        vol = np.where(i % 9 == 0, 0, 23 + (i * 17) % 71)
        bars = [Bar(c, h, low, c, v) for h, low, c, v in zip(hi, lo, close, vol)]
        typical = (hi + lo + close) / 3
        delta = np.diff(close)

        def wilder(values):
            return _geometric_smoother(values, 14, 1 / 14)

        gains = wilder(np.clip(delta, 0, None))
        losses = wilder(np.clip(-delta, 0, None))
        rsi = 100 * gains / (gains + losses)
        stoch_windows = np.lib.stride_tricks.sliding_window_view(rsi, 14)
        stoch = 100 * (rsi[13:] - stoch_windows.min(axis=1)) / np.ptp(stoch_windows, axis=1)
        k = np.convolve(stoch, np.ones(3) / 3, mode="valid")
        d = np.convolve(k, np.ones(3) / 3, mode="valid")
        tr = np.maximum.reduce((hi[1:] - lo[1:], hi[1:] - close[:-1], close[:-1] - lo[1:]))
        atr = wilder(tr)
        up, down = np.diff(hi), -np.diff(lo)
        plus = wilder(np.where((up > down) & (up > 0), up, 0))
        minus = wilder(np.where((down > up) & (down > 0), down, 0))
        dx = 100 * np.abs(plus - minus) / (plus + minus)
        adx = wilder(dx)
        ema = _geometric_smoother(close, 20, 2 / 21)
        fast, slow = (
            _geometric_smoother(close, period, 2 / (period + 1)) for period in (12, 26)
        )
        macd = fast[14:] - slow
        signal = _geometric_smoother(macd, 9, 2 / 10)

        # Test first eligible windows as well as later, nontrivial prefixes.
        for name, values, first in (
            ("rsi_14", rsi, 15),
            ("atr_14", atr, 15),
            ("ema_20", ema, 20),
            ("macd_12_26", macd, 26),
            ("adx_14", adx, 28),
            ("stoch_rsi_14", stoch, 28),
            ("stoch_rsi_k_3", k, 30),
            ("stoch_rsi_d_3", d, 32),
            ("macd_signal_9", signal, 34),
        ):
            with self.subTest(indicator=name):
                self.assertIsNone(calculate(bars[:first - 1])[name])
                self.assertAlmostEqual(calculate(bars[:first])[name], values[0], places=10)

        for n in range(52, len(close) + 1):
            with self.subTest(bar_count=n):
                mid = close[n - 20:n].mean()
                sigma = close[n - 20:n].std(ddof=0)
                volume = vol[n - 20:n]
                moves = np.sign(np.diff(typical[n - 15:n]))
                flow = typical[n - 14:n] * vol[n - 14:n]
                bull_flow, bear_flow = flow[moves > 0].sum(), flow[moves < 0].sum()
                expected = {
                    "sma_20": mid,
                    "ema_20": ema[n - 20],
                    "roc_10_pct": 100 * (close[n - 1] / close[n - 11] - 1),
                    "bb_middle_20": mid,
                    "bb_upper_20": mid + 2 * sigma,
                    "bb_lower_20": mid - 2 * sigma,
                    "rsi_14": rsi[n - 15],
                    "stoch_rsi_14": stoch[n - 28],
                    "stoch_rsi_k_3": k[n - 30],
                    "stoch_rsi_d_3": d[n - 32],
                    "macd_12_26": macd[n - 26],
                    "macd_signal_9": signal[n - 34],
                    "macd_histogram": macd[n - 26] - signal[n - 34],
                    "atr_14": atr[n - 15],
                    "plus_di_14": 100 * plus[n - 15] / atr[n - 15],
                    "minus_di_14": 100 * minus[n - 15] / atr[n - 15],
                    "adx_14": adx[n - 28],
                    "vwap_typical_20": np.average(typical[n - 20:n], weights=volume),
                    "obv": np.dot(np.sign(delta[:n - 1]), vol[1:n]),
                    "mfi_14": 100 * bull_flow / (bull_flow + bear_flow),
                }
                actual = calculate(bars[:n])
                for name, value in expected.items():
                    self.assertAlmostEqual(actual[name], value, places=10, msg=name)
