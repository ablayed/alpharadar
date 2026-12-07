"""Synthetic radar regression cases, with no network or SQLite dependencies."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
import unittest

from src.research.p62.market import Book, Candle, MarketError
from src.research.p62.radar import CANDLE_LIMIT, WATCH, WINDOW, radar_report

D = Decimal
END = datetime(2040, 1, 1, 0, 10, tzinfo=UTC)
NOW = END + timedelta(seconds=2)
MIN = timedelta(minutes=1)


def rows(symbol, *, end=END, price_range=None, last_volume=3, volume=1):
    prices = price_range or [100] * WINDOW
    return tuple(
        Candle(symbol, end - (len(prices) - 1 - i) * MIN,
               max(END, end), max(END, end), D(p), D(p), D(p), D(p),
               D(last_volume if i == len(prices) - 1 else volume))
        for i, p in enumerate(prices)
    )


class Spot:
    def __init__(self):
        self.rows = {symbol: rows(symbol) for symbol in WATCH}
        self.books = {s: Book(s, END, END, END, D(99), D(101), D(2), D(3)) for s in WATCH}
        self.top_calls = []
        self.candle_calls = []

    def candles(self, symbol, *, limit):
        self.candle_calls.append((symbol, limit))
        if isinstance(self.rows[symbol], MarketError):
            raise self.rows[symbol]
        return self.rows[symbol]

    def top(self, symbol):
        self.top_calls.append(symbol)
        return self.books.get(symbol)


class RadarTest(unittest.TestCase):
    def test_descriptive_math_and_labels(self):
        s = Spot()
        s.rows["ETHUSDT"] = rows("ETHUSDT", price_range=[100] * (WINDOW - 3) + [160, 120, 120])
        report = radar_report(s, lambda: NOW)
        self.assertEqual(report["mode"], "descriptive-only")
        self.assertEqual(tuple(report["symbols"]), WATCH)
        eth = report["symbols"]["ETHUSDT"]
        self.assertEqual(eth["return_pct"], D(20))
        self.assertEqual(eth["max_close_drawdown_pct"], D(-25))
        self.assertEqual(eth["relative_btc_return_pct"], D(20))
        self.assertGreater(eth["one_minute_log_return_volatility_pct"], 0)
        self.assertEqual(eth["window_direction"], "rising")
        self.assertEqual(eth["last_to_prior_mean_volume"], D(3))
        self.assertEqual(eth["window_base_volume"], D(12))
        self.assertEqual(eth["activity"], "elevated-volume")
        self.assertEqual(eth["spread_bps"], D(200))
        self.assertEqual(eth["bid_level_notional_usdt"], D(198))
        self.assertEqual(eth["ask_level_notional_usdt"], D(303))
        self.assertEqual(eth["last_close_available_at"], END)

    def test_relative_strength_is_ratio_not_return_difference(self):
        s = Spot()
        s.rows["BTCUSDT"] = rows("BTCUSDT", price_range=[100] * (WINDOW - 1) + [125])
        s.rows["ETHUSDT"] = rows("ETHUSDT", price_range=[100] * (WINDOW - 1) + [150])
        with localcontext() as ctx:
            ctx.prec = 6
            report = radar_report(s, lambda: NOW)
        self.assertEqual(report["symbols"]["ETHUSDT"]["relative_btc_return_pct"], D(20))

    def test_missing_stale_gap_duplicate_and_future_abstain(self):
        s = Spot()
        s.rows["BTCUSDT"] = ()
        s.rows["ETHUSDT"] = rows("ETHUSDT", end=END - 2 * MIN)
        s.rows["TAOUSDT"] = s.rows["TAOUSDT"][:3] + s.rows["TAOUSDT"][4:] + (
            Candle("TAOUSDT", END - WINDOW * MIN, END, END, D(10)),
        )
        s.rows["PENDLEUSDT"] += s.rows["PENDLEUSDT"][-1:]
        s.rows["AAVEUSDT"] = tuple(
            Candle(c.symbol, c.event_at, c.received_at, NOW + MIN, c.close)
            for c in s.rows["AAVEUSDT"]
        )
        report = radar_report(s, lambda: NOW)
        self.assertEqual(
            [report["symbols"][x]["horizons"]["10"]["reason"] for x in WATCH],
            ["market-missing-candles", "market-stale-candles", "market-candle-gap",
             "market-duplicate-candle", "market-missing-candles"],
        )
        self.assertEqual(s.top_calls, ["TAOUSDT"])
        self.assertEqual(report["symbols"]["TAOUSDT"]["horizons"]["5"]["status"],
                         "descriptive-only")

    def test_coverage_and_direction_agreement_are_per_horizon(self):
        s = Spot()
        s.rows["BTCUSDT"] = rows("BTCUSDT", price_range=[100] * 25 + [120] * 5 + [110])
        report = radar_report(s, lambda: NOW)
        btc = report["symbols"]["BTCUSDT"]
        self.assertEqual(s.candle_calls, [(symbol, CANDLE_LIMIT) for symbol in WATCH])
        self.assertEqual(report["horizons_minutes"], (5, 10, 30))
        self.assertEqual(btc["horizons"]["5"]["window_first_close"], END - 5 * MIN)
        self.assertEqual(btc["horizons"]["10"]["window_first_close"], END - 10 * MIN)
        self.assertEqual(btc["horizons"]["30"]["window_first_close"], END - 30 * MIN)
        self.assertEqual(btc["horizons"]["5"]["window_direction"], "falling")
        self.assertEqual(btc["horizons"]["30"]["window_direction"], "rising")
        self.assertEqual(btc["regime"]["label"], "mixed-directions")
        eth = report["symbols"]["ETHUSDT"]
        self.assertEqual(eth["horizons"]["30"]["reason"], "market-insufficient-candles")
        self.assertEqual(eth["regime"]["status"], "unavailable")
        self.assertIn("relative_btc_return_pct", eth["horizons"]["5"])
        self.assertNotIn("relative_btc_return_pct", eth["horizons"]["30"])

    def test_ranking_relative_baseline_ties_and_explicit_missing(self):
        s = Spot()
        s.rows["TAOUSDT"] = rows("TAOUSDT", price_range=[100] * 10 + [150])
        for symbol in ("ETHUSDT", "AAVEUSDT"):
            s.rows[symbol] = rows(symbol, price_range=[100] * 10 + [125])
        s.rows["PENDLEUSDT"] = rows("PENDLEUSDT", end=END - MIN)
        ranking = radar_report(s, lambda: NOW)["ranking"]
        self.assertEqual(ranking["horizon_minutes"], 10)
        self.assertEqual([v["symbol"] for v in ranking["ranked"]],
                         ["TAOUSDT", "AAVEUSDT", "ETHUSDT"])
        self.assertEqual([v["rank"] for v in ranking["ranked"]], [1, 2, 3])
        self.assertEqual([v["relative_btc_return_pct"] for v in ranking["ranked"]],
                         [D(50), D(25), D(25)])
        self.assertEqual(ranking["unranked"], {"PENDLEUSDT": "unaligned-btc-window"})
        s.rows["BTCUSDT"] = ()
        ranking = radar_report(s, lambda: NOW)["ranking"]
        self.assertEqual(ranking["ranked"], [])
        self.assertEqual(set(ranking["unranked"].values()), {"btc-unavailable"})

    def test_misaligned_btc_relative_rejected_but_own_window_usable(self):
        s = Spot()
        s.rows["ETHUSDT"] = rows("ETHUSDT", end=END - MIN)
        records = radar_report(s, lambda: NOW)["symbols"]
        eth = records["ETHUSDT"]
        self.assertEqual(eth["status"], "descriptive-only")
        self.assertEqual(eth["relative_btc_reason"], "unaligned-btc-window")
        self.assertNotIn("relative_btc_return_pct", eth)
        s.rows["BTCUSDT"] = MarketError("market-transport")
        records = radar_report(s, lambda: NOW)["symbols"]
        self.assertEqual(records["BTCUSDT"]["reason"], "market-transport")
        self.assertEqual(records["ETHUSDT"]["relative_btc_reason"], "btc-unavailable")

    def test_quote_quality_is_independent_and_zero_volume_unrated(self):
        s = Spot()
        s.books["BTCUSDT"] = Book("BTCUSDT", END - MIN, END, END, D(99), D(101), D(2), D(3))
        s.books["ETHUSDT"] = Book("ETHUSDT", END, END, NOW + MIN, D(99), D(101), D(2), D(3))
        del s.books["TAOUSDT"]
        s.books["PENDLEUSDT"] = s.books["AAVEUSDT"]
        s.rows["AAVEUSDT"] = rows("AAVEUSDT", volume=0)
        report = radar_report(s, lambda: NOW)["symbols"]
        for symbol, expected in zip(WATCH, (
            "market-stale-book", "market-future-book", "market-missing-book", "market-mixed-symbols",
        )):
            item = report[symbol]
            self.assertEqual(item["status"], "descriptive-only")
            self.assertEqual(item["liquidity_reason"], expected)
            self.assertNotIn("spread_bps", item)
        self.assertEqual(report["AAVEUSDT"]["activity"], "comparison-unavailable")


if __name__ == "__main__":
    unittest.main()
