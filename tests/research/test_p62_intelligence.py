"""Synthetic-only acceptance tests for longer-horizon descriptive intelligence."""
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
import unittest

from src.research.p62.intelligence import intelligence_report, synthetic_intelligence
from src.research.p62.market import Book, Candle
from src.research.p62.radar import WATCH

D = Decimal
ANCHOR = datetime(2040, 8, 1, tzinfo=UTC)
NOW = ANCHOR + timedelta(seconds=2)


def candle(symbol, hours, price, *, delay=0):
    time = ANCHOR + timedelta(hours=hours)
    received = time + timedelta(seconds=delay)
    p = D(price)
    return Candle(symbol, time, received, received, p, p, p, p,
                  D(3 if hours == 0 else 1))


def book(symbol, *, age=0, size="10", ask="100.1"):
    at = NOW - timedelta(seconds=age)
    return Book(symbol, at, at, at, D(100), D(ask), D(size), D(size))


def series(symbol, slope=0):
    return [candle(symbol, i, 100 + (i + 24) * slope) for i in range(-24, 1)]


class LongerHorizonTests(unittest.TestCase):
    def test_exact_aligned_horizons_and_stable_tie_under_decimal_context(self):
        prices = {s: series(s, int(s != "BTCUSDT")) for s in WATCH}
        quotes = {s: book(s) for s in WATCH}
        a = intelligence_report(prices, quotes, NOW)
        with localcontext() as ambient:
            ambient.prec = 6
            b = intelligence_report(prices, quotes, NOW)
        self.assertEqual(a, b)
        self.assertEqual(a["common_hourly_close"], ANCHOR)
        self.assertEqual(a["mode"], "descriptive-only")
        self.assertEqual(a["symbols"]["ETHUSDT"]["horizons"]["24"]["relative_btc_return_pct"], 24)
        self.assertEqual(a["symbols"]["ETHUSDT"]["horizons"]["24"]["volume"]["unusual_volume"], True)
        rank = a["ranking"]["relative_to_btc"]["24"]
        self.assertEqual([r["symbol"] for r in rank["rows"]], sorted(set(WATCH) - {"BTCUSDT"}))
        self.assertEqual(a["regime"]["btc_label"], "flat-4h/flat-24h")
        self.assertEqual(a["regime"]["24h_covered_symbols"], 5)

    def test_missing_latest_hour_not_replaced_with_older_or_late_data(self):
        prices = {s: series(s) for s in WATCH}
        prices["ETHUSDT"][-1] = candle("ETHUSDT", 0, 125, delay=3)
        prices["ETHUSDT"].append(candle("ETHUSDT", 1, 400))
        out = intelligence_report(prices, {}, NOW)
        h = out["symbols"]["ETHUSDT"]["horizons"]
        self.assertEqual(h["4"]["reason"], "latest-hour-unavailable")
        self.assertEqual(h["24"]["reason"], "latest-hour-unavailable")
        rel = out["ranking"]["relative_to_btc"]["24"]
        self.assertEqual(rel["unranked"]["ETHUSDT"], "latest-hour-unavailable")

    def test_gap_duplicate_and_minute_grid_rejected_per_horizon(self):
        prices = {s: series(s) for s in WATCH}
        del prices["AAVEUSDT"][6]
        prices["TAOUSDT"].append(prices["TAOUSDT"][-1])
        time = ANCHOR - timedelta(minutes=5)
        prices["PENDLEUSDT"].append(Candle("PENDLEUSDT", time, time, time, D(100)))
        out = intelligence_report(prices, {}, NOW)["symbols"]
        self.assertEqual(out["AAVEUSDT"]["horizons"]["24"]["reason"], "missing-hourly-close")
        self.assertEqual(out["AAVEUSDT"]["horizons"]["4"]["status"], "descriptive-only")
        self.assertEqual(out["TAOUSDT"]["horizons"]["4"]["reason"], "duplicate-hourly-close")
        self.assertEqual(out["PENDLEUSDT"]["horizons"]["4"]["reason"], "non-hourly-close")

    def test_cost_hurdle_ranking_rejects_future_stale_and_thin_books(self):
        prices = {s: series(s, 1) for s in WATCH}
        quotes = {"BTCUSDT": book("BTCUSDT"), "ETHUSDT": book("ETHUSDT", age=-1),
                  "AAVEUSDT": book("AAVEUSDT", age=6), "TAOUSDT": book("TAOUSDT", size="0.01")}
        out = intelligence_report(prices, quotes, NOW)
        costs = out["ranking"]["cost_reference"]
        self.assertEqual([row["symbol"] for row in costs["rows"]], ["BTCUSDT"])
        self.assertEqual(costs["unranked"], {
            "ETHUSDT": "market-future-book", "TAOUSDT": "sampled-top-depth-below-target",
            "PENDLEUSDT": "market-missing-book", "AAVEUSDT": "market-stale-book",
        })
        btc = out["symbols"]["BTCUSDT"]
        self.assertGreater(btc["book"]["round_trip_break_even_pct"], D("0.4"))
        self.assertLess(btc["horizons"]["24"]["observed_return_less_hurdle_pct_points"], 24)
        quotes["BTCUSDT"] = book("BTCUSDT", ask="101")
        wide = intelligence_report(prices, quotes, NOW)["ranking"]["cost_reference"]
        self.assertEqual(wide["unranked"]["BTCUSDT"], "sampled-spread-above-cap")

    def test_correlations_require_paired_nonconstant_returns_and_exposure_is_explicit(self):
        prices = {"BTCUSDT": series("BTCUSDT", 1), "ETHUSDT": series("ETHUSDT", 1),
                  "AAVEUSDT": series("AAVEUSDT")}
        out = intelligence_report(prices, {}, NOW,
                                  exposure_by_symbol={"BTCUSDT": D(75), "ETHUSDT": D(25)})
        pairs = {(row["left"], row["right"]): row for row in out["correlations_24h"]}
        self.assertEqual(pairs[("BTCUSDT", "ETHUSDT")]["correlation"], 1)
        self.assertEqual(pairs[("BTCUSDT", "AAVEUSDT")]["reason"], "constant-series")
        self.assertEqual(pairs[("BTCUSDT", "TAOUSDT")]["paired_hourly_returns"], 0)
        self.assertEqual(out["concentration"]["hhi"], D("0.625"))
        self.assertEqual(out["concentration"]["effective_assets"], D("1.6"))
        self.assertEqual(intelligence_report(prices, {}, NOW)["concentration"]["status"], "unavailable")

    def test_missing_btc_reference_never_promotes_other_assets(self):
        out = intelligence_report({"ETHUSDT": series("ETHUSDT")}, {}, NOW)
        rank = out["ranking"]["relative_to_btc"]["24"]
        self.assertFalse(rank["rows"])
        self.assertEqual(rank["unranked"]["ETHUSDT"], "btc-common-window-unavailable")
        self.assertEqual(out["regime"]["status"], "unavailable")

    def test_synthetic_fixture_has_all_descriptive_horizons_and_both_ranks(self):
        out = synthetic_intelligence()
        self.assertEqual(set(out["symbols"]), set(WATCH))
        self.assertTrue(all(h["status"] == "descriptive-only"
                            for s in out["symbols"].values() for h in s["horizons"].values()))
        self.assertEqual(len(out["ranking"]["relative_to_btc"]["24"]["rows"]), 4)
        self.assertEqual(len(out["ranking"]["cost_reference"]["rows"]), 5)

    def test_weekly_is_opt_in_with_169_aligned_closes_and_no_snapshot_cost_hurdle(self):
        prices = {s: [candle(s, h, 100) for h in range(-168, 1)] for s in WATCH}
        prices["BTCUSDT"][-1] = candle("BTCUSDT", 0, 120)
        prices["ETHUSDT"][-1] = candle("ETHUSDT", 0, 150)
        quotes = {s: book(s) for s in WATCH}
        default = intelligence_report(prices, quotes, NOW)
        weekly = intelligence_report(prices, quotes, NOW, include_weekly=True)
        self.assertEqual(default["horizons_hours"], (4, 24))
        self.assertNotIn("168", default["symbols"]["ETHUSDT"]["horizons"])
        self.assertEqual(weekly["horizons_hours"], (4, 24, 168))
        h = weekly["symbols"]["ETHUSDT"]["horizons"]["168"]
        self.assertEqual(h["first_close_at"], ANCHOR - timedelta(days=7))
        self.assertEqual(h["last_close_at"], ANCHOR)
        self.assertEqual(h["relative_btc_return_pct"], 25)
        self.assertNotIn("observed_return_less_hurdle_pct_points", h)
        self.assertEqual(weekly["ranking"]["cost_reference"], default["ranking"]["cost_reference"])
        self.assertEqual(weekly["regime"], default["regime"])
        self.assertEqual(weekly["ranking"]["relative_to_btc"]["168"]["rows"][0]["symbol"], "ETHUSDT")

    def test_weekly_refuses_missing_asset_close_or_btc_reference_available_only_later(self):
        prices = {s: [candle(s, h, 100) for h in range(-168, 1)] for s in WATCH}
        del prices["AAVEUSDT"][0]
        prices["BTCUSDT"][0] = candle("BTCUSDT", -168, 120, delay=168 * 3600 + 3)
        out = intelligence_report(prices, {}, NOW, include_weekly=True)
        eth = out["symbols"]["ETHUSDT"]["horizons"]["168"]
        self.assertEqual(eth["status"], "descriptive-only")
        self.assertEqual(eth["benchmark_window_reason"], "missing-hourly-close")
        rank = out["ranking"]["relative_to_btc"]["168"]
        self.assertFalse(rank["rows"])
        self.assertEqual(rank["unranked"]["AAVEUSDT"], "missing-hourly-close")
        self.assertEqual(rank["unranked"]["ETHUSDT"], "btc-common-window-unavailable")
        self.assertEqual(out["symbols"]["AAVEUSDT"]["horizons"]["24"]["status"], "descriptive-only")

    def test_weekly_synthetic_fixture_has_expected_horizons(self):
        out = synthetic_intelligence(include_weekly=True)
        self.assertTrue(all(s["horizons"]["168"]["status"] == "descriptive-only"
                            for s in out["symbols"].values()))
        self.assertEqual(len(out["ranking"]["relative_to_btc"]["168"]["rows"]), 4)

    def test_context_is_opt_in_and_uses_leave_one_out_common_horizon(self):
        prices = {s: series(s, j) for j, s in enumerate(WATCH)}
        standard = intelligence_report(prices, {}, NOW)
        contextual = intelligence_report(prices, {}, NOW, include_context=True)
        context = contextual.pop("opportunity_context")
        self.assertEqual(standard, contextual)
        self.assertEqual(context["status"], "descriptive-only")
        winner = WATCH[-1]
        row = context["symbols"][winner]["24"]
        self.assertEqual(row["return_minus_peer_mean_pct_points"], D(60))
        self.assertEqual(row["peer_count"], 4)
        self.assertIn("above-peer-mean", row["observations"])
        self.assertIn("market-missing-book", row["counterevidence"])
        self.assertEqual(context["peer_ranking"]["24"]["rows"][0]["symbol"], winner)

    def test_peer_context_does_not_rank_a_partial_peer_set(self):
        prices = {s: series(s, 1) for s in WATCH}
        del prices["BTCUSDT"][4]
        context = intelligence_report(prices, {}, NOW, include_context=True)["opportunity_context"]
        self.assertFalse(context["peer_ranking"]["24"]["rows"])
        self.assertEqual(context["symbols"]["ETHUSDT"]["24"]["missing_peers"], ("BTCUSDT",))
        self.assertEqual(context["symbols"]["BTCUSDT"]["24"]["reason"], "missing-hourly-close")
        self.assertEqual(len(context["peer_ranking"]["4"]["rows"]), 5)
