"""Synthetic acceptance tests for the opt-in technical intelligence layer."""
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from io import StringIO
from json import loads
from unittest import TestCase
from unittest.mock import patch

from src.research.p62.__main__ import main
from src.research.p62.intelligence import intelligence_report
from src.research.p62.market import Candle
from src.research.p62.radar import WATCH
from src.research.p62.technical import _bucket, _floor, _prior, technical_snapshot

HOUR = timedelta(hours=1)
ANCHOR = datetime(2040, 2, 1, tzinfo=UTC)


def candle(at, value=100, symbol="BTCUSDT", delay=timedelta()):
    d = Decimal(value)
    return Candle(symbol, at, at + delay, at + delay, d, d, d + 1, d - 1, Decimal(2))


def hours(n=120, end=ANCHOR, symbol="BTCUSDT"):
    return [candle(end - (n-i-1)*HOUR, 100+i, symbol) for i in range(n)]


class TechnicalReportTests(TestCase):
    def test_calendar_utc_boundaries(self):
        point = ANCHOR.replace(day=29, hour=9, minute=17)
        self.assertEqual(_floor(point, "1mo"), ANCHOR)
        self.assertEqual(_prior(datetime(2040, 3, 1, tzinfo=UTC), "1mo"), ANCHOR)
        self.assertEqual(_floor(point, "1w").weekday(), 0)
        self.assertEqual(_floor(point, "4h"), point.replace(hour=8, minute=0))

    def test_aggregate_true_ohlcv_and_available_clock(self):
        end = ANCHOR
        rows = [candle(end - 3*HOUR, 123, delay=4*HOUR),
                candle(end - 2*HOUR, 101), candle(end - HOUR, 150), candle(end, 114)]
        bar, reason = _bucket({row.event_at: row for row in rows}, start=end-4*HOUR,
                              end=end, step=HOUR)
        self.assertIsNone(reason)
        self.assertEqual((bar.open, bar.high, bar.low, bar.close, bar.volume),
                         (123.0, 151.0, 100.0, 114.0, 8.0))
        self.assertEqual(bar.available_at, end + HOUR)

    def test_late_latest_does_not_fall_back_to_previous(self):
        data = [*hours()[:-1], candle(ANCHOR, delay=timedelta(seconds=3))]
        report = technical_snapshot(data, "BTCUSDT", ANCHOR, timeframes=("1h", "4h"))
        self.assertTrue(all(x["status"] == "unavailable" for x in report["timeframes"].values()))
        assert report["timeframes"]["1h"]["reason"] == "gap-or-delayed-source-close"
        self.assertEqual(
            technical_snapshot(data, "BTCUSDT", ANCHOR+timedelta(seconds=3),
                               timeframes=("1h",))["timeframes"]["1h"]["closed_bars"], 120,
        )

    def test_gap_breaks_warmup_not_bridged(self):
        data = hours()
        del data[-7]
        r = technical_snapshot(data, "BTCUSDT", ANCHOR, timeframes=("1h",))["timeframes"]["1h"]
        self.assertEqual(r["closed_bars"], 6)
        self.assertIsNone(r["indicator_values"]["ema_20"])

    def test_future_duplicate_does_not_change_previous_result(self):
        data = hours()
        expect = technical_snapshot(data, "BTCUSDT", ANCHOR, timeframes=("1h", "4h"))
        extra = candle(ANCHOR+HOUR, 4242, symbol="ETHUSDT")
        self.assertEqual(expect, technical_snapshot([*data, extra, extra], "BTCUSDT", ANCHOR,
                                                    timeframes=("1h", "4h")))
        duplicate = technical_snapshot([*data, data[-1]], "BTCUSDT", ANCHOR, timeframes=("1h",))
        self.assertEqual(duplicate["timeframes"]["1h"]["reason"], "duplicate-source-close")

    def test_native_15min_and_weekly_monthly_no_upsampling(self):
        fifteen = timedelta(minutes=15)
        data = [candle(ANCHOR-fifteen*i) for i in reversed(range(24))]
        a = technical_snapshot(data, "BTCUSDT", ANCHOR, base_minutes=15)
        self.assertEqual(a["timeframes"]["5m"]["reason"], "source-too-coarse")
        self.assertEqual(a["timeframes"]["4h"]["closed_bars"], 1)
        prior = _prior(ANCHOR, "1mo")
        january = hours(int((ANCHOR-prior)/HOUR))
        m = technical_snapshot(january, "BTCUSDT", ANCHOR, timeframes=("1w", "1mo"))
        self.assertEqual(m["timeframes"]["1mo"]["closed_bars"], 1)
        self.assertGreaterEqual(m["timeframes"]["1w"]["closed_bars"], 3)

    def test_radar_opt_in_preserves_existing_rankings(self):
        data = {s: hours(symbol=s) for s in WATCH}
        base = intelligence_report(data, {}, ANCHOR, include_context=True)
        tech = intelligence_report(data, {}, ANCHOR, include_context=True, include_technical=True)
        self.assertDictEqual(base, {k: v for k, v in tech.items() if k != "technical"})
        self.assertEqual(set(tech["technical"]), set(WATCH))
        self.assertEqual(tech["technical"]["BTCUSDT"]["mode"], "descriptive-only")
        self.assertEqual(tech["technical"]["BTCUSDT"]["timeframes"]["1h"]["evidence"]["trend"],
                         "close-above-ema20")


    def test_demo_entry_never_opens_network_or_execution(self):
        out = StringIO()
        with (redirect_stdout(out),
              patch("src.research.p62.__main__.BitgetSpot", side_effect=AssertionError("network")),
              patch("src.research.p62.__main__._local_database", side_effect=AssertionError("db"))):
            self.assertEqual(main(["--synthetic-technical"]), 0)
        report = loads(out.getvalue())
        self.assertEqual(set(report["technical"]), set(WATCH))
        self.assertEqual(report["technical"]["BTCUSDT"]["timeframes"]["15m"]["reason"],
                         "source-too-coarse")
        annual = report["technical"]["BTCUSDT"]["timeframes"]["1mo"]
        self.assertEqual(annual["closed_bars"], 1)
        self.assertIsNone(annual["indicator_values"]["ema_20"])
        self.assertNotIn("order", report)
