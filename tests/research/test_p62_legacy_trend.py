from datetime import UTC, datetime, timedelta
from decimal import Decimal
import unittest

from src.research.p62.legacy_trend import legacy_flags
from src.research.p62.market import Candle

MONDAY = datetime(2040, 1, 2, 0, 15, tzinfo=UTC)


class LegacyTrendTests(unittest.TestCase):
    def test_original_clock_full_windows_and_2300_preference(self):
        end = MONDAY.replace(minute=0)
        rows = []
        for i in range(200):
            t = end - timedelta(days=i)
            rows.append(Candle("BTCUSDT", t, t, t, Decimal(200 - i)))
        fallback = end - timedelta(hours=1)
        rows.append(Candle("BTCUSDT", fallback, fallback, fallback, Decimal(1)))
        self.assertTrue(legacy_flags(rows, MONDAY)["BTC-TREND"])
        self.assertTrue(legacy_flags(rows, MONDAY)["BTC-50/200"])
        self.assertFalse(legacy_flags(rows[1:], MONDAY)["BTC-TREND"])
        self.assertEqual(legacy_flags(rows[2:], MONDAY)["status"], "unavailable")
        self.assertEqual(legacy_flags(rows, MONDAY + timedelta(days=1))["status"],
                         "not-original-decision-clock")
        future = Candle("BTCUSDT", end, end, MONDAY + timedelta(seconds=1), Decimal(300))
        self.assertFalse(legacy_flags([future] + rows[1:], MONDAY)["BTC-TREND"])
