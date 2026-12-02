import hashlib
import io
import unittest
import zipfile
from dataclasses import replace

from scripts.research import phase2_backtest as r


def market(count=760, start=0):
    return [r.Hour(start + i * r.HOUR, 100, 101, 99, 100, 90_000) for i in range(count)]


def synth_archive(*, incomplete=False):
    month = "2025-01"
    first = r.epoch("2025-01-01")
    count = 31 * 24 - int(incomplete)
    rows = []
    for i in range(count):
        t = first + i * r.HOUR
        rows.append(f"{t * 10**6},100,101,99,100,10,{(t + r.HOUR) * 10**6 - 1},90000,8,3,50,0")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as f:
        f.writestr(f"TAOUSDT-1h-{month}.csv", "\n".join(rows))
    return buf.getvalue()


class PhaseTwoTests(unittest.TestCase):
    def test_checksum_and_complete_month(self):
        archive = synth_archive()
        self.assertEqual(
            len(r.read_archive(archive, hashlib.sha256(archive).hexdigest(), "TAO", "2025-01")), 744
        )
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            r.read_archive(archive, "f" * 64, "TAO", "2025-01")
        bad = synth_archive(incomplete=True)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            r.read_archive(bad, hashlib.sha256(bad).hexdigest(), "TAO", "2025-01")

    def test_timestamp_normalization(self):
        epoch = r.epoch("2025-01-01")
        self.assertEqual(r.utc_epoch(epoch * 1000), epoch)
        self.assertEqual(r.utc_epoch(epoch * 10**6), epoch)
        with self.assertRaises(ValueError):
            r.utc_epoch(epoch * 10**6 + 1)

    def test_features_no_future_leak_and_one_hour_lag(self):
        rows = market()
        i = 723
        edit = replace(rows[i], close=106, high=107)
        rows[i] = edit
        first = r.features("TAO", rows)
        boundary = rows[724].ts
        self.assertFalse(
            first[boundary - 3 * r.HOUR].breakout if boundary - 3 * r.HOUR in first else False
        )
        self.assertTrue(first[boundary + r.HOUR].breakout)
        rows[735] = replace(rows[735], close=300, high=300)
        second = r.features("TAO", rows)
        self.assertEqual(
            {t: x for t, x in first.items() if t < rows[735].ts},
            {t: x for t, x in second.items() if t < rows[735].ts},
        )

    def test_cross_sectional_determinism(self):
        ctx = [
            r.Context("SOL", True, False, 0.2, True),
            r.Context("TAO", True, True, 0.2, False),
            r.Context("AAVE", True, False, 0.3, True),
            r.Context("PENDLE", False, True, 0.5, True),
        ]
        self.assertEqual(r.candidates(ctx, "momentum"), {"AAVE", "SOL"})
        self.assertEqual(r.candidates(ctx, "breakout"), {"TAO"})
        self.assertEqual(r.candidates(ctx, "reversion"), {"SOL", "AAVE"})
        self.assertEqual(r.candidates(ctx, "cash"), set())

    def test_mark_to_market_and_gap_exit_after_costs(self):
        rows = market(5)
        rows[2] = replace(rows[2], open=96, low=95)
        context = {"TAO": {r.HOUR: r.Context("TAO", True, True, 0.2, False)}}
        result = r.simulate({"TAO": rows}, context, "breakout", 0, 4 * r.HOUR, 15)
        high = r.simulate({"TAO": rows}, context, "breakout", 0, 4 * r.HOUR, 35)
        self.assertEqual(result.trades, 1)
        self.assertAlmostEqual(result.net_return, 0.96 * (1 - 0.0015) / (1 + 0.0015) - 1)
        self.assertAlmostEqual(result.max_drawdown, -result.net_return)
        self.assertLess(high.net_return, result.net_return)
        self.assertEqual(
            r.simulate({"TAO": rows}, context, "cash", 0, 4 * r.HOUR, 35).net_return, 0
        )

    def test_split_boundary_no_new_trade(self):
        hours = market(4)
        context = {"TAO": {3 * r.HOUR: r.Context("TAO", True, True, 0.2, False)}}
        self.assertEqual(
            r.simulate({"TAO": hours}, context, "breakout", 0, 3 * r.HOUR, 15).trades, 0
        )


if __name__ == "__main__":
    unittest.main()
