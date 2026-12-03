import json
import subprocess
import sys
import unittest

from scripts.research import rl_synthetic_smoke as rl


class OfflineSmokeTests(unittest.TestCase):
    def test_entry_fills_only_at_later_open_then_marks_later_close(self):
        bars = (rl.Bar(80, 90), rl.Bar(100, 100), rl.Bar(200, 300))
        book = rl.Book()
        reward = rl._step(book, bars, 1, True, 0.01, terminal=True)
        self.assertAlmostEqual(book.reserve, 0.75 + 0.25 / (200 * 1.01) * 300 * 0.99)
        self.assertAlmostEqual(reward, book.reserve - 1)
        self.assertEqual(book.quantity, 0)

    def test_old_exposure_owns_gap_until_delayed_exit(self):
        bars = (rl.Bar(100, 100), rl.Bar(100, 100), rl.Bar(40, 100))
        book = rl.Book()
        book.fill(True, 100, 0)
        reward = rl._step(book, bars, 1, False, 0, terminal=True)
        self.assertAlmostEqual(reward, -0.15)
        self.assertAlmostEqual(book.reserve, 0.85)

    def test_retaining_exposure_does_not_rebuy_or_churn(self):
        book = rl.Book()
        book.fill(True, 100, 0.0015)
        saved = (book.reserve, book.quantity, book.notional)
        book.fill(True, 104, 0.0015)
        self.assertEqual((book.reserve, book.quantity, book.notional), saved)
        self.assertEqual(book.reserve, 0.75)

    def test_state_and_support_gate(self):
        risk = rl.observe(100, 101, True)
        self.assertNotEqual(risk, rl.observe(100, 101, False))
        sample = rl.Transition(risk, True, 1, None, 1, 2)
        no_support = rl.fit([sample] * (rl.MIN_SUPPORT - 1))
        self.assertFalse(no_support.decide(risk))
        self.assertTrue(rl.fit([sample] * rl.MIN_SUPPORT).decide(risk))
        self.assertFalse(rl.fit([sample] * rl.MIN_SUPPORT).decide(rl.State(0, False)))

    def test_chronological_split_and_suffix_invariance(self):
        bars = rl.fixture()
        rows = rl._collect(bars, 400, 17, 0.0015)
        changed_test = bars[:400] + tuple(rl.Bar(10, 11) for _ in bars[400:])
        self.assertEqual(rows, rl._collect(changed_test, 400, 17, 0.0015))
        self.assertEqual(max(row.mark_bar for row in rows), 399)

    def test_cli_runs_only_explicit_fixture_and_cash_stays_flat(self):
        args = [sys.executable, "-m", "scripts.research.rl_synthetic_smoke"]
        missing = subprocess.run(args, capture_output=True, check=False)
        self.assertEqual(missing.returncode, 2)
        good = subprocess.run([*args, "--synthetic"], capture_output=True, check=True)
        output = json.loads(good.stdout)
        self.assertEqual(output["status"], "SYNTHETIC_SMOKE_ONLY_NO_PROMOTION")
        self.assertEqual(output["training_last_mark_bar"], 399)
        for results in output["results"].values():
            self.assertTrue(all(value == 0 for value in results["cash"].values()))


if __name__ == "__main__":
    unittest.main()
