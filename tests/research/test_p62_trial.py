"""Offline trial acceptance: real paper entry point, fake clocks and market feed."""
from contextlib import closing
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from src.research.p62.__main__ import run_once
from src.research.p62.market import Book, Candle, MarketError
from src.research.p62.paper import PaperAccount
from src.research.p62.trial import TrialLocked, paper_process_lock, trial_status, unattended_trial

D = Decimal
START = datetime(2040, 1, 1, 0, 8, 5, tzinfo=UTC)


class Feed:
    def __init__(self):
        self.wall = self.elapsed = 0.0
        self.candle_hook = self.sleep_hook = lambda: None
        self.candle_calls = self.book_calls = 0
        self.fail_book_calls = set()

    def clock(self):
        return START + timedelta(seconds=self.wall)

    def steady(self):
        return self.elapsed

    def sleep(self, seconds):
        self.wall += seconds
        self.elapsed += seconds
        self.sleep_hook()

    def candles(self, symbol):
        self.candle_calls += 1
        self.candle_hook()
        now = self.clock()
        end = now.replace(second=0, microsecond=0)
        return tuple(Candle(symbol, end - timedelta(minutes=i), now, now, D("60000"))
                     for i in reversed(range(6)))

    def top(self, symbol):
        self.book_calls += 1
        if self.book_calls in self.fail_book_calls:
            raise MarketError("market-transport")
        now = self.clock()
        return Book(symbol, now, now, now, D("59999"), D("60001"), D(1), D(1))


class TrialTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.account = Path(temp.name) / "paper.db"
        self.health = Path(temp.name) / "trial.db"
        self.feed = Feed()

    def execute(self, driver=run_once, **limits):
        return unattended_trial(
            self.account, self.health, self.feed, driver, self.feed.clock, self.feed.sleep,
            steady_clock=self.feed.steady, **limits,
        )

    def test_two_cycles_reopen_deduplicate_and_report_valuation_retry(self):
        self.feed.fail_book_calls = {1}
        result = self.execute(steps=2, interval_seconds=0)
        h = trial_status(self.health)
        self.assertEqual(h, result["health"])
        self.assertEqual(h["state"], "finished")
        self.assertEqual((h["cycles_started"], h["cycles_completed"]), (2, 2))
        self.assertEqual(h["opening"]["mark"]["attempts"], 2)
        self.assertEqual(h["opening"]["mark"]["attempt_reasons"], ["market-transport", "accepted"])
        self.assertIsInstance(h["opening"]["elapsed_ms"], int)
        self.assertLessEqual(h["latest_cycle"]["elapsed_ms"], h["stop_elapsed_ms"])
        self.assertGreaterEqual(h["stop_utc"], h["opening"]["utc"])
        self.assertEqual(h["opening"]["mark"]["equity"], "1000.00000000000")
        self.assertEqual(result["counts"]["decision_feed_usable"], 1)
        self.assertEqual(result["counts"]["no_duplicate_journal_write"], 1)
        self.assertEqual(result["counts"]["settlement:filled"], 1)
        self.assertIsNotNone(result["terminal_mark"]["book"])
        self.assertLess(result["performance"]["strategy_marked_change"], 0)
        with PaperAccount(self.account) as reopened:
            self.assertEqual(result["account"], reopened.status())
            self.assertEqual(h["latest_cycle"]["journal_sha256"], reopened.status()["journal_sha256"])
            self.assertEqual(h["latest_cycle"]["journal_rows"], 2)
        with self.assertRaises(FileExistsError):
            self.execute(steps=1)

    def test_wall_step_after_request_leaves_visible_unfinished_cycle_without_decision(self):
        def jump():
            self.feed.wall += 5

        self.feed.candle_hook = jump
        result = self.execute(steps=2)
        h = trial_status(self.health)
        self.assertEqual(result["stop_reason"], "trial-clock-discrepancy")
        self.assertEqual(h["state"], "interrupted-cycle")
        self.assertTrue(h["pending_manual_reconciliation"])
        self.assertEqual((h["cycles_started"], h["cycles_completed"]), (1, 0))
        self.assertEqual(self.feed.candle_calls, 1)
        with PaperAccount(self.account) as reopened:
            self.assertEqual(reopened.status()["journal_rows"], 0)

    def test_fresh_cli_policy_refuses_existing_account_even_without_health_file(self):
        with PaperAccount(self.account) as prior:
            self.assertEqual(prior.status()["journal_rows"], 0)
        with self.assertRaisesRegex(FileExistsError, "account already exists"):
            self.execute(steps=1, require_fresh_account=True)
        self.assertFalse(self.health.exists())
        self.assertEqual(self.feed.candle_calls, 0)
        self.assertEqual(self.feed.book_calls, 0)
        with PaperAccount(self.account) as reopened:
            self.assertEqual(reopened.status()["journal_rows"], 0)

    def test_callback_return_past_cutoff_cannot_book_an_intent(self):
        def delayed():
            self.feed.wall += 31
            self.feed.elapsed += 31

        self.feed.candle_hook = delayed
        result = self.execute(steps=2, max_seconds=30)
        self.assertIn(result["stop_reason"], {"trial-time-limit", "trial-suspend-or-overrun"})
        self.assertIsNone(result["terminal_mark"])
        self.assertEqual(result["health"]["cycles_completed"], 0)
        with PaperAccount(self.account) as reopened:
            self.assertEqual(reopened.status()["journal_rows"], 0)

    def test_suspend_during_sleep_stops_before_next_action(self):
        def suspend():
            self.feed.wall += 120
            self.feed.elapsed += 120

        self.feed.sleep_hook = suspend
        result = self.execute(steps=2)
        self.assertEqual(result["stop_reason"], "trial-suspend-or-overrun")
        self.assertEqual(result["health"]["cycles_started"], 1)
        self.assertIsNone(result["terminal_mark"])
        with PaperAccount(self.account) as account:
            pending = account.status()["pending"]
        self.assertIsNotNone(pending)
        with self.assertRaises(FileExistsError):
            self.execute(steps=1)
        self.assertTrue(result["health"]["pending_manual_reconciliation"])

    def test_existing_pending_is_not_auto_resumed(self):
        with PaperAccount(self.account) as account:
            account.decide("existing", START, self.feed.candles("BTCUSDT"))
        result = self.execute(steps=2)
        self.assertEqual(result["stop_reason"], "trial-existing-pending")
        self.assertEqual(result["health"]["opening"]["pending"], "existing")
        self.assertEqual(result["health"]["cycles_started"], 0)
        self.assertEqual(self.feed.book_calls, 0)

    def test_health_integrity_detection_and_one_shot_path_reservation(self):
        self.execute(steps=1)
        with closing(sqlite3.connect(self.health)) as db, db:
            db.execute("UPDATE events SET body='{}' WHERE seq=2")
        self.assertEqual(trial_status(self.health)["state"], "corrupt")
        self.assertFalse(trial_status(self.health).get("pending_manual_reconciliation", False))
        with self.assertRaises(FileExistsError):
            self.execute(steps=1)

    def test_short_runtime_and_invalid_hard_limits(self):
        for limits in ({"steps": 41}, {"max_seconds": 3601}, {"interval_seconds": 121}):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                self.execute(**limits)
        result = self.execute(steps=8, max_seconds=20)
        self.assertEqual(result["completed_steps"], 1)
        self.assertEqual(result["stop_reason"], "trial-time-limit")
        self.assertLess(self.feed.elapsed, 20)

    def test_process_death_keeps_durable_unfinished_witness_and_no_resume(self):
        code = """
import sys, time
from test_p62_trial import Feed
from src.research.p62.trial import unattended_trial
feed = Feed()
def driver(*args):
    print("cycled", flush=True)
    time.sleep(30)
unattended_trial(sys.argv[1], sys.argv[2], feed, driver, feed.clock, feed.sleep)
"""
        with subprocess.Popen(
            [sys.executable, "-B", "-c",
             "import sys;sys.path.insert(0,'tests/research');\n" + code,
             str(self.account), str(self.health)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        ) as proc:
            try:
                self.assertEqual(proc.stdout.readline().strip(), "cycled")
                self.assertEqual(trial_status(self.health)["state"], "active")
            finally:
                proc.kill()
                proc.wait(timeout=5)
        h = trial_status(self.health)
        self.assertEqual(h["state"], "unfinished")
        self.assertEqual((h["cycles_started"], h["cycles_completed"]), (1, 0))
        self.assertTrue(h["pending_manual_reconciliation"])
        with self.assertRaises(FileExistsError):
            self.execute(steps=1)
        with PaperAccount(self.account) as reopened:
            self.assertEqual(reopened.status()["journal_rows"], 0)

    def test_os_releases_lock_after_holder_is_killed(self):
        code = (
            "import sys,time;"
            "from src.research.p62.trial import paper_process_lock;"
            "p=paper_process_lock(sys.argv[1]);p.__enter__();"
            "print('locked',flush=True);time.sleep(30)"
        )
        with subprocess.Popen(
            [sys.executable, "-B", "-c", code, str(self.account)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        ) as proc:
            try:
                self.assertEqual(proc.stdout.readline().strip(), "locked")
                with self.assertRaises(TrialLocked):
                    with paper_process_lock(self.account):
                        self.fail("concurrent lock acquisition succeeded")
            finally:
                proc.kill()
                proc.wait(timeout=5)
        with paper_process_lock(self.account):
            self.assertTrue(self.account.with_name("paper.db.lock").exists())


if __name__ == "__main__":
    unittest.main()
