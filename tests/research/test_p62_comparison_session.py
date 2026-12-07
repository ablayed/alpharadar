"""Synthetic transport tests for the supervised comparison, with no external I/O."""
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.research.p62.comparison_session import capture_session, verify_capture
from src.research.p62.market import Book, Candle, MarketError

BASE = datetime(2040, 1, 1, 0, 10, 7, tzinfo=UTC)
SHA = "2" * 40
D = Decimal


class Feed:
    def __init__(self, folder):
        self.folder = folder
        self.wall = self.elapsed = 0.0
        self.calls = []
        self.fail_candles = False
        self.fail_book = set()
        self.book_count = 0
        self.jump_clock = False
        self.book_fixtures = {}

    def clock(self):
        return BASE + timedelta(seconds=self.wall)

    def steady(self):
        return self.elapsed

    def sleep(self, seconds):
        self.wall += seconds
        self.elapsed += seconds

    def candles(self, symbol):
        assert symbol == "BTCUSDT"
        config = json.loads((self.folder / "config.json").read_text("utf-8"))
        assert config["commit_sha"] == SHA
        self.calls.append(("candles", self.clock()))
        if self.jump_clock:
            self.wall += 5
        if self.fail_candles:
            raise MarketError("market-transport")
        at = self.clock().replace(second=0, microsecond=0)
        return tuple(Candle(symbol, at - timedelta(minutes=i), self.clock(), self.clock(), D(60_000))
                     for i in range(5, -1, -1))

    def top(self, symbol):
        self.book_count += 1
        if self.book_count in self.fail_book:
            raise MarketError("market-transport")
        at = self.clock()
        self.calls.append(("book", at))
        if self.book_count in self.book_fixtures:
            return self.book_fixtures[self.book_count](symbol, at)
        return Book(symbol, at, at, at, D(59_999), D(60_001), D(1), D(1))


class ComparisonCaptureTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.output = Path(root.name) / "one-shot"
        self.feed = Feed(self.output)

    def execute(self, cycles=2, sha=SHA):
        return capture_session(
            self.output, commit_sha=sha, spot=self.feed, cycles=cycles,
            clock=self.feed.clock, sleep=self.feed.sleep, steady_clock=self.feed.steady,
        )

    def test_two_shared_rounds_are_durable_reproducible_and_one_shot(self):
        result = self.execute()
        self.assertEqual(result["stop_reason"], "completed")
        self.assertEqual(result["completed_cycles"], 2)
        self.assertEqual(verify_capture(self.output)["report_sha256"], result["report_sha256"])
        self.assertEqual(len(self.feed.calls), 10)
        first = json.loads((self.output / "frame-01.json").read_text("utf-8"))["frame"]
        second = json.loads((self.output / "frame-02.json").read_text("utf-8"))["frame"]
        at = datetime.fromisoformat(first["at"])
        self.assertEqual(datetime.fromisoformat(second["at"]) - at, timedelta(seconds=65))
        for book in first["execution_books"]:
            self.assertGreaterEqual(datetime.fromisoformat(book["event_at"]), at + timedelta(seconds=2))
            self.assertLessEqual(datetime.fromisoformat(book["available_at"]), at + timedelta(seconds=10))
        self.assertGreater(datetime.fromisoformat(first["mark_book"]["event_at"]), at + timedelta(seconds=10))
        with self.assertRaises(FileExistsError):
            self.execute()
        self.assertEqual(len(self.feed.calls), 10)

    def test_network_failures_remain_visible_as_missing_not_fabricated(self):
        self.feed.fail_candles = True
        self.feed.fail_book = {1, 2, 3, 4, 5, 6}
        result = self.execute(cycles=1)
        diag = result["diagnostics"][0]
        self.assertEqual(diag["feed_reason"], "market-transport")
        self.assertEqual(diag["execution_reads"], ["market-transport"] * 3)
        self.assertEqual(diag["mark_reason"], "market-transport")
        self.assertEqual(diag["mark_reads"], ["market-transport"] * 3)
        report = result["report"]
        self.assertEqual(report["shadow"]["counts"], {"data_quality_excluded": 1})
        self.assertIsNone(report["variants"]["p62-ewma"]["equity"])
        self.assertEqual(report["variants"]["btc-hold-0.001"]["fills"], 0)

    def test_clock_jump_prevents_post_fault_order_or_frame(self):
        self.feed.jump_clock = True
        result = self.execute(cycles=2)
        self.assertEqual(result["stop_reason"], "trial-clock-discrepancy")
        self.assertEqual(result["completed_cycles"], 0)
        self.assertEqual(len(self.feed.calls), 1)

    def test_changed_frame_fails_integrity(self):
        self.execute(cycles=1)
        file = self.output / "frame-01.json"
        content = json.loads(file.read_text("utf-8"))
        content["diagnostics"]["elapsed_ms"] += 1
        file.write_text(json.dumps(content, sort_keys=True, separators=(",", ":")) + "\n", "utf-8")
        with self.assertRaisesRegex(ValueError, "frame integrity"):
            verify_capture(self.output)

    def test_old_capture_schema_must_be_replayed_on_its_original_code(self):
        self.execute(cycles=1)
        config = self.output / "config.json"
        payload = json.loads(config.read_text("utf-8"))
        payload["schema"] = "p62-btc-shared-comparison-v2"
        config.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n", "utf-8")
        with self.assertRaisesRegex(ValueError, "capture config mismatch"):
            verify_capture(self.output)

    def test_prefix_integrity_failure_prevents_another_network_cycle(self):
        def first_fails(*args):
            if len(self.feed.calls) == 5 and not getattr(first_fails, "failed", False):
                first_fails.failed = True
                raise ValueError("injected-prefix-failure")
            return verify_capture(*args)

        name = "src.research.p62.comparison_session.verify_capture"
        with patch(name, side_effect=first_fails):
            result = self.execute()
        self.assertEqual(result["stop_reason"], "comparison-integrity-or-io-failure")
        self.assertEqual(len(self.feed.calls), 5)

    def test_malformed_provider_response_stops_before_quote_collection(self):
        with patch.object(self.feed, "candles", side_effect=MarketError("market-schema")):
            result = self.execute()
        self.assertEqual(result["stop_reason"], "comparison-market-schema")
        self.assertEqual(result["completed_cycles"], 0)
        self.assertEqual(self.feed.book_count, 0)

    def test_mark_retry_admits_fresh_post_window_quote_on_third_read(self):
        def stale(symbol, at):
            return Book(symbol, at - timedelta(seconds=6), at, at,
                        D(59_999), D(60_001), D(1), D(1))

        def prewindow(symbol, at):
            return Book(symbol, at - timedelta(seconds=2), at, at,
                        D(59_999), D(60_001), D(1), D(1))

        self.feed.book_fixtures = {4: stale, 5: prewindow}
        result = self.execute(cycles=1)
        self.assertEqual(result["diagnostics"][0]["mark_reads"], [
            "market-stale-book", "pre-valuation-window-book", "accepted",
        ])
        self.assertEqual(result["report"]["variants"]["btc-hold-0.002"]["valuation_coverage"],
                         {"admitted": 1, "scheduled": 1})

    def test_depth_exhaustion_preserves_common_missing_valuation(self):
        def thin(symbol, at):
            return Book(symbol, at, at, at, D(59_999), D(60_001), D("0.01"), D(1))

        self.feed.book_fixtures = dict.fromkeys((4, 5, 6), thin)
        result = self.execute(cycles=1)
        self.assertEqual(result["diagnostics"][0]["mark_reads"],
                         ["insufficient-common-valuation-depth"] * 3)
        self.assertIsNone(result["report"]["variants"]["cash"]["equity"])
        self.assertEqual(self.feed.book_count, 6)

    def test_mark_arriving_past_local_deadline_is_not_admitted(self):
        def delayed(symbol, _at):
            self.feed.sleep(8)
            at = self.feed.clock()
            return Book(symbol, at, at, at, D(59_999), D(60_001), D(1), D(1))

        self.feed.book_fixtures = {4: delayed}
        result = self.execute(cycles=1)
        self.assertEqual(result["diagnostics"][0]["mark_reads"], ["valuation-window-expired"])
        self.assertEqual(self.feed.book_count, 4)

    def test_mark_clock_adjustment_aborts_without_retaining_invalid_frame(self):
        def clock_step(symbol, _at):
            self.feed.wall += 5
            at = self.feed.clock()
            return Book(symbol, at, at, at, D(59_999), D(60_001), D(1), D(1))

        self.feed.book_fixtures = {4: clock_step}
        result = self.execute(cycles=2)
        self.assertEqual(result["stop_reason"], "trial-clock-discrepancy")
        self.assertEqual(result["completed_cycles"], 0)
        self.assertEqual(self.feed.book_count, 4)
        self.assertEqual(result["incomplete_cycle_mark_reads"], {
            "cycle": 1, "reasons": ["trial-clock-discrepancy"],
        })

    def test_terminal_mark_error_preserves_earlier_rejection_and_stops(self):
        def malformed(_symbol, _at):
            raise MarketError("market-schema")

        self.feed.fail_book = {4}
        self.feed.book_fixtures = {5: malformed}
        result = self.execute(cycles=2)
        self.assertEqual(result["stop_reason"], "comparison-market-schema")
        self.assertEqual(result["completed_cycles"], 0)
        self.assertEqual(result["incomplete_cycle_mark_reads"], {
            "cycle": 1, "reasons": ["market-transport", "comparison-market-schema"],
        })
        self.assertEqual(self.feed.book_count, 5)

    def test_excessive_cycles_or_bad_code_id_do_not_touch_transport(self):
        for cycles, sha in ((13, SHA), (0, SHA), (1, "short")):
            with self.assertRaises(ValueError):
                self.execute(cycles=cycles, sha=sha)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.feed.calls, [])
