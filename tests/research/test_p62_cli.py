"""P6.2 orchestration tests with no public requests."""
import contextlib
import io
import json
import unittest
from datetime import UTC, datetime
from unittest.mock import patch

from src.research.p62.__main__ import WATCHLIST, descriptive_watchlist, fixture_smoke, main


class OrchestrationTests(unittest.TestCase):
    def test_offline_entry_has_restart_parity_and_no_network_client(self):
        with patch("src.research.p62.__main__.BitgetSpot", side_effect=AssertionError("network")):
            a = io.StringIO()
            b = io.StringIO()
            with contextlib.redirect_stdout(a):
                self.assertEqual(main(["--synthetic"]), 0)
            with contextlib.redirect_stdout(b):
                self.assertEqual(main(["--synthetic"]), 0)
        self.assertEqual(a.getvalue(), b.getvalue())
        payload = json.loads(a.getvalue())
        self.assertEqual(payload["mode"], "paper-only")
        self.assertIn("decision", payload)
        self.assertIsNotNone(payload["decision"])
        self.assertEqual(payload["decision"]["action"], "buy")
        self.assertIsNotNone(payload["settlement"])
        self.assertIsNotNone(payload["settlement"]["event"])
        self.assertIsNotNone(payload["settlement"]["event"]["fill"])
        self.assertIsNone(payload["account"]["pending"])

    def test_scripted_fixture_executes_only_as_forecast_decides(self):
        result = fixture_smoke()
        self.assertLess(result["account"]["balance"].cash, 1000)
        self.assertGreater(result["account"]["balance"].units, 0)
        self.assertEqual(result["decision"].decision_id, result["settlement"].decision_id)

    def test_empty_descriptive_markets_fail_independently_without_orderbook(self):
        class Feed:
            def __init__(self):
                self.calls = []

            def candles(self, symbol):
                self.calls.append(symbol)
                return ()

            def top(self, symbol):
                raise AssertionError("watchlist must not access quotes or execution")

        feed = Feed()
        result = descriptive_watchlist(feed, lambda: datetime(2040, 1, 1, tzinfo=UTC))
        self.assertEqual(tuple(feed.calls), WATCHLIST)
        self.assertEqual(list(result), list(WATCHLIST))
        self.assertTrue(all(x["status"] == "unavailable" for x in result.values()))

    def test_cli_rejects_unscoped_or_implicit_inputs(self):
        for args in ([], ["--live"], ["--credentials", "fixture-only"],
                     ["--public-once", "--url", "invalid"], ["--public"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with patch("src.research.p62.__main__.BitgetSpot",
                           side_effect=AssertionError("network")):
                    with self.assertRaises(SystemExit) as exc:
                        main(args)
                    self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
