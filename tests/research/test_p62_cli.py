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
                     ["--public-once", "--url", "invalid"], ["--public"],
                     ["--synthetic", "--session-steps", "2"],
                     ["--supervised-btc-comparison"],
                     ["--verify-btc-comparison", "--comparison-commit", "not-supported"],
                     ["--public-session", "--session-steps", "1"],
                     ["--public-session", "--session-steps", "9"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with patch("src.research.p62.__main__.BitgetSpot",
                           side_effect=AssertionError("network")):
                    with self.assertRaises(SystemExit) as exc:
                        main(args)
                    self.assertEqual(exc.exception.code, 2)

    def test_new_public_modes_use_only_scoped_injected_services(self):
        stdout = io.StringIO()
        with (contextlib.redirect_stdout(stdout),
              patch("src.research.p62.__main__.BitgetSpot") as provider,
              patch("src.research.p62.__main__._local_database") as database,
              patch("src.research.p62.trial.paper_process_lock") as lock,
              patch("src.research.p62.operations.supervised_session",
                    return_value={"mode": "paper-only"}) as session,
              patch("src.research.p62.radar.radar_report",
                    return_value={"mode": "descriptive-only"}) as radar):
            self.assertEqual(main(["--descriptive-radar"]), 0)
            database.assert_not_called()
            radar.assert_called_once()
            self.assertIs(radar.call_args.args[0], provider.return_value)
            self.assertEqual(main(["--public-session", "--session-steps", "2"]), 0)
            database.assert_called_once()
            session.assert_called_once()
            self.assertIs(session.call_args.args[0], database.return_value)
            self.assertEqual(session.call_args.kwargs["steps"], 2)
            lock.assert_called_once_with(database.return_value)
        self.assertEqual([json.loads(row)["mode"] for row in stdout.getvalue().splitlines()],
                         ["descriptive-only", "paper-only"])

    def test_one_shot_trial_uses_separate_fixed_paths_and_limits(self):
        mock_result = {"mode": "unattended-paper-only", "health": {"state": "interrupted-cycle"},
                       "stop_reason": "trial-interrupted"}
        with (contextlib.redirect_stdout(io.StringIO()),
              patch("src.research.p62.__main__._local_database", side_effect=lambda name, **_: name),
              patch("src.research.p62.__main__.BitgetSpot") as feed,
              patch("src.research.p62.trial.trial_status", return_value={"state": "absent"}) as status,
              patch("src.research.p62.trial.unattended_trial", return_value=mock_result) as trial):
            self.assertEqual(main(["--trial-status"]), 0)
            feed.assert_not_called()
            status.assert_called_once_with("trial-v1-health.db")
            self.assertEqual(main(["--unattended-trial"]), 0)
            self.assertEqual(trial.call_args.args[:2], ("trial-v1-paper.db", "trial-v1-health.db"))
            self.assertEqual(trial.call_args.kwargs, {
                "steps": 5, "max_seconds": 390, "require_fresh_account": True,
            })
            self.assertIsNone(mock_result["economics"])

    def test_comparison_replay_does_not_construct_public_feed(self):
        with (contextlib.redirect_stdout(io.StringIO()),
              patch("src.research.p62.__main__.BitgetSpot") as provider,
              patch("src.research.p62.comparison_session.verify_capture",
                    return_value={"completed_cycles": 0}) as verify):
            self.assertEqual(main(["--verify-btc-comparison"]), 0)
            provider.assert_not_called()
            self.assertEqual(verify.call_args.args[0].name, "btc-comparison-v2")


if __name__ == "__main__":
    unittest.main()
