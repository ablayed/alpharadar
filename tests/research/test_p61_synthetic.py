"""Stdlib tests using only deterministic, in-memory synthetic fixtures."""
import ast
import hashlib
import json
import os
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from decimal import localcontext
from pathlib import Path
from subprocess import run
from sys import executable
from unittest import TestCase

from src.research.p61.__main__ import canonical, fixture, minute, synthetic_payload, trace
from src.research.p61.ledger import Balance, Order, Policy, Quote, Simulator, replay
from src.research.p61.pit import Baselines, Observation, snapshot


class PointInTimeTests(TestCase):
    def test_exact_close_and_availability_are_inclusive(self):
        delayed = Observation(minute(3), minute(4), 1, D("0.1"))
        self.assertEqual(snapshot([delayed], minute(3)), ())
        self.assertEqual(snapshot([delayed], minute(4)), (delayed,))
        immediate = Observation(minute(4), minute(4), 1, D("0.2"))
        self.assertEqual(snapshot([immediate], minute(4)), (immediate,))

    def test_invalid_time_and_decimal_rejected(self):
        values = [
            (datetime(2040, 1, 1), minute(1), 1, D("1")),
            (minute(1), minute(2).astimezone(timezone(timedelta(hours=1))), 1, D("1")),
            (minute(2), minute(1), 1, D("1")),
            (minute(1), minute(1), True, D("1")),
            (minute(1), minute(1), 1, D("NaN")),
            (minute(1), minute(1), 1, 1.0),
        ]
        for fields in values:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                Observation(*fields)

    def test_invisible_conflict_cannot_change_past(self):
        rows = fixture()
        late = replace(rows[4], value=D("-7"))
        self.assertEqual(snapshot((*rows, late), minute(5)), snapshot(rows, minute(5)))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            snapshot((*rows, late), minute(6))

    def test_out_of_order_and_revision(self):
        rows = fixture()
        self.assertEqual(snapshot(rows, minute(5)), snapshot(reversed(rows), minute(5)))
        self.assertEqual([r.version for r in snapshot(rows, minute(5))], [1, 1, 1, 1])
        self.assertEqual([r.version for r in snapshot(rows, minute(6))], [1, 1, 2, 1, 1])
        self.assertEqual(snapshot((*rows, rows[0]), minute(6)), snapshot(rows, minute(6)))

    def test_warmup_and_analytic_forecasts(self):
        model = Baselines(minute(2), 2, D("0.94"))
        rows = fixture()
        self.assertIsNone(model.forecast(rows, minute(1)))
        self.assertIsNone(model.forecast(rows[1:], minute(8)))
        seeded = model.forecast(rows, minute(2))
        self.assertEqual((seeded.constant, seeded.persistence, seeded.ewma),
                         (D("0.00025"), D("0.0001"), D("0.00025")))
        self.assertEqual(model.forecast(rows, minute(4)).ewma, D("0.00029566"))
        self.assertEqual(model.forecast(rows, minute(6)).ewma, D("0.000368746"))

    def test_future_and_late_revision_metamorphism(self):
        original = fixture()
        expected = trace(original)
        self.assertEqual(trace(tuple(reversed(original))), expected)
        for i in range(1, 7):
            cutoff = minute(i)
            # Includes late revisions of past closes, not just future close timestamps.
            altered = tuple(replace(r, value=-r.value + D("10"))
                            if r.available_at > cutoff else r for r in original)
            extra = Observation(cutoff, minute(i + 1), 99, D("7"))
            changed = trace(tuple(reversed((*altered, extra))))
            self.assertEqual(changed[:i], expected[:i])
            self.assertNotEqual(changed[i:], expected[i:])

    def test_calibration_revisions_after_cutoff_do_not_reseed(self):
        model = Baselines(minute(2), 2, D("0.94"))
        rows = fixture()
        correction = Observation(minute(1), minute(5), 2, D("2"))
        self.assertEqual(
            model.forecast(rows, minute(7)),
            model.forecast((*rows, correction), minute(7)),
        )


def quote(at, *, volume="2", bid="9", ask="10"):
    return Quote(minute(at), D(bid), D(ask), D(volume), D(volume))


def order(name, at, *, size="1", side="buy"):
    return Order(name, minute(at), side, D(size))


class LedgerTests(TestCase):
    def setUp(self):
        self.policy = Policy(timedelta(minutes=1), timedelta(minutes=1), D("0.01"))
        self.opening = Balance(D("100"))

    def test_delay_spread_and_cost_with_independent_replay(self):
        tape = [quote(1), quote(2), quote(3, bid="11", ask="12")]
        sim = Simulator(self.opening, self.policy, reversed(tape))
        a = sim.submit(order("a", 1))
        b = sim.submit(order("b", 2, side="sell"))
        self.assertEqual((a.fill.at, a.fill.price, a.fill.fee), (minute(2), D("10"), D(".10")))
        self.assertEqual((b.fill.at, b.fill.price, b.fill.fee), (minute(3), D("11"), D(".11")))
        self.assertEqual(sim.balance, Balance(D("100.79")))
        self.assertEqual(replay(self.opening, sim.events, self.policy), sim.balance)
        repeated = (a, a, b, b)
        self.assertEqual(replay(self.opening, repeated, self.policy), sim.balance)

    def test_excludes_early_and_out_of_window_quotes(self):
        sim = Simulator(self.opening, self.policy, [quote(1), quote(4)])
        event = sim.submit(order("a", 1))
        self.assertIsNone(event.fill)
        self.assertEqual(event.reason, "no-admissible-quote")
        self.assertEqual(sim.balance, self.opening)

    def test_skips_shallow_quote_and_reduces_available_size(self):
        policy = Policy(timedelta(0), timedelta(minutes=1), D("0.01"))
        sim = Simulator(self.opening, policy, [quote(1, volume="0.5"), quote(2, volume="1")])
        self.assertEqual(sim.submit(order("a", 1)).fill.at, minute(2))
        self.assertIsNone(sim.submit(order("b", 2)).fill)

    def test_exact_window_endpoint(self):
        sim = Simulator(self.opening, self.policy, [quote(3)])
        self.assertEqual(sim.submit(order("a", 1)).fill.at, minute(3))

    def test_refuses_unfunded_buy_and_short(self):
        sim = Simulator(Balance(D("10")), self.policy, [quote(2), quote(3)])
        for item in (order("a", 1), order("b", 2, side="sell")):
            outcome = sim.submit(item)
            self.assertEqual(outcome.reason, "insufficient-funds")
            self.assertIsNone(outcome.fill)
        self.assertEqual(sim.balance, Balance(D("10")))

    def test_replayed_event_does_not_mutate_and_collision_rejected(self):
        sim = Simulator(self.opening, self.policy, [quote(2)])
        request = order("a", 1)
        one = sim.submit(request)
        before = sim.balance
        self.assertIs(sim.submit(request), one)
        self.assertEqual(sim.balance, before)
        self.assertEqual(len(sim.events), 1)
        with self.assertRaisesRegex(ValueError, "divergent"):
            sim.submit(replace(request, quantity=D("2")))
        divergent = replace(one, reason="no-admissible-quote")
        with self.assertRaisesRegex(ValueError, "divergent"):
            replay(self.opening, (one, divergent), self.policy)

    def test_quote_collision_non_finite_negative_and_crossed(self):
        with self.assertRaisesRegex(ValueError, "conflicting"):
            Simulator(self.opening, self.policy, [quote(1), quote(1, bid="8")])
        for q in ({"bid": "9", "ask": "8"}, {"volume": "-1"}, {"ask": "Infinity"}):
            with self.subTest(q=q), self.assertRaises(ValueError):
                quote(1, **q)

    def test_replay_rejects_tampered_fee_and_premature_fill(self):
        sim = Simulator(self.opening, self.policy, [quote(2)])
        event = sim.submit(order("a", 1))
        for altered in (replace(event.fill, fee=D("0")), replace(event.fill, at=minute(1))):
            with self.assertRaises(ValueError):
                replay(self.opening, (replace(event, fill=altered),), self.policy)

    def test_rejects_out_of_bounds_precision_magnitude_and_underflow(self):
        cases = ("0.123456789012345678901234567890123456", "1e-1000000", "1e1000000")
        for value in cases:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "bounds"):
                quote(1, ask=value)
        with self.assertRaisesRegex(ValueError, "bounds"):
            Balance(D("1e30"))

    def test_tiny_exact_fee_cannot_disappear_under_ambient_precision(self):
        policy = Policy(timedelta(0), timedelta(minutes=1), D("0.00000001"))
        opening = Balance(D("99999999999999999999999999999"))
        tape = [quote(1, bid="0.00000001", ask="0.00000002")]
        with localcontext() as context:
            context.prec = 6
            sim = Simulator(opening, policy, tape)
            event = sim.submit(order("tiny", 1, size="0.00000001"))
            self.assertEqual(event.fill.fee, D("0.000000000000000000000002"))
            self.assertEqual(sim.balance.cash,
                             D("99999999999999999999999999998.999999999999999799999998"))
            self.assertEqual(replay(opening, sim.events, policy), sim.balance)

    def test_replay_rejects_late_fill_and_overlapping_unfilled_event(self):
        sim = Simulator(self.opening, self.policy, [quote(2)])
        filled = sim.submit(order("fill", 1))
        late = replace(filled, fill=replace(filled.fill, at=minute(4)), resolved_at=minute(4))
        with self.assertRaisesRegex(ValueError, "outside execution window"):
            replay(self.opening, (late,), self.policy)
        gap_sim = Simulator(self.opening, self.policy, [])
        gap = gap_sim.submit(order("gap", 0))
        self.assertEqual(gap.resolved_at, minute(2))
        with self.assertRaisesRegex(ValueError, "predates"):
            gap_sim.submit(order("early", 1))
        with self.assertRaisesRegex(ValueError, "predates"):
            replay(self.opening, (gap, filled), self.policy)
        with self.assertRaisesRegex(ValueError, "gap resolved before deadline"):
            replay(self.opening, (replace(gap, resolved_at=minute(1)),), self.policy)

    def test_new_decisions_cannot_run_backwards(self):
        sim = Simulator(self.opening, self.policy, [quote(2)])
        sim.submit(order("a", 1))
        with self.assertRaisesRegex(ValueError, "predates"):
            sim.submit(order("b", 1))

    def test_prefix_of_ledger_invariant_to_quotes_after_completed_window(self):
        short = [quote(2), quote(3, ask="11")]
        prefix = (order("a", 1), order("b", 2, side="sell"))
        traces = []
        for tape in (short, [*short, quote(4, ask="199"), quote(5, bid="1")]):
            sim = Simulator(self.opening, self.policy, tape)
            traces.append((tuple(sim.submit(o) for o in prefix), sim.balance))
        self.assertEqual(*traces)


class SyntheticCliTests(TestCase):
    def invoke(self, *flags):
        env = {key: os.environ[key] for key in ("SystemRoot", "PATH") if key in os.environ}
        return run([executable, "-B", "-m", "src.research.p61", *flags], text=False,
                   capture_output=True, env=env, timeout=10, check=False)

    def test_cli_requires_explicit_synthetic_and_rejects_inputs(self):
        for flags in ((), ("--synt",), ("--live",), ("--synthetic", "--url", "unused"),
                      ("--synthetic", "input.csv"), ("--synthetic", "--provider", "unused")):
            with self.subTest(flags=flags):
                result = self.invoke(*flags)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, b"")

    def test_cross_process_determinism_and_witness(self):
        first = self.invoke("--synthetic")
        second = self.invoke("--synthetic")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(first.stdout, second.stdout)
        parsed = json.loads(first.stdout)
        encoded = canonical(parsed["report"]).encode("utf-8")
        self.assertEqual(parsed["sha256"], hashlib.sha256(encoded).hexdigest())
        self.assertEqual(parsed["report"]["balance"], {"cash": "100.79", "units": "0"})
        self.assertEqual(parsed["report"]["mode"], "synthetic-paper-only")
        self.assertEqual(parsed["sha256"], synthetic_payload()["sha256"])

    def test_package_imports_remain_on_explicit_offline_allowlist(self):
        allowed = {"argparse", "hashlib", "json", "dataclasses", "datetime", "decimal", "typing"}
        directory = Path(__file__).resolve().parents[2] / "src" / "research" / "p61"
        for filename in directory.glob("*.py"):
            nodes = ast.walk(ast.parse(filename.read_text(encoding="utf-8")))
            for node in nodes:
                if isinstance(node, ast.Import):
                    self.assertTrue(all(name.name in allowed for name in node.names))
                if isinstance(node, ast.ImportFrom):
                    if node.level:
                        self.assertIn(node.module, {"pit", "ledger"})
                    else:
                        self.assertIn(node.module, allowed)
