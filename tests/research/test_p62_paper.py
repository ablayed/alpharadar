"""Synthetic-only P6.2 acceptance tests for the paper policy and durable journal."""

import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from src.research.p61.ledger import Balance
from src.research.p62.market import Book, Candle
from src.research.p62.paper import CLIP, EXECUTION, OPENING, PaperAccount

D = Decimal
T = datetime(2041, 1, 1, 0, 10, tzinfo=UTC)


def candles(as_of=T, values=("100", "100", "100", "100"), symbol="BTCUSDT"):
    return tuple(
        Candle(symbol, at, at, at, D(value))
        for i, value in enumerate(values)
        if (at := as_of - timedelta(minutes=len(values) - 1 - i))
    )


def book(at, *, event_at=None, symbol="BTCUSDT", bid="99.99", ask="100", size="0.1"):
    return Book(symbol, event_at or at, at, at, D(bid), D(ask), D(size), D(size))


class PaperTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "paper.sqlite3"

    def test_forecast_drives_buy_then_sell_with_exact_costs(self):
        with PaperAccount(self.path) as p:
            low = p.decide("begin", T, candles())
            self.assertEqual((low.action, low.ewma), ("buy", D(0)))
            self.assertEqual(low.eligible_at, T + EXECUTION.delay)
            execution = p.advance(low.eligible_at, book(low.eligible_at), decision_id="begin")
            self.assertEqual(execution.reason, "filled")
            self.assertEqual(execution.event.fill.price, D("100.05"))
            self.assertEqual(execution.event.fill.fee, D("0.00010005"))
            self.assertEqual(p.status()["balance"], Balance(D("999.89984995"), CLIP))

            t = T + timedelta(minutes=5)
            high = p.decide("risk-off", t, candles(t, ("100", "105", "100", "105")))
            self.assertEqual(high.action, "sell")
            execution = p.advance(
                high.eligible_at, book(high.eligible_at), decision_id="risk-off",
            )
            self.assertEqual(execution.event.fill.price, D("99.940005"))
            self.assertEqual(p.status()["balance"], Balance(D("999.999690014995"), D(0)))
            self.assertEqual(p.status()["journal_rows"], 4)
            digest = p.status()["journal_sha256"]

        with PaperAccount(self.path) as restored:
            self.assertEqual(restored.status()["journal_sha256"], digest)
            self.assertEqual(restored.status()["balance"], Balance(D("999.999690014995"), D(0)))

    def test_abstains_on_missing_bad_stale_and_unsupported_history(self):
        with PaperAccount(self.path) as p:
            empty = p.decide("empty", T, ())
            unsupported = p.decide("eth", T, candles(symbol="ETHUSDT"))
            stale = p.decide("stale", T, candles(T - timedelta(minutes=3)))
            defect = p.decide("source", T, candles(), "http-error")
            self.assertEqual(tuple(v.action for v in (empty, unsupported, stale, defect)),
                             ("abstain",) * 4)
            self.assertEqual(unsupported.reason, "unsupported-execution-symbol")
            self.assertEqual(defect.reason, "http-error")
            self.assertIsNone(p.status()["pending"])
            self.assertEqual(p.status()["balance"], OPENING)

    def test_forgotten_contiguous_candle_forces_abstention(self):
        older = candles(T, ("100", "100", "100", "100", "100"))
        with PaperAccount(self.path) as p:
            result = p.decide("gap", T, older[:2] + older[3:])
            self.assertEqual(result.action, "abstain")
            self.assertIsNone(p.status()["pending"])

    def test_no_early_or_relabelled_fill_and_deadline_is_terminal(self):
        with PaperAccount(self.path) as p:
            d = p.decide("buy", T, candles())
            early = d.eligible_at - timedelta(microseconds=1)
            self.assertIsNone(p.advance(early, book(early), decision_id="buy"))
            self.assertIsNone(p.advance(d.eligible_at, book(d.eligible_at, event_at=early)))
            expired = d.deadline + timedelta(microseconds=1)
            settlement = p.advance(expired, book(expired), decision_id="buy")
            self.assertEqual(settlement.reason, "execution-window-expired")
            self.assertIsNone(settlement.event)
            self.assertEqual(p.status()["balance"], OPENING)

    def test_deadline_exact_quote_can_fill_and_idempotence_survives_restart(self):
        with PaperAccount(self.path) as p:
            d = p.decide("buy", T, candles())
        q = book(d.deadline)
        with PaperAccount(self.path) as p:
            self.assertEqual(p.status()["pending"], d)
            with self.assertRaisesRegex(ValueError, "resolve pending"):
                p.decide("some-other", T, candles())
            self.assertEqual(p.decide("buy", T, candles()), d)
            settled = p.advance(d.deadline, q, decision_id="buy")
            self.assertEqual(settled.reason, "filled")
            before = p.status()
        with PaperAccount(self.path) as p:
            self.assertEqual(p.advance(d.deadline, q, decision_id="buy"), settled)
            self.assertEqual(p.status(), before)
            with self.assertRaisesRegex(ValueError, "settlement ID collision"):
                p.advance(d.deadline, book(d.deadline, ask="100.01"), decision_id="buy")
            with self.assertRaisesRegex(ValueError, "decision ID collision"):
                p.decide("buy", T, candles(values=("100", "100", "100", "101")))

    def test_abstentions_for_spread_liquidity_and_cap(self):
        for i, overrides, expected in (
            (1, {"bid": "90"}, "spread-over-cap"),
            (2, {"size": "0.001"}, "insufficient-top-of-book-liquidity"),
            (3, {"bid": "151000", "ask": "151001"}, "notional-over-cap"),
        ):
            with self.subTest(expected=expected), PaperAccount(self.path) as p:
                t = T + timedelta(minutes=i)
                d = p.decide(f"attempt-{i}", t, candles(t))
                outcome = p.advance(d.deadline, book(d.deadline, **overrides))
                self.assertEqual(outcome.reason, expected)
                self.assertIsNone(outcome.event)
                self.assertEqual(p.status()["balance"], OPENING)

    def test_stale_book_never_fills_at_deadline(self):
        with PaperAccount(self.path) as p:
            d = p.decide("buy", T, candles())
            result = p.advance(d.deadline, book(d.eligible_at))
            self.assertIsNone(result.event)
            self.assertEqual(p.status()["balance"], OPENING)

    def test_injected_failure_after_append_rolls_back_and_can_retry(self):
        with PaperAccount(self.path) as p:
            d = p.decide("buy", T, candles())
            q = book(d.eligible_at)
            original = PaperAccount._append

            def fail_after_write(account, *args, **kwargs):
                original(account, *args, **kwargs)
                raise RuntimeError("synthetic interruption before commit")

            with patch.object(PaperAccount, "_append", fail_after_write):
                with self.assertRaisesRegex(RuntimeError, "before commit"):
                    p.advance(d.eligible_at, q, decision_id="buy")
        with PaperAccount(self.path) as p:
            self.assertEqual(p.status()["pending"], d)
            self.assertEqual(p.status()["balance"], OPENING)
            self.assertEqual(p.status()["journal_rows"], 1)
            self.assertEqual(p.advance(d.eligible_at, q, decision_id="buy").reason, "filled")
            self.assertEqual(p.status()["journal_rows"], 2)

    def test_two_writers_replaying_same_intent_do_not_double_fill(self):
        with PaperAccount(self.path) as p:
            d = p.decide("buy", T, candles())
        q = book(d.eligible_at)

        def resolve():
            with PaperAccount(self.path) as other:
                return other.advance(d.eligible_at, q, decision_id="buy")

        with ThreadPoolExecutor(max_workers=2) as pool:
            fst, snd = pool.submit(resolve), pool.submit(resolve)
            self.assertEqual(fst.result(), snd.result())
        with PaperAccount(self.path) as p:
            self.assertEqual(p.status()["journal_rows"], 2)
            self.assertEqual(p.status()["balance"].units, CLIP)

    def test_rejects_corruption_and_an_unrelated_database(self):
        with closing(sqlite3.connect(self.path)) as con, con:
            con.execute("CREATE TABLE unrelated (a TEXT)")
        with self.assertRaisesRegex(ValueError, "unrelated"):
            PaperAccount(self.path)
        fresh = self.path.with_name("new.sqlite3")
        with PaperAccount(fresh) as p:
            p.decide("buy", T, candles())
        with closing(sqlite3.connect(fresh)) as con, con:
            con.execute("UPDATE paper_journal SET body='{}'")
        with self.assertRaisesRegex(ValueError, "chain mismatch"):
            PaperAccount(fresh)

    def test_future_candle_has_no_effect_on_decision_evidence(self):
        second = self.path.with_name("other.sqlite3")
        future = T + timedelta(minutes=1)
        unstable = Candle("BTCUSDT", future, future, future, D("250"))
        with PaperAccount(self.path) as a, PaperAccount(second) as b:
            self.assertEqual(a.decide("x", T, candles()), b.decide("x", T, candles() + (unstable,)))
            self.assertEqual(a.status()["journal_sha256"], b.status()["journal_sha256"])

    def test_missing_tail_is_detected_on_restart(self):
        with PaperAccount(self.path) as p:
            p.decide("buy", T, candles())
        with closing(sqlite3.connect(self.path)) as con, con:
            con.execute("DELETE FROM paper_journal WHERE seq=1")
        with self.assertRaisesRegex(ValueError, "tail mismatch"):
            PaperAccount(self.path)
