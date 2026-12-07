"""Bounded supervised paper sessions and explicitly session-scoped marks."""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import timedelta
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from pathlib import Path
from time import monotonic

from ..p61.pit import utc
from .market import MarketError, check_book
from .paper import (
    CLIP, CONFIG_ID, DEPTH_FRACTION, EXECUTION, OPENING, SLIPPAGE, SYMBOL, TICK,
    PaperAccount, _chain, _digest,
)

D = Decimal
SCENARIOS = (
    ("zero-modeled-fee-and-slippage", D(0), D(0)),
    ("configured", EXECUTION.fee_rate, SLIPPAGE),
    ("double-modeled-fee-and-slippage", 2 * EXECUTION.fee_rate, 2 * SLIPPAGE),
)


def _journal_fills(path, state):
    # Snapshot is read-only. Verify every row and the tail against the independently
    # reopened PaperAccount so metrics cannot silently use a different ledger version.
    with localcontext(Context(prec=64)):
        digest = _digest(CONFIG_ID)
        fills = []
        db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
        try:
            db.execute("BEGIN")
            rows = 0
            for seq, kind, key, body, chain in db.execute(
                "SELECT seq,kind,key,body,digest FROM paper_journal ORDER BY seq"
            ):
                rows += 1
                digest = _chain(digest, kind, key, body)
                if seq != rows or chain != digest:
                    raise ValueError("paper metrics journal chain mismatch")
                if kind != "settlement":
                    continue
                payload = json.loads(body)
                result = payload["event"]
                if result is None or result["fill"] is None:
                    continue
                order = result["order"]
                fill = result["fill"]
                book = payload["book"]
                fills.append((
                    order["side"], D(order["quantity"]), D(fill["price"]), D(fill["fee"]),
                    D(book["bid"]), D(book["ask"]),
                ))
            if rows != state["journal_rows"] or digest != state["journal_sha256"]:
                raise ValueError("paper metrics journal changed during observation")
        finally:
            db.close()
        return fills


def _adverse(quoted, side, slippage):
    buying = side == "buy"
    return (quoted * (1 + slippage if buying else 1 - slippage)).quantize(
        TICK, rounding=ROUND_CEILING if buying else ROUND_FLOOR,
    )


def _liquidate(cash, units, bid):
    return cash + units * _adverse(bid, "sell", SLIPPAGE) * (1 - EXECUTION.fee_rate)


def _costs(fills):
    """Reprice the same fills only; spread is kept even in the zero scenario."""
    with localcontext(Context(prec=64)):
        actual_fees = sum((fee for _, _, _, fee, _, _ in fills), D(0))
        turnover = sum((q * price for _, q, price, _, _, _ in fills), D(0))
        friction = {}
        for name, fee_rate, slip_rate in SCENARIOS:
            total = D(0)
            for side, q, recorded, fee, bid, ask in fills:
                midpoint = (bid + ask) / 2
                price = _adverse(ask if side == "buy" else bid, side, slip_rate)
                fees = q * price * fee_rate
                if name == "configured" and (price != recorded or fees != fee):
                    raise ValueError("paper metrics did not reconcile configured costs")
                deviation = price - midpoint if side == "buy" else midpoint - price
                total += q * deviation + fees
            friction[name] = total
        return {
            "fills": len(fills), "fees": actual_fees, "turnover_notional": turnover,
            "fixed_fill_friction_vs_mid": friction,
        }


def _mark(spot, clock, account, previous_book=None):
    try:
        book = spot.top(SYMBOL)
    except MarketError as exc:
        return None, exc.reason
    now = clock()
    utc(now)
    issue = check_book(book, now)
    if issue is not None:
        return None, issue
    if book.symbol != SYMBOL:
        return None, "wrong-symbol-book"
    last = account["last_event"]
    # A later availability stamp cannot make a quote a post-settlement mark.
    # Use the persisted settlement clock even after an intent expires unfilled.
    if last is not None and book.event_at < last.at:
        return None, "mark-predates-last-settlement"
    if previous_book is not None and (
        book.event_at < previous_book.event_at or book.available_at < previous_book.available_at
    ):
        return None, "mark-clock-regression"
    with localcontext(Context(prec=64)):
        if book.bid_size * DEPTH_FRACTION < account["balance"].units:
            return None, "mark-insufficient-bid-depth"
    return book, None


def _performance(marks, opening_equity, has_opening_mark, has_terminal_mark):
    with localcontext(Context(prec=64)):
        if not marks:
            return {"valid_marks": 0, "terminal_mark_available": False,
                    "strategy_marked_equity": None}
        initial, latest = marks[0], marks[-1]
        first_equity = initial["liquidation_equity"]
        last_equity = latest["liquidation_equity"]
        peak = first_equity
        max_dd = D(0)
        for row in marks:
            equity = row["liquidation_equity"]
            peak = max(peak, equity)
            max_dd = max(max_dd, 1 - equity / peak)
        # Equal starting equity, fixed strategy-sized clip, remaining capital in cash.
        # Only compute when displayed top-level participation supports the reference.
        anchor, terminal = initial["book"], latest["book"]
        entry = CLIP * _adverse(anchor.ask, "buy", SLIPPAGE) * (1 + EXECUTION.fee_rate)
        benchmark = None
        if (
            has_opening_mark and has_terminal_mark and anchor.ask_size * DEPTH_FRACTION >= CLIP
            and terminal.bid_size * DEPTH_FRACTION >= CLIP and entry <= first_equity
        ):
            benchmark = _liquidate(first_equity - entry, CLIP, terminal.bid)
        return {
            "valid_marks": len(marks),
            "first_mark_at": anchor.available_at,
            "last_mark_at": terminal.available_at,
            "terminal_mark_available": has_terminal_mark,
            "last_valid_marked_equity": last_equity,
            "strategy_marked_equity": last_equity if has_terminal_mark else None,
            "net_marked_pnl_since_account_open": (
                last_equity - opening_equity if has_terminal_mark else None
            ),
            "strategy_marked_change": (
                last_equity - first_equity if has_opening_mark and has_terminal_mark else None
            ),
            "max_drawdown_on_observed_marks": max_dd,
            "passive_cash_terminal_equity": (
                first_equity if has_opening_mark and has_terminal_mark else None
            ),
            "costed_one_clip_buy_hold_terminal_equity": benchmark,
            "strategy_less_costed_one_clip_buy_hold": (
                None if benchmark is None else last_equity - benchmark
            ),
        }


def supervised_session(
    path, spot, run_once, clock, sleep, *, steps=4, interval_seconds=65,
    max_seconds=300, steady_clock=monotonic,
):
    """Run bounded steps on an existing local ledger, then stop. No scheduler.

    Marks and counters are session-only; decisions and fills are restart-durable.
    Time cap starts no new step after deadline; an in-flight step can finish.
    """
    if any(type(x) is not int for x in (steps, interval_seconds, max_seconds)):
        raise ValueError("session limits must be integers")
    if not 1 <= steps <= 8 or not 0 <= interval_seconds <= 120 or not 1 <= max_seconds <= 600:
        raise ValueError("paper session limits out of bounds")
    started = clock()
    utc(started)
    deadline = steady_clock() + max_seconds
    wall_deadline = started + timedelta(seconds=max_seconds)
    counts = Counter()
    marks = []
    reports = []
    with PaperAccount(path) as account:
        state = account.status()
    opening_book, opening_issue = _mark(spot, clock, state)
    if opening_issue is None:
        with localcontext(Context(prec=64)):
            opening_mark = {
                "book": opening_book,
                "liquidation_equity": _liquidate(
                    state["balance"].cash, state["balance"].units, opening_book.bid,
                ),
            }
        marks.append(opening_mark)
        counts["valid_opening_mark"] += 1
    else:
        opening_mark = None
        counts["opening_mark_unavailable:" + opening_issue] += 1
    for index in range(steps):
        if steady_clock() >= deadline or clock() >= wall_deadline:
            break
        previous = state
        with PaperAccount(path) as account:
            if account.status() != previous:
                raise ValueError("paper journal changed since independent reconciliation")
            result = run_once(account, spot, clock, sleep)
        with PaperAccount(path) as independent:
            state = independent.status()
        if state != result["account"]:
            raise ValueError("paper state failed restart reconciliation")
        decision = state["last_decision"] if state["last_decision"] != previous["last_decision"] else None
        settlement = state["last_event"] if state["last_event"] != previous["last_event"] else None
        added = int(decision is not None) + int(settlement is not None)
        if state["journal_rows"] - previous["journal_rows"] != added:
            raise ValueError("unexpected paper journal growth")
        counts["reconciled_steps"] += 1
        if decision is not None:
            counts["new_decisions"] += 1
            if decision.action == "abstain":
                counts["abstain:" + decision.reason] += 1
            if decision.reason.startswith("market-"):
                counts["decision_feed_unavailable"] += 1
            else:
                counts["decision_feed_usable"] += 1
        elif settlement is None and previous["pending"] is None and previous["last_decision"] is not None:
            counts["no_duplicate_journal_write"] += 1
            if state["journal_sha256"] != previous["journal_sha256"]:
                raise ValueError("duplicate paper step changed the journal digest")
        if settlement is not None:
            counts["settlement:" + settlement.reason] += 1
        book, issue = _mark(spot, clock, state, marks[-1]["book"] if marks else None)
        if issue is not None:
            counts["mark_unavailable:" + issue] += 1
        else:
            balance = state["balance"]
            with localcontext(Context(prec=64)):
                marks.append({
                    "book": book, "liquidation_equity": _liquidate(balance.cash, balance.units, book.bid),
                })
            counts["valid_mark"] += 1
        reports.append({
            "step": index + 1, "decision": decision, "settlement": settlement,
            "mark": marks[-1] if issue is None else None, "mark_issue": issue,
            "journal_rows": state["journal_rows"], "journal_sha256": state["journal_sha256"],
        })
        if index + 1 < steps:
            now = clock()
            remaining = min(deadline - steady_clock(), (wall_deadline - now).total_seconds())
            if remaining <= interval_seconds:
                break
            sleep(interval_seconds)
    return {
        "mode": "supervised-paper-only", "requested_steps": steps, "completed_steps": len(reports),
        "account": state, "counts": dict(sorted(counts.items())), "steps": reports,
        "opening_mark": opening_mark, "opening_mark_issue": opening_issue,
        "performance": _performance(
            marks, OPENING.cash, opening_mark is not None,
            bool(reports and reports[-1]["mark"] is not None),
        ),
        "lifetime_costs": _costs(_journal_fills(path, state)),
    }
