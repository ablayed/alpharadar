"""Hand audit and gap / terminal traces for P4b.

The audit recomputes fees, prices, cash changes and holding changes with plain Decimal arithmetic
from the raw archive bars and the fee schedule only. It does not call the simulator's pricing,
fee or ledger code, and requires an EXACT match.
"""
from __future__ import annotations

import csv
import glob
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..history.store import Layout
from ..history.usage import terminal_scenarios
from .config import FEES, Config
from .ledger import Fill, d
from . import stats as ST
from .market import Market
from .sim import SimResult

BPS = Decimal(10_000)


def raw_bar(layout: Layout, symbol: str, slot: int) -> tuple[Decimal, Decimal]:
    """(open, quote_volume) of the bar opening at hour ``slot``, read straight from the archive."""
    root = layout.dataset_dir("candles_1h_v4") / f"symbol={symbol}"
    ms = slot * 3_600_000
    for path in sorted(glob.glob(str(root / "year=*" / "month=*" / "part.parquet"))):
        t = pq.read_table(path, columns=["open_time_utc", "open", "quote_volume"])
        times = t.column("open_time_utc").to_numpy()
        hit = np.nonzero(times == ms)[0]
        if len(hit):
            i = int(hit[0])
            return d(float(t.column("open").to_numpy()[i])), d(float(t.column("quote_volume").to_numpy()[i]))
    raise LookupError(f"{symbol} slot {slot}: bar not found in the archive")


def expected_fee_rate(cfg: Config, fills: list[Fill], this: Fill) -> Decimal:
    sched = FEES[cfg.fee]
    volume = sum((f.qty * f.price for f in fills
                  if f.fill_id < this.fill_id and f.actual_slot >= this.actual_slot - 30 * 24), Decimal(0))
    return sched.rates(volume, cfg.fee_side)


def check_fill(layout: Layout, cfg: Config, fills: list[Fill], f: Fill) -> dict[str, Any]:
    open_, qv = raw_bar(layout, f.symbol, f.actual_slot)
    mult = cfg.deferred_exit_slip_mult if (f.side == "SELL" and "GAP_DEFERRED" in f.notes) else 1
    slip = Decimal(cfg.slippage_bps) * mult / BPS
    price = open_ * (1 + slip) if f.side == "BUY" else open_ * (1 - slip)
    rate = expected_fee_rate(cfg, fills, f)
    gross = f.qty * price
    fee = gross * rate
    cash_change = -(gross + fee) if f.side == "BUY" else gross - fee
    h_change = f.qty if f.side == "BUY" else -f.qty
    cap_ok = gross <= qv * Decimal(cfg.liq_fill_cap)
    rec_cash = f.cash_after - f.cash_before
    rec_h = f.holdings_after - f.holdings_before
    match = (price == f.price and fee == f.fee and cash_change == rec_cash and h_change == rec_h
             and open_ == f.mid_price and cap_ok and f.fee_asset == "USDT")
    return {"fill_id": f.fill_id, "order_id": f.order_id, "symbol": f.symbol, "side": f.side,
            "intended_slot": f.intended_slot, "actual_slot": f.actual_slot, "qty": str(f.qty),
            "raw_open": str(open_), "raw_quote_volume": str(qv), "fee_rate": str(rate),
            "expected_price": str(price), "recorded_price": str(f.price), "expected_fee": str(fee),
            "recorded_fee": str(f.fee), "fee_asset": f.fee_asset,
            "expected_cash_change": str(cash_change), "recorded_cash_change": str(rec_cash),
            "expected_holding_change": str(h_change), "recorded_holding_change": str(rec_h),
            "within_1pct_of_execution_hour_volume": cap_ok, "tag": f.tag, "match": bool(match)}


def segments(fills: list[Fill]) -> list[dict[str, Any]]:
    """Position lifecycles: from holdings 0 -> >0 until they return to 0 (or stay open)."""
    open_: dict[str, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    for f in fills:
        seg = open_.get(f.symbol)
        if seg is None:
            seg = {"symbol": f.symbol, "fills": [], "orders": set()}
            open_[f.symbol] = seg
        seg["fills"].append(f)
        seg["orders"].add(f.order_id)
        if f.holdings_after == 0:
            seg["closed"] = True
            out.append(open_.pop(f.symbol))
    for seg in open_.values():
        seg["closed"] = False
        out.append(seg)
    return out


def hand_audit(layout: Layout, result: SimResult, seed: int) -> dict[str, Any]:
    fills = result.ledger.fills
    cfg = result.config
    rng = np.random.default_rng(seed)
    pick = sorted(int(i) for i in rng.choice(len(fills), size=min(20, len(fills)), replace=False))
    sample = [fills[i] for i in pick]
    closed = [s for s in segments(fills) if s["closed"] and len(s["fills"]) >= 2]
    trade = closed[0] if closed else None
    rows = [{"sample": "RANDOM_20", **check_fill(layout, cfg, fills, f)} for f in sample]
    trade_rows = []
    if trade is not None:
        trade_rows = [{"sample": "FULL_TRADE", **check_fill(layout, cfg, fills, f)} for f in trade["fills"]]
    # plain arithmetic on the whole trade: cash out, cash in, fees
    summary: dict[str, Any] = {}
    if trade is not None:
        buys = [f for f in trade["fills"] if f.side == "BUY"]
        sells = [f for f in trade["fills"] if f.side == "SELL"]
        paid = sum((f.qty * f.price + f.fee for f in buys), Decimal(0))
        got = sum((f.qty * f.price - f.fee for f in sells), Decimal(0))
        cash_move = trade["fills"][-1].cash_after - trade["fills"][0].cash_before
        other = sum(((f.cash_after - f.cash_before) for f in fills
                     if f.fill_id > trade["fills"][0].fill_id and f.fill_id < trade["fills"][-1].fill_id
                     and f not in trade["fills"]), Decimal(0))
        summary = {"symbol": trade["symbol"], "fills": len(trade["fills"]), "cash_paid": str(paid),
                   "cash_received": str(got), "net_pnl": str(got - paid),
                   "qty_bought": str(sum((f.qty for f in buys), Decimal(0))),
                   "qty_sold": str(sum((f.qty for f in sells), Decimal(0))),
                   "ledger_cash_move_over_span_minus_other_fills": str(cash_move - other),
                   "reconciles_exactly": bool(cash_move - other == got - paid)}
    allrows = rows + trade_rows
    ok = all(r["match"] for r in allrows) and (not summary or summary["reconciles_exactly"])
    return {"rows": allrows, "trade_summary": summary, "all_match": bool(ok), "checked": len(allrows),
            "sampled_fill_ids": [fills[i].fill_id for i in pick]}


def write_audit_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with path.open("w", newline="\n", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def gap_terminal_rows(market: Market, label: str, result: SimResult, haircut: float
                      ) -> list[dict[str, Any]]:
    """Every position that went through a gap, a series end or a corporate action."""
    rows: list[dict[str, Any]] = []
    stale_by_symbol: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for day, sym, age in result.stale_marks:
        stale_by_symbol[sym].append((day, age))
    deferrals = [e for e in result.events if e["type"] == "DEFERRED_BY_GAP"]
    corp = [e for e in result.events if e["type"].startswith("CORPORATE_ACTION")]
    last_slot = int(result.days[-1]) * 24
    for seg in segments(result.ledger.fills):
        fills: list[Fill] = seg["fills"]
        sym = seg["symbol"]
        entry = fills[0].actual_slot
        closed = bool(seg["closed"])
        exit_slot = fills[-1].actual_slot if closed else None
        end = exit_slot if exit_slot is not None else last_slot
        missing = market.gap_slots_between(sym, entry, end) if market.has(sym) else 0
        stale = [(dd, a) for dd, a in stale_by_symbol.get(sym, []) if entry // 24 <= dd <= end // 24 + 1]
        defer = [e for e in deferrals if e["order_id"] in seg["orders"] and e["symbol"] == sym]
        ce = [e for e in corp if e.get("symbol") == sym or e.get("old") == sym]
        stranded = (not closed) and sym in result.stranded
        if not (missing > 0 or stale or defer or ce or stranded):
            continue
        cost = sum((f.qty * f.price + f.fee for f in fills if f.side == "BUY"), Decimal(0))
        proceeds = sum((f.qty * f.price - f.fee for f in fills if f.side == "SELL"), Decimal(0))
        held = fills[-1].holdings_after
        if closed:
            pnl = {k: float(proceeds - cost) for k in "abc"}
            status = "CLOSED"
        else:
            a = market.asof(sym, int(result.days[-1]))
            last_price = a[0] if a else 0.0
            if stranded:
                sc = terminal_scenarios(float(held), last_price, haircut)
                vals = {"a": sc["a_last_observed_price"], "b": sc["b_last_price_less_haircut"],
                        "c": sc["c_zero_unresolved_bound"]}
                status = "STRANDED_HOLDING"
            else:  # still trading: marked as-of, no terminal scenario applies
                v = float(held) * last_price
                vals = {"a": v, "b": v, "c": v}
                status = "OPEN_AT_END_ASOF_MARK"
            pnl = {k: float(proceeds) + v - float(cost) for k, v in vals.items()}
        rows.append({
            "policy": label, "symbol": sym, "status": status, "entry_slot": entry,
            "entry_date": ST.to_date(entry // 24).isoformat(),
            "exit_slot": exit_slot if exit_slot is not None else "",
            "exit_date": ST.to_date(exit_slot // 24).isoformat() if exit_slot is not None else "",
            "missing_hour_slots_during_hold": missing,
            "max_stale_age_slots": max((a for _, a in stale), default=0),
            "stale_mark_days": len({dd for dd, _ in stale}),
            "exit_deferred_by_gap": bool(defer),
            "exit_deferral_missing_slots": max((e["missing_slots"] for e in defer), default=0),
            "corporate_action_event": ";".join(sorted({e["type"] for e in ce})),
            "cost_incl_fees": float(cost), "quantity_held_at_end": str(held),
            "outcome_pnl_a_last_price": pnl["a"], "outcome_pnl_b_last_price_less_50pct": pnl["b"],
            "outcome_pnl_c_zero": pnl["c"],
            "asof_marks_first_10": ";".join(f"d{dd}:age{a}" for dd, a in sorted(stale)[:10]),
            "trace_fill_ids": ",".join(str(f.fill_id) for f in fills)})
    return rows


def named_symbol_rows(market: Market, names: dict[str, str], results: dict[str, SimResult],
                      random_runs: dict[str, dict[str, int]]) -> list[dict[str, Any]]:
    """For LUNA (2022-05) and FTT (2022-11): the data around the event and every simulated position
    in them, with whether the hold overlapped a data gap."""
    rows = []
    for sym, event in names.items():
        gaps: list[tuple[int, int, int]] = []
        info = "no bars loaded in the simulation window (not in any eligible set or no data)"
        if market.has(sym):
            hours = market.series[sym].hours
            step = np.diff(hours)
            gaps = [(int(hours[i]) + 1, int(hours[i + 1]) - 1, int(step[i]) - 1)
                    for i in np.nonzero(step > 25)[0]]
            info = (f"bars_in_window={len(hours)}; first={ST.to_date(int(hours[0]) // 24)}; "
                    f"last={ST.to_date(int(hours[-1]) // 24)}; gaps_longer_than_24h=" +
                    "|".join(f"{ST.to_date(a // 24)}..{ST.to_date(b // 24)}({n} slots)" for a, b, n in gaps))
        trades = []
        for label, res in results.items():
            for seg in segments(res.ledger.fills):
                if seg["symbol"] != sym:
                    continue
                e = seg["fills"][0].actual_slot
                x = seg["fills"][-1].actual_slot if seg["closed"] else int(res.days[-1]) * 24
                overlap = any(e <= gb and ga <= x for ga, gb, _ in gaps)
                trades.append(f"{label}: {ST.to_date(e // 24)}->"
                              f"{ST.to_date(x // 24) if seg['closed'] else 'OPEN'} overlaps_gap={overlap}")
        rows.append({"symbol": sym, "event": event, "market_data": info,
                     "primary_policy_positions": " || ".join(trades) or "NONE",
                     "random_runs_holding": ";".join(f"{k}={v.get(sym, 0)}" for k, v in random_runs.items())})
    return rows
