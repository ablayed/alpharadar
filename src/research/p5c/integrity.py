"""Post-claim gates, in this order: identity -> coverage -> G1 ``value_gate`` -> H_B ``tail_gate``.

Identity gates (amendment, P5C-1c) are integrity-only reads: they reproduce registered digests and
return hashes/booleans only. No row, value or out-of-window statistic is passed to the evaluator.
  * locked labels: P4a's original ``table_hash`` over the whole locked file == the frozen identity record;
  * bar content: per-symbol ``content_hash`` of every symbol the evaluation consumes (all symbols of the
    authorised h14 label rows plus BTCUSDT/ETHUSDT) == the registered ``dataset_candles_1h_v4`` hashes.
The coverage gate is the approved minimal rule built from frozen primitives; legitimate gaps, STALE marks
and short lookback (full-window-only moving averages) are reported, never fatal.
A failed gate raises ``GateFailure`` (a post-claim DEFICIENCY); nothing is shortened or retried.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from ..economics import market as MK
from ..p5b import engine as E
from . import constants as K
from . import ha as HA
from . import hb as HB
from .access import DataAccess, Mode
from .context import Context

LOOKBACK_DAYS = {E.BTC: 260, E.ETH: 10}          # registered engine preloads (HB.load_world)
GATE_ORDER = ["locked_label_identity", "bar_identity", "bar_coverage", "value_gate", "tail_gate"]


class GateFailure(RuntimeError):
    def __init__(self, stage: str, report: dict[str, Any], completed: dict[str, Any]) -> None:
        super().__init__(f"{stage}: {json.dumps(report, sort_keys=True, default=str)[:1500]}")
        self.stage, self.report, self.completed = stage, report, completed


def dataset_digest(symbol_hashes: dict[str, str]) -> str:
    """Same formula as the dataset-level hash recorded by the P3b builds."""
    return hashlib.sha256("\n".join(f"{s}:{h}" for s, h in sorted(symbol_hashes.items())).encode()).hexdigest()


def locked_label_identity(access: DataAccess, ctx: Context) -> dict[str, Any]:
    expected = str(json.loads((ctx.root / ctx.identity_record).read_text("utf-8"))["locked_file_content_sha256"])
    computed = access.integrity_labels_hash()
    return {"gate": "locked_label_identity", "ok": computed == expected, "function": "targets.labels.table_hash",
            "expected_table_hash": expected, "computed_table_hash": computed}


def bar_identity(access: DataAccess, ctx: Context, symbols: set[str]) -> dict[str, Any]:
    manifest = json.loads((ctx.root / ctx.hourly_manifest).read_text("utf-8"))
    registered: dict[str, str] = manifest["symbol_hashes"]
    consistent = dataset_digest(registered) == manifest["dataset_hash"]
    mismatched: list[str] = []
    unregistered: list[str] = []
    no_partitions: list[str] = []
    absent: list[str] = []
    verified = 0
    for sym in sorted(symbols | {E.BTC, E.ETH}):
        got = access.integrity_symbol_hash(sym)
        reg = registered.get(sym)
        if reg is None:
            (absent if got is None else unregistered).append(sym)     # absent: nothing was consumed
        elif got is None:
            no_partitions.append(sym)
        elif got != reg:
            mismatched.append(sym)
        else:
            verified += 1
    ok = consistent and not (mismatched or unregistered or no_partitions)
    return {"gate": "bar_identity", "ok": ok, "function": "history.store.content_hash(candles_1h_v4 columns)",
            "registered_dataset_digest_consistent": consistent, "symbols_verified": verified,
            "mismatched": mismatched, "unregistered_with_partitions": unregistered,
            "registered_without_partitions": no_partitions, "not_in_dataset_not_consumed": absent,
            "not_verified": "symbols outside the consumed set (their registered hashes are not recomputed)"}


def bar_coverage(access: DataAccess, first_day: int, last_day: int) -> dict[str, Any]:
    """Fatal: series cannot be loaded; a bar beyond the cap; no as-of mark on the first decision day.
    Reported only: bar count, missing hour slots, STALE-mark days, first-bar offset, MA200 availability."""
    last_slot = (last_day + 1) * 24 - 1
    deficiencies: list[str] = []
    symbols: dict[str, Any] = {}
    for sym, pre in LOOKBACK_DAYS.items():
        first_slot = (first_day - pre) * 24
        loaded = access.load_market_series(sym, "HB_MARKET", first_slot, last_slot)
        if loaded is None:
            deficiencies.append(f"{sym}: hourly series cannot be loaded")
            continue
        if len(loaded.hours) and int(loaded.hours.max()) > last_slot:
            deficiencies.append(f"{sym}: a bar beyond the 2026-10-01 cap was loaded")
        market = MK.Market({sym: loaded}, first_day, last_day + 1)
        if market.asof(sym, first_day) is None:
            deficiencies.append(f"{sym}: no as-of mark on the first decision day")
        stale_days = sum(1 for d in range(first_day, last_day + 2)
                         if (m := market.asof(sym, d)) is not None and m[1] > 0)
        info: dict[str, Any] = {
            "lookback_days": pre, "bars": int(len(loaded.hours)),
            "missing_hour_slots_informational": market.gap_slots_between(sym, first_slot, last_slot),
            "stale_mark_days_informational": stale_days,
            "first_bar_offset_hours_informational": int(loaded.hours.min()) - first_slot if len(loaded.hours) else None}
        if sym == E.BTC:
            ma = MK.btc_moving_averages(market, first_day, last_day + 1)
            info["ma200_available_on_first_day_informational"] = bool(np.isfinite(ma["ma200"][first_day - ma["d0"]]))
        symbols[sym] = info
    return {"gate": "bar_coverage", "ok": not deficiencies, "deficiencies": deficiencies, "symbols": symbols,
            "last_permitted_bar_open_slot": last_slot}


def run_gates(access: DataAccess, claim: Any, ctx: Context, win: dict[str, Any]) -> dict[str, Any]:
    first_day, last_day = int(win["first_day"]), int(win["last_day"])
    done: dict[str, Any] = {}

    def need(stage: str, report: dict[str, Any]) -> None:
        if not report.get("ok", False):
            raise GateFailure(stage, report, done)
        done[stage] = report

    need("locked_label_identity", locked_label_identity(access, ctx))
    labels = access.read_labels(list(HA.LABEL_COLUMNS) + ["end_hour"], K.HA["horizon"], first_day, last_day)
    need("bar_identity", bar_identity(access, ctx, {str(s) for s in labels["symbol"]}))
    need("bar_coverage", bar_coverage(access, first_day, last_day))
    need("value_gate", HA.value_gate(labels, first_day, last_day))
    cfg = HB.make_config(Mode.HOLDOUT, first_day, last_day, claim)
    need("tail_gate", HB.tail_gate(HB.load_world(access, cfg)))
    return {"order": GATE_ORDER, **done}
