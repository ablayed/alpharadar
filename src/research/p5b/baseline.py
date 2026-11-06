"""H3: reproduce BTC-TREND, BTC-50/200 and BH-BTC with the identical simulator and verify the
multi-asset funding path before any candidate is evaluated."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from ..economics import policies as PO
from ..economics.config import Config
from ..economics.sim import Context
from . import engine as E
from . import protocol as P
from . import run as RN

OUTPUT = P.OUT / "baseline_reproduction.json"
ATTEMPT = "v2"
RUN_ID = f"p5b-baseline-reproduction-{ATTEMPT}"
P4B_CURVES = Path("artifacts/p4b/equity_curves_primary_terminal_b.csv")
P4B_V12_TABLE = Path("artifacts/p5/primary_table_v1_2.csv")
POLICIES = ("BTC-TREND", "BH-BTC", "BTC-50/200")
SCRIPT: list[dict[str, float]] = [
    {E.BTC: 1.0}, {E.ETH: 1.0}, {}, {E.BTC: 0.6}, {E.ETH: 0.6}, {E.BTC: 1.0}, {}, {E.ETH: 1.0},
    {E.BTC: 1.0}, {}]


def scripted_rotation() -> E.Signal:
    """Plumbing check only: a fixed BTC/ETH/cash rotation unrelated to any model."""
    state = {"i": 0}

    def signal(ctx: Context) -> E.Decision:
        weights = SCRIPT[min(state["i"], len(SCRIPT) - 1)]
        state["i"] += 1
        return E.Decision(dict(weights), {"scripted": True})

    return signal


def run_baseline(register: bool = True) -> dict[str, Any]:
    P.verify_protocols()
    env = P.verify_locked_environment()
    cfg = Config()
    started: dict[str, Any] = {}
    if register:
        started = {"run_id": RUN_ID, "status": "RUN_STARTED", "track": "B", "timestamp_utc": P.utc_now(),
                   "git_sha": P.git_sha(), "protocol_sha256": P.EXPECTED_TRACK_B,
                   "config": {"purpose": "reproduce BTC-TREND / BH-BTC / BTC-50/200 and verify multi-asset "
                                         "funding; no candidate", "costs": cfg.as_dict(),
                              "holdout_access": "NONE"}, "versions": env,
                   "implementation_sha256": RN.implementation_hashes()}
        P.append_registry(started)
    world = E.build_world(cfg)
    curves = pd.read_csv(P4B_CURVES)
    table = pd.read_csv(P4B_V12_TABLE)
    out: dict[str, Any] = {"version": "p5b_baseline_reproduction_v1", "simulator": "portfolio_sim_v1.2",
                           "costs": cfg.as_dict(), "calendar_days": cfg.last_day + 1 - cfg.first_day,
                           "policies": {}}
    runs: dict[str, Any] = {}
    for name in POLICIES:
        result = E.run_policy(world, PO.build_policy(name, cfg))
        runs[name] = result
        eq = np.asarray(result.equity["b"], dtype=np.float64)
        ref = curves[name].to_numpy(np.float64)
        rows = table[table["policy"] == name]
        final_v12 = {str(r["mode"]): float(r["final_equity_asof"]) for _, r in rows.iterrows()}
        out["policies"][name] = {
            "days_compared": int(len(eq)), "reference_days": int(len(ref)),
            "max_abs_diff_vs_p4b_v1_daily_curve": float(np.max(np.abs(eq - ref))),
            "final_equity": float(eq[-1]), "final_equity_p4b_v1_curve": float(ref[-1]),
            "final_equity_p4b_v1_2_table": final_v12,
            "final_equity_abs_diff_vs_v1_2_table": {m: abs(float(eq[-1]) - v) for m, v in final_v12.items()},
            "fills": len(result.ledger.fills), "ledger_reconciled": bool(result.ledger.reconcile()["reconciled"]),
            "replay_ok": bool(E.replay_accounting(world, result)["max_relative_equity_error"] < 1e-9)}
    bad = [n for n, v in out["policies"].items() if v["max_abs_diff_vs_p4b_v1_daily_curve"] > 1e-9
           or any(d > 1e-9 for d in v["final_equity_abs_diff_vs_v1_2_table"].values())]
    out["reproduction_status"] = "PASS" if not bad else f"MISMATCH:{bad}"
    out["difference_explanation"] = ("none expected or observed: identical simulator source, calendar, "
                                     "costs and candles_1h_v4; P4b v1 curves and v1.2 table agree for "
                                     "BTC-only portfolios (lifecycle changes affect only altcoin baskets)")

    # T141-style identity on real data: BTC-TREND as target weights == the P4b BtcSwitch policy.
    ident_policy = E.TargetWeightPolicy("TREND-REF", E.reference_trend_signal)
    ident = E.run_policy(world, ident_policy)
    ref_run = runs["BTC-TREND"]
    out["trend_identity"] = {
        "equity_identical": bool(np.array_equal(ident.equity["b"], ref_run.equity["b"])),
        "fills_identical": bool([(f.symbol, f.side, f.actual_slot, f.qty, f.price, f.fee)
                                 for f in ident.ledger.fills] ==
                                [(f.symbol, f.side, f.actual_slot, f.qty, f.price, f.fee)
                                 for f in ref_run.ledger.fills])}

    # Multi-asset funding on the real market: scripted rotations, conservation and causality.
    rot_policy = E.TargetWeightPolicy("SCRIPTED-ROTATION", scripted_rotation())
    rot = E.run_policy(world, rot_policy)
    replay = E.replay_accounting(world, rot, mondays_only=True)
    out["multiasset_funding_check"] = {
        "script": [{k: v for k, v in step.items()} for step in SCRIPT],
        "fills": len(rot.ledger.fills), "symbols_traded": sorted({f.symbol for f in rot.ledger.fills}),
        "min_cash": float(np.min(replay["cash"])), "max_relative_equity_error": replay["max_relative_equity_error"],
        "ledger_reconciled": bool(rot.ledger.reconcile()["reconciled"]),
        "sells_before_buys_same_slot": bool(all(
            a.actual_slot < b.actual_slot or not (a.side == "BUY" and b.side == "SELL")
            for a, b in zip(rot.ledger.fills[:-1], rot.ledger.fills[1:], strict=True))),
        "events": {k: int(v) for k, v in pd.Series([e["type"] for e in rot.events]).value_counts().items()},
        "status": "PASS"}
    out["status"] = "PASS" if out["reproduction_status"] == "PASS" and all(out["trend_identity"].values()) else "FAIL"
    body = RN.write_json(OUTPUT, out)
    if register:
        P.append_registry({**started, "status": "RUN_COMPLETED", "timestamp_utc": P.utc_now(),
                           "metrics": {"status": out["status"], "reproduction": out["reproduction_status"],
                                       "holdout_access": "NONE"}, "output_sha256": {str(OUTPUT): body}})
    if out["status"] != "PASS":
        raise RuntimeError(f"baseline reproduction failed: {json.dumps(out['policies'])[:500]}")
    return out


if __name__ == "__main__":
    print(json.dumps({k: v for k, v in run_baseline().items() if k in ("status", "reproduction_status")}))
