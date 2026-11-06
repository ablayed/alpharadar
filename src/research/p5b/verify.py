"""V2-V5: independent post-run verification computed from the saved artifacts only.

Fills, equity and decisions are re-read from ``fills.parquet``, ``daily_equity.parquet`` and
``weekly_decisions.parquet``; B13 is recomputed without ``stats.paired_b13``; the frozen-file hashes
are compared with the pre-run snapshot; and the whole evaluation is repeated into a scratch folder to
prove byte-identical outputs.
"""
from __future__ import annotations

import json
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from scipy.stats import norm  # type: ignore[import-untyped]

from ..economics.config import Config
from ..evaluation import metrics as M
from . import integrity as IT
from . import protocol as P
from . import run as RN
from . import stats as S

OUTPUT = P.OUT / "verification_checks.json"
SLIP = Decimal("0.0015")
FEE = Decimal("0.0080")
MONDAY_ONLY_PREFIXES = ("TB",)


def check_fills(out_dir: Path) -> dict[str, Any]:
    """V3 from the saved fills: cash and holdings never negative, fees and slippage exactly once,
    causal fill slots, Monday-only orders, cash recomputed with exact Decimal arithmetic."""
    fills = pd.read_parquet(out_dir / "fills.parquet")
    initial = Decimal(Config().capital)
    report: dict[str, Any] = {}
    for run, frame in fills.groupby("run", sort=True):
        frame = frame.sort_values("fill_id")
        cash = initial
        worst = Decimal(0)
        fee_total = Decimal(0)
        problems: list[str] = []
        with localcontext() as ctx:
            ctx.prec = 60
            for row in frame.itertuples():
                qty, price, mid, fee = (Decimal(row.qty), Decimal(row.price), Decimal(row.mid_price),
                                        Decimal(row.fee))
                gross = qty * price
                cash = cash - (gross + fee) if row.side == "BUY" else cash + (gross - fee)
                worst = max(worst, abs(cash - Decimal(row.cash_after)))
                mult = 2 if (row.side == "SELL" and "GAP_DEFERRED" in row.notes) else 1
                expected = mid * (1 + SLIP) if row.side == "BUY" else mid * (1 - SLIP * mult)
                if abs(price - expected) > Decimal("1e-12") * expected:
                    problems.append(f"slippage fill {row.fill_id}")
                if abs(fee - gross * FEE) > Decimal("1e-12") * max(Decimal(1), gross):
                    problems.append(f"fee fill {row.fill_id}")
                if Decimal(row.cash_after) < 0 or Decimal(row.holdings_after) < 0:
                    problems.append(f"negative balance fill {row.fill_id}")
                if row.actual_slot < row.intended_slot or (row.intended_slot - 1) % 24 != 0:
                    problems.append(f"non-causal fill {row.fill_id}")
                decision_day = (row.intended_slot - 1) // 24
                if str(run).startswith(MONDAY_ONLY_PREFIXES) and (decision_day + 3) % 7 != 0:
                    problems.append(f"non-Monday order fill {row.fill_id}")
                fee_total += fee
        report[str(run)] = {"fills": int(len(frame)), "max_cash_abs_error": float(worst),
                            "fee_total": float(fee_total), "problems": problems[:5], "ok": not problems and worst < Decimal("1e-20")}
    return {"runs": report, "all_ok": all(v["ok"] for v in report.values())}


def check_daily(out_dir: Path) -> dict[str, Any]:
    daily = pd.read_parquet(out_dir / "daily_equity.parquet")
    parts = daily["cash"] + daily["btc_value"] + daily["eth_value"]
    rel = float(((parts - daily["equity"]).abs() / daily["equity"].clip(lower=1.0)).max())
    return {"max_relative_identity_error": rel, "min_cash": float(daily["cash"].min()),
            "min_btc_value": float(daily["btc_value"].min()), "min_eth_value": float(daily["eth_value"].min()),
            "min_equity": float(daily["equity"].min()), "runs": int(daily["run"].nunique()),
            "marks_per_run": sorted({int(n) for n in daily.groupby("run").size()}),
            "last_date": str(daily["date"].max()), "ok": bool(rel < 1e-9 and daily["cash"].min() >= 0
                                                              and daily["equity"].min() > 0)}


def check_b13(out_dir: Path) -> dict[str, Any]:
    """V4: recompute B13 from the saved daily equity without the shared helper."""
    daily = pd.read_parquet(out_dir / "daily_equity.parquet")
    stats = pd.read_csv(out_dir / "b13_statistics.csv")
    ref = daily[daily["run"] == "BTC-TREND"].sort_values("day")
    days = ref["day"].to_numpy(np.int64)
    contiguous = bool(np.array_equal(np.diff(days), np.ones(len(days) - 1)))
    rng = np.random.default_rng(S.SEED)
    weights = M.block_weights(len(days) - 1, 14, 1000, rng).astype(np.float64)
    out: dict[str, Any] = {"axis_contiguous": contiguous, "return_days": int(len(days) - 1), "runs": {}}
    for row in stats.itertuples():
        cand = daily[daily["run"] == row.run].sort_values("day")
        d = np.diff(np.log(cand["equity"].to_numpy())) - np.diff(np.log(ref["equity"].to_numpy()))
        boot = (d @ weights) / len(d)
        b13 = float(d.mean() * 365)
        se = float(boot.std(ddof=1) * 365)
        p = float(norm.sf(b13 / se)) if se > 1e-12 else 1.0
        out["runs"][row.run] = {"b13_recomputed": b13, "b13_saved": float(row.b13),
                                "se_recomputed": se, "se_saved": float(row.bootstrap_se_annualised),
                                "p_recomputed": p, "p_saved": float(row.p_one_sided_reference),
                                "match": bool(abs(b13 - row.b13) < 1e-12 and abs(se - row.bootstrap_se_annualised) < 1e-12
                                              and abs(p - row.p_one_sided_reference) < 1e-9)}
    out["ok"] = contiguous and all(v["match"] for v in out["runs"].values())
    return out


def check_folds_and_decisions(out_dir: Path) -> dict[str, Any]:
    """V2: label maturity, tail coverage, per-fold REL/TB2 status and the missing-value policy."""
    models = json.loads((out_dir / "fold_models_v1.json").read_text("utf-8"))
    forecasts = pd.read_parquet(out_dir / "forecasts_full_calendar.parquet")
    decisions = pd.read_parquet(out_dir / "weekly_decisions.parquet")
    folds = []
    ok = True
    for f in models["folds"]:
        d = f["detail"]
        fold_ok = (d["train_label_max_maturity_day"] < d["first_selection_day"]
                   and d["selection_label_max_maturity_day"] < d["test_start_day"])
        sub = forecasts[forecasts["fold"] == f["fold"]]
        tail_ok = int(sub["purge_tail"].sum()) == d["rows"]["purge_tail_days"] == 29
        covered = int(len(sub)) == d["test_end_day"] - d["test_start_day"]
        folds.append({"fold": f["fold"], "tb2_status": d["tb2_status"],
                      "tb2_complete_case_share_test_calendar": d["tb2_complete_case_share_test_calendar"],
                      "tb2_train_rows": d["rows"]["tb2_train"], "tb2_tau_rows": d["rows"]["tb2_tau_scores"],
                      "tb3_best_iteration": d["tb3_best_iteration"], "tb3_trees": d["tb3_trees"],
                      "tb3_p_down_sd_test": d["tb3_p_down_sd_test_stat"],
                      "tb2_missing_scores_in_calendar": d["tb2_missing_scores_in_calendar"],
                      "rel_missing_in_calendar": d["rel_missing_in_calendar"], "rel_train_rows": d["rows"]["rel_train"],
                      "labels_mature_before_next_partition": bool(fold_ok), "purge_tail_forecast": bool(tail_ok),
                      "full_test_calendar_forecast": bool(covered)})
        ok &= bool(fold_ok and tail_ok and covered)
    per_candidate = {}
    for cid, frame in decisions.groupby("run", sort=True):
        merged = frame.merge(forecasts[["day", "fold"]], on="day", suffixes=("", "_f"))
        per_candidate[str(cid)] = {"mondays": int(len(frame)), "purge_tail_mondays": int(frame["purge_tail"].sum()),
                                   "fold_matches_forecast_fold": bool((merged["fold"] == merged["fold_f"]).all()),
                                   "mondays_without_score": int((frame.get("score_status") == "NO_SCORE_CASH").sum())
                                   if "score_status" in frame else 0,
                                   "rel_missing_mondays": int(frame["rel_missing"].fillna(False).sum())
                                   if "rel_missing" in frame else 0}
    return {"folds": folds, "per_candidate": per_candidate, "ok": ok,
            "tb2_abstaining_folds": [f["fold"] for f in folds if f["tb2_status"] != "OK"]}


def check_entry_residuals(out_dir: Path) -> dict[str, Any]:
    """Cash left right after each entry fill (the P4b all-in sizing reserves the 0.8% fee)."""
    fills = pd.read_parquet(out_dir / "fills.parquet")
    out = {}
    for run, frame in fills[fills["side"] == "BUY"].groupby("run", sort=True):
        if not str(run).startswith("TB"):
            continue
        cash_after = frame["cash_after"].map(Decimal).map(float)
        gross = frame["gross"].astype(float)
        share = cash_after / (cash_after + gross)
        out[str(run)] = {"entries": int(len(frame)), "max_cash_share_after_entry": float(share.max()),
                         "median_cash_share_after_entry": float(share.median())}
    return out


def frozen_check(before: Path, registry_head_bytes: int) -> dict[str, Any]:
    pre = json.loads(before.read_text("utf-8"))
    cmp_ = IT.compare(pre, IT.snapshot())
    registry = P.REGISTRY.read_bytes()
    import subprocess
    head = subprocess.run(["git", "show", "HEAD:artifacts/p5/experiment_registry_v1.jsonl"], check=True,
                          capture_output=True).stdout
    return {**cmp_, "registry_prefix_unchanged_vs_git_head": registry.startswith(head.replace(b"\r\n", b"\n")),
            "registry_bytes": len(registry), "registry_bytes_at_head": registry_head_bytes,
            "protocol_sha256": P.verify_protocols()}


def repeat_run(out_dir: Path) -> dict[str, Any]:
    """Re-run H4-H7 into a scratch folder (no registry writes) and compare every output hash."""
    with tempfile.TemporaryDirectory(dir=".tmp") as tmp:
        again = RN.evaluate_family(Path(tmp) / "repeat", random_runs=S.REPLICATES, register=False)
    saved = {name: P.sha256_file(out_dir / name) for name in again["output_sha256"]}
    diff = sorted(name for name, h in again["output_sha256"].items() if saved[name] != h)
    return {"files_compared": len(saved), "differences": diff, "identical": not diff,
            "repeat_runtime_seconds": again["runtime_seconds"]}


def run_verification(before: Path, out_dir: Path = P.OUT, repeat: bool = True) -> dict[str, Any]:
    head_bytes = len(__import__("subprocess").run(
        ["git", "show", "HEAD:artifacts/p5/experiment_registry_v1.jsonl"], check=True, capture_output=True).stdout)
    result: dict[str, Any] = {"version": "p5b_verification_v1", "fills": check_fills(out_dir),
                              "daily_equity": check_daily(out_dir), "b13": check_b13(out_dir),
                              "folds_and_decisions": check_folds_and_decisions(out_dir),
                              "entry_cash_residuals": check_entry_residuals(out_dir),
                              "frozen_hashes": frozen_check(before, head_bytes)}
    if repeat:
        result["deterministic_repeat"] = repeat_run(out_dir)
    result["all_ok"] = bool(result["fills"]["all_ok"] and result["daily_equity"]["ok"] and result["b13"]["ok"]
                            and result["folds_and_decisions"]["ok"] and result["frozen_hashes"]["unchanged"]
                            and result["frozen_hashes"]["registry_prefix_unchanged_vs_git_head"]
                            and result.get("deterministic_repeat", {"identical": True})["identical"])
    RN.write_json(OUTPUT, result)
    return result


if __name__ == "__main__":
    import sys

    res = run_verification(Path(sys.argv[1]))
    print(json.dumps({"all_ok": res["all_ok"], "frozen_unchanged": res["frozen_hashes"]["unchanged"],
                      "repeat_identical": res.get("deterministic_repeat", {}).get("identical")}, sort_keys=True))
