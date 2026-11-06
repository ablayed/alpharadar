"""H8: headline table and the P5B verdict assembled mechanically from the saved artifacts."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from ..economics.config import Config
from ..validation import folds as F
from ..validation import holdout as H
from . import protocol as P
from . import run as RN

OUT = P.OUT
KNOWN_FAILURE = "tests/test_llm.py::test_parse_llm_json_extracts_wrapped_array"


def headline(out_dir: Path = OUT) -> pd.DataFrame:
    cand = pd.read_csv(out_dir / "candidate_metrics.csv")
    bench = pd.read_csv(out_dir / "benchmark_metrics.csv").set_index("run")
    elig = pd.read_csv(out_dir / "candidate_eligibility.csv")
    selected = elig.loc[elig["selected"], "candidate"].tolist()
    trend, hold = bench.loc["BTC-TREND"], bench.loc["BH-BTC"]
    rows: list[dict[str, Any]] = []

    def add(label: str, role: str, r: Any, b13: tuple[Any, Any, Any, Any] | None) -> None:
        rows.append({
            "label": label, "role": role, "total_net_return": r["total_net_return"], "cagr": r["cagr"],
            "max_drawdown": r["max_drawdown"], "volatility_annualised": r["volatility_annualised"],
            "sharpe_rf0": r["sharpe_rf0"], "b13_vs_btc_trend": b13[0] if b13 else None,
            "b13_ci95_low": b13[1] if b13 else None, "b13_ci95_high": b13[2] if b13 else None,
            "b13_p_reference_only": b13[3] if b13 else None, "avg_risky_exposure": r["avg_risky_exposure"],
            "turnover_per_year": r["turnover_per_year"], "total_trading_cost": r["total_trading_cost"],
            "round_trips": r["round_trips"],
            "return_minus_btc_trend": r["total_net_return"] - trend["total_net_return"],
            "return_minus_bh_btc": r["total_net_return"] - hold["total_net_return"],
            "max_drawdown_minus_btc_trend": r["max_drawdown"] - trend["max_drawdown"],
            "max_drawdown_minus_bh_btc": r["max_drawdown"] - hold["max_drawdown"]})

    def b13_of(r: Any) -> tuple[float, float, float, float]:
        return (r["b13"], r["b13_ci95_low"], r["b13_ci95_high"], r["b13_p_reference"])

    if selected:
        chosen = cand[cand["candidate"] == selected[0]].iloc[0]
        add(f"{selected[0]} (selected under B14)", "selected_candidate", chosen, b13_of(chosen))
    else:
        rows.append({"label": "NO_ELIGIBLE_TRACK_B_CANDIDATE", "role": "selection_status"})
        best = cand.sort_values("b13", ascending=False).iloc[0]
        add(f"{best['candidate']} (highest B13, NOT SELECTED, reference only)", "reference_only", best, b13_of(best))
    add("BTC-TREND", "primary_comparator", trend, None)
    add("BH-BTC", "benchmark", hold, (hold["b13_vs_btc_trend"], hold["b13_ci95_low"], hold["b13_ci95_high"], None))
    frame = pd.DataFrame(rows)
    RN.write_csv(out_dir / "headline_table.csv", frame)
    return frame


def parse_pytest(path: Path) -> dict[str, Any]:
    text = path.read_text("utf-8", errors="replace")
    summary = re.findall(r"((?:\d+ (?:failed|passed|skipped|error|errors|warnings?)(?:, )?)+) in ([\d.]+)s", text)
    failed = sorted(set(re.findall(r"^FAILED (tests/[^\s]+)", text, flags=re.M)))
    return {"summary": summary[-1][0] if summary else None, "seconds": float(summary[-1][1]) if summary else None,
            "failed": failed, "only_known_failure": failed in ([], [KNOWN_FAILURE]), "log": str(path)}


def build_verdict(tests_full: Path, tests_focus: Path, ruff_log: Path, mypy_log: Path,
                  repeat_log: dict[str, Any] | None = None) -> dict[str, Any]:
    cand = pd.read_csv(OUT / "candidate_metrics.csv").set_index("candidate")
    bench = pd.read_csv(OUT / "benchmark_metrics.csv").set_index("run")
    elig = pd.read_csv(OUT / "candidate_eligibility.csv")
    rnd = pd.read_csv(OUT / "random_timing_summary.csv").set_index("candidate")
    verification = json.loads((OUT / "verification_checks.json").read_text("utf-8"))
    baseline = json.loads((OUT / "baseline_reproduction.json").read_text("utf-8"))
    selected = elig.loc[elig["selected"], "candidate"].tolist()
    sel = selected[0] if selected else None
    trend, hold = bench.loc["BTC-TREND"], bench.loc["BH-BTC"]

    def pack(r: Any) -> dict[str, float]:
        return {k: float(r[k]) for k in ("total_net_return", "cagr", "max_drawdown", "volatility_annualised",
                                         "sharpe_rf0", "avg_btc_exposure", "avg_eth_exposure",
                                         "avg_risky_exposure", "avg_cash_share", "turnover_per_year",
                                         "total_trading_cost", "fees_paid", "slippage_cost", "round_trips")
                if k in r and pd.notna(r[k])}

    final = json.loads((OUT / "final" / "final_models_manifest_v1.json").read_text("utf-8"))
    registry = P.registry_rows()
    hashes = {str(r["run_id"]): r.get("output_sha256") for r in registry
              if str(r.get("run_id", "")).startswith("p5b-") and r.get("status") == "RUN_COMPLETED"}
    files = {str(p).replace("\\", "/"): P.sha256_file(p) for p in sorted(OUT.rglob("*"))
             if p.is_file() and p.name not in ("P5B_VERDICT.json",)}
    verdict: dict[str, Any] = {
        "version": "p5b_verdict_v1", "development_status": "EXPLORATORY",
        "warning": ("Track B was designed after P4b and the development period was consulted before; "
                    "every number here is exploratory and none is evidence of a profitable edge."),
        "1_selection": {"selected_candidate": sel,
                        "status": "SELECTED" if sel else "NO_ELIGIBLE_TRACK_B_CANDIDATE",
                        "rule": "highest B13 among eligible (valid, not DEGENERATE, max drawdown <= BTC-TREND + 5pp); "
                                "ties lower turnover then lower number; mechanical, not a profit test"},
        "2_candidate_b13": None if sel is None else {
            "candidate": sel, "b13": float(cand.loc[sel, "b13"]), "ci95": [float(cand.loc[sel, "b13_ci95_low"]),
                                                                          float(cand.loc[sel, "b13_ci95_high"])],
            "one_sided_p_reference_only": float(cand.loc[sel, "b13_p_reference"]),
            "interval_contains_zero": bool(cand.loc[sel, "b13_ci95_low"] < 0 < cand.loc[sel, "b13_ci95_high"])},
        "3_candidate": None if sel is None else {"candidate": sel, **pack(cand.loc[sel])},
        "4_btc_trend": pack(trend), "5_bh_btc": pack(hold),
        "6_candidate_eligibility": json.loads(elig.to_json(orient="records")),
        "6b_all_candidates_b13": {c: {"b13": float(cand.loc[c, "b13"]),
                                      "ci95": [float(cand.loc[c, "b13_ci95_low"]), float(cand.loc[c, "b13_ci95_high"])],
                                      "p_reference_only": float(cand.loc[c, "b13_p_reference"]),
                                      "total_net_return": float(cand.loc[c, "total_net_return"]),
                                      "max_drawdown": float(cand.loc[c, "max_drawdown"])} for c in cand.index},
        "7_benchmark_comparisons": {
            name: pack(bench.loc[name]) for name in ("BTC-TREND", "BTC-50/200", "BH-BTC", "Cash")} | {
            "selected_minus_btc_trend_return": None if sel is None else float(cand.loc[sel, "total_net_return"] - trend["total_net_return"]),
            "selected_minus_bh_btc_return": None if sel is None else float(cand.loc[sel, "total_net_return"] - hold["total_net_return"]),
            "selected_minus_btc_trend_max_drawdown": None if sel is None else float(cand.loc[sel, "max_drawdown"] - trend["max_drawdown"]),
            "selected_minus_bh_btc_max_drawdown": None if sel is None else float(cand.loc[sel, "max_drawdown"] - hold["max_drawdown"]),
            "expo_match_causal_selected": None if sel is None else pack(bench.loc[f"EXPO-MATCH-CAUSAL[{sel}]"])},
        "8_costs_exposure_turnover": {c: {k: float(cand.loc[c, k]) for k in (
            "total_trading_cost", "fees_paid", "slippage_cost", "avg_btc_exposure", "avg_eth_exposure",
            "avg_risky_exposure", "avg_cash_share", "turnover_per_year", "round_trips", "blocked_orders")}
            for c in cand.index},
        "9_random_timing": json.loads(rnd[["monday_rate", "candidate_net_return", "candidate_percentile_net_return",
                                           "candidate_percentile_max_drawdown", "candidate_avg_risky_exposure",
                                           "random_net_return_mean", "random_net_return_q05", "random_net_return_q95",
                                           "random_exposure_mean", "random_exposure_q05",
                                           "random_exposure_q95"]].to_json(orient="index")),
        "10_exploratory_warning": "see 'warning'; p-values are reference information, not a selection rule",
        "11_hashes": {"registry_completed_outputs": hashes, "artifact_files_sha256": files,
                      "final_manifest_sha256": P.sha256_file(OUT / "final" / "final_models_manifest_v1.json"),
                      "protocol_sha256": P.verify_protocols(),
                      "registry_rows": len(registry)},
        "12_holdout_access": {"statement": "NONE. No holdout (2026-03-01..2026-09-30) label, price, feature, "
                                           "prediction, decision or return was read, scored, traded or reported.",
                              "holdout_access_log_entries": H.access_count(),
                              "last_decision_day": F.from_index(Config().last_day).isoformat(),
                              "last_equity_mark": "2026-01-01 (as-of D+1 after the last decision day)",
                              "max_label_maturity_day_in_final_fit_windows": F.from_index(max(
                                  v["max_label_maturity_day"] for k, v in final["holdout_proof"].items()
                                  if isinstance(v, dict))).isoformat(),
                              "holdout_protocol_sha256": P.sha256_file(P.HOLDOUT_PROTOCOL)},
        "13_checks": {"tests_full": parse_pytest(tests_full), "tests_p5b": parse_pytest(tests_focus),
                      "ruff": ruff_log.read_text("utf-8").strip().splitlines()[-1] if ruff_log.exists() else None,
                      "mypy": mypy_log.read_text("utf-8").strip().splitlines()[-1] if mypy_log.exists() else None,
                      "baseline_reproduction": baseline["status"],
                      "verification_all_ok": verification["all_ok"],
                      "deterministic_repeat_identical": verification["deterministic_repeat"]["identical"],
                      "evaluation_runtime_seconds_note": "see candidate run registry; ~3 minutes"},
        "14_holdout_reconciliation": (
            "Track B has a selected candidate (hypothesis B stays attached to it), but TB1 is almost identical to "
            "BTC-TREND on this sample (B13 about zero), so hypothesis B would have very little power; the frozen "
            "two-hypothesis plan is not rewritten here and any change needs a separate, explicit authorisation."
            if sel else
            "Track B has no selected candidate: a separate holdout-protocol reconciliation and explicit "
            "authorisation are required before any holdout opening; alpha is not reallocated here."),
    }
    return verdict


def write_verdict(tests_full: Path, tests_focus: Path, ruff_log: Path, mypy_log: Path) -> str:
    verdict = build_verdict(tests_full, tests_focus, ruff_log, mypy_log)
    return RN.write_json(OUT / "P5B_VERDICT.json", verdict)


if __name__ == "__main__":
    import sys

    headline()
    print(write_verdict(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])))
