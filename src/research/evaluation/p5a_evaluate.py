"""Exploratory P5A candidate comparisons, Holm correction, and mechanical selection."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow.compute as pc  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from . import compare as C
from . import metrics as M
from . import p5a_bootstrap as PB
from . import run as RUN
from .p5a_protocol import EXPECTED_TRACK_A, REGISTRY, candidate_family, verify_track_a_protocol
from .p5a_stats import component_p, holm

ART = Path("artifacts/p5a")
BASELINE = Path("artifacts/p4a/baseline_metrics.json")
RECON = ART / "b3_reconstruction_v1.parquet"
PRED = ART / "predictions"
THRESHOLDS = ART / "thresholds"
ALPHA = 0.05
BOOT_REPS = 1000
BLOCK = 28
SEED = 20260101
PRIMARY = (14, 100)
TRAIN_ATTEMPT = "v3"
COVERAGES = (0.05, 0.10, 0.20)


def round_k(coverage: float, n: int) -> int:
    return max(0, int(np.floor(coverage * n + 0.5)))


def _meets_threshold(score: float, threshold: float | None) -> bool:
    return bool(np.isfinite(score) and threshold is not None and score >= threshold)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _component_boot(point_num_x: np.ndarray[Any, Any], point_num_b: np.ndarray[Any, Any],
                    den_x: np.ndarray[Any, Any], den_b: np.ndarray[Any, Any],
                    weights: np.ndarray[Any, Any], controlled: bool) -> tuple[float, np.ndarray[Any, Any]]:
    if controlled:
        total = float(den_x.sum())
        if total == 0:
            return 0.0, np.zeros(weights.shape[1])
        point = float((point_num_x.sum() - point_num_b.sum()) / total)
        denom = den_x @ weights
        with np.errstate(divide="ignore", invalid="ignore"):
            boot = (point_num_x @ weights - point_num_b @ weights) / denom
        return point, boot
    if den_x.sum() == 0 or den_b.sum() == 0:
        return 0.0, np.full(weights.shape[1], np.nan)
    point = float(point_num_x.sum() / den_x.sum() - point_num_b.sum() / den_b.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = (point_num_x @ weights) / (den_x @ weights) - (point_num_b @ weights) / (den_b @ weights)
    return point, boot


def paired_controlled(frame: pd.DataFrame, coverage: float, weights: np.ndarray[Any, Any],
                      *, candidate_specific: bool, date_grid: np.ndarray[Any, Any]) -> dict[str, Any]:
    dates = date_grid
    dp = np.searchsorted(dates, frame.day.to_numpy(np.int64))
    n_dates = len(dates)
    n = np.bincount(dp, minlength=n_dates)
    if candidate_specific:
        k = np.array([round_k(coverage, int(x)) for x in n], dtype=np.int64)
    else:
        k = frame.groupby("day", sort=True).b3_selected.sum().reindex(dates, fill_value=0).to_numpy(np.int64)
    x_pick = C.topk_mask(dp, frame.score_x.to_numpy(np.float64), k)
    b_pick = C.topk_mask(dp, frame.score_b3.to_numpy(np.float64), k)
    up = frame.is_up.to_numpy(bool)
    ux = np.bincount(dp, weights=(x_pick & up).astype(float), minlength=n_dates)
    ub = np.bincount(dp, weights=(b_pick & up).astype(float), minlength=n_dates)
    point, boot = _component_boot(ux, ub, k.astype(float), k.astype(float), weights, True)
    result = component_p(point, boot)
    result.update({"calls_per_selector": int(k.sum()), "dates": int(np.count_nonzero(k)),
                   "selected_candidate": int(x_pick.sum()), "selected_b3": int(b_pick.sum())})
    return result


def natural_comparison(frame: pd.DataFrame, weights: np.ndarray[Any, Any],
                       date_grid: np.ndarray[Any, Any] | None = None) -> dict[str, Any]:
    dates = PB.scored_date_grid(frame.day.to_numpy(np.int64)) if date_grid is None else date_grid
    dp = PB.date_positions(frame.day.to_numpy(np.int64), dates)
    n_dates = len(dates)
    x_pick = frame.x_selected.to_numpy(bool)
    b_pick = frame.b3_selected.to_numpy(bool)
    up = frame.is_up.to_numpy(bool)
    nx = np.bincount(dp, weights=x_pick.astype(float), minlength=n_dates)
    nb = np.bincount(dp, weights=b_pick.astype(float), minlength=n_dates)
    ux = np.bincount(dp, weights=(x_pick & up).astype(float), minlength=n_dates)
    ub = np.bincount(dp, weights=(b_pick & up).astype(float), minlength=n_dates)
    point, boot = _component_boot(ux, ub, nx, nb, weights, False)
    result = component_p(point, boot)
    result.update({"coverage_x_full_eligible": float(x_pick.sum() / max(len(frame), 1)),
                   "coverage_b3_full_eligible": float(b_pick.sum() / max(len(frame), 1)),
                   "calls_x": int(nx.sum()), "calls_b3": int(nb.sum())})
    return result


def _cell_frame(base: pd.DataFrame, pred: pd.DataFrame, fold_thresholds: dict[str, Any],
                coverage: float, *, horizon: int, universe_n: int, logistic: bool,
                include_disputed: bool = False
                ) -> tuple[pd.DataFrame, dict[str, Any]]:
    pred_cols = [x for x in ("day", "symbol", "fold", "score_x", "p_down", "p_sideways")
                 if x in pred.columns]
    merged = base.merge(pred[pred_cols],
                        on=["day", "symbol", "fold"], how="left", validate="one_to_one")
    # Match P4a's evaluation_v1.1 call path: establish positions on the full scored daily
    # calendar before restricting the estimand to non-overlapping episode dates.
    all_dates = PB.scored_date_grid(merged.day.to_numpy(np.int64))
    if not include_disputed:
        merged = merged[merged.quality == 0].copy()
    folds = RUN.load_folds()
    starts = {f.index: f.part("test").start for f in folds}
    merged["episode"] = [((int(d) - starts[int(fi)]) % 14 == 0)
                          for d, fi in zip(merged.day, merged.fold, strict=True)]
    merged = merged[merged.episode].copy()
    merged["is_up"] = merged.y == 2
    b3_threshold = {int(f): float(v) for f, v in fold_thresholds["b3"].items()}
    x_threshold = {int(f): (None if v is None else float(v))
                   for f, v in fold_thresholds["x"].items()}
    merged["b3_selected"] = [p >= b3_threshold[int(f)] for p, f in zip(
        merged.score_b3, merged.fold, strict=True)]
    merged["x_selected"] = [_meets_threshold(float(p), x_threshold[int(f)]) for p, f in zip(
        merged.score_x, merged.fold, strict=True)]
    full_count = len(merged)
    paired = merged[np.isfinite(merged.score_x)].copy()
    # Ensure both controlled selectors are restricted to the exact paired scoreable population.
    paired["score_b3"] = paired.score_b3.astype(float)
    base_counts = merged.groupby("day").b3_selected.sum().reindex(all_dates, fill_value=0)
    paired_counts = paired.groupby("day").size().reindex(all_dates, fill_value=0)
    if logistic:
        k_round = np.array([round_k(coverage, int(n)) for n in paired_counts], dtype=np.int64)
        # C2/D2 controlled subset uses same integer k on the matched population.
        cell_weights = _weights(len(all_dates), horizon, universe_n)
        controlled = paired_controlled(paired, coverage, cell_weights,
                                      candidate_specific=True, date_grid=all_dates)
    else:
        cell_weights = _weights(len(all_dates), horizon, universe_n)
        controlled = paired_controlled(paired, coverage, cell_weights,
                                      candidate_specific=False, date_grid=all_dates)
        k_round = base_counts.to_numpy(np.int64)
    natural = natural_comparison(merged, cell_weights, all_dates)
    natural["rows_removed_for_common_population"] = int(full_count - len(paired))
    natural["logistic_complete_case_share"] = float(len(paired) / max(full_count, 1))
    return merged, {"controlled": controlled, "natural": natural,
                    "paired_rows": len(paired), "full_rows": full_count,
                    "paired_count_by_date": paired_counts.to_list(), "k_by_date": k_round.tolist()}


def _weights(n_dates: int, horizon: int, universe_n: int) -> np.ndarray[Any, Any]:
    """Use evaluation_v1.1 weights with P4a's established per-cell seed schedule."""
    return PB.reference_weights(n_dates, SEED + 1000 * horizon + universe_n)


def _append_registry(entry: dict[str, Any]) -> None:
    with REGISTRY.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")


def _register_evaluation_started() -> dict[str, Any]:
    """Register this evaluation before it emits any candidate result."""
    rows = [json.loads(line) for line in REGISTRY.read_text("utf-8").splitlines() if line.strip()]
    run_id = f"p5a-development-evaluation-{TRAIN_ATTEMPT}-r2"
    if any(row.get("run_id") == run_id for row in rows):
        raise RuntimeError(f"evaluation run {run_id} already exists; outputs are append-only")
    feature_manifest = Path("data/research/features/features_v1_manifest.json")
    config = {"candidate_ids": [x["candidate_id"] for x in candidate_family()],
              "baseline_predictions_sha256": _sha(RECON),
              "features_v1_sha256": _sha(Path("data/research/features/features_v1.parquet")),
              "feature_manifest_sha256": _sha(feature_manifest),
              "bootstrap": {"evaluation": "evaluation_v1.1", "block_positions": BLOCK,
                            "replicates": BOOT_REPS, "seed": SEED},
              "alpha_one_sided": ALPHA, "holdout_alpha": 0.025}
    started = {"run_id": run_id, "status": "RUN_STARTED",
               "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                                         capture_output=True, text=True).stdout.strip(),
               "protocol_sha256": EXPECTED_TRACK_A, "config": config,
               "versions": {"python_executable": sys.executable,
                            "numpy": importlib.metadata.version("numpy"),
                            "pandas": importlib.metadata.version("pandas"),
                            "pyarrow": importlib.metadata.version("pyarrow"),
                            "scikit_learn": importlib.metadata.version("scikit-learn"),
                            "lightgbm": importlib.metadata.version("lightgbm"),
                            "scipy": importlib.metadata.version("scipy"),
                            "mypy": importlib.metadata.version("mypy")}}
    _append_registry(started)
    return started


def _complete_candidate_registrations(primary: list[dict[str, Any]],
                                      configs: dict[str, dict[str, Any]]) -> dict[str, str]:
    rows = [json.loads(line) for line in REGISTRY.read_text("utf-8").splitlines() if line.strip()]
    by_id = {row["candidate_id"]: row for row in primary}
    output_hashes: dict[str, str] = {}
    for candidate_id, row in by_id.items():
        run_id = f"p5a-candidate-{candidate_id}-{TRAIN_ATTEMPT}"
        starts = [x for x in rows if x.get("run_id") == run_id and x.get("status") == "RUN_STARTED"]
        if len(starts) != 1:
            raise RuntimeError(f"candidate {candidate_id} must have exactly one RUN_STARTED")
        if any(x.get("run_id") == run_id and x.get("status") == "RUN_COMPLETED" for x in rows):
            raise RuntimeError(f"candidate {candidate_id} already has RUN_COMPLETED")
        prediction = PRED / f"{candidate_id}.parquet"
        thresholds = THRESHOLDS / f"{candidate_id}.json"
        hashes = {str(prediction): _sha(prediction), str(thresholds): _sha(thresholds)}
        output_hashes[candidate_id] = hashes[str(prediction)]
        metrics = {key: value for key, value in row.items()
                   if not key.startswith("_") and key not in {"candidate_id"}}
        complete = {"run_id": run_id, "candidate_id": candidate_id,
                    "status": "RUN_COMPLETED", "primary_cell": True,
                    "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "git_sha": starts[0]["git_sha"], "protocol_sha256": EXPECTED_TRACK_A,
                    "config": configs[candidate_id], "metrics": metrics,
                    "output_sha256": hashes, "versions": starts[0]["versions"]}
        _append_registry(complete)
    return output_hashes


def _threshold_maps(cid: str, h: int, n: int) -> tuple[dict[int, Any], dict[int, Any]]:
    x = json.loads((THRESHOLDS / f"{cid}.json").read_text("utf-8"))["thresholds"]
    baseline = json.loads(BASELINE.read_text("utf-8"))["cells"][f"primary/h{h}/N{n}"]["folds"]
    return ({int(key.rsplit("fold", 1)[1]): value["thresholds"] for key, value in x.items()
             if key.startswith(f"h{h}/N{n}/")},
            {int(row["fold"]): row["thresholds"]["B3"] for row in baseline if row["status"] == "OK"})


def _run_cell(cid: str, h: int, n: int, coverage: float, config: dict[str, Any], base: pd.DataFrame,
              candidate: pd.DataFrame, *, include_disputed: bool = False) -> dict[str, Any]:
    xthr, bthr = _threshold_maps(cid, h, n)
    xt = {f: (None if v[str(coverage)] is None else float(v[str(coverage)]))
          for f, v in xthr.items()}
    bt = {f: float(v[str(coverage)]) for f, v in bthr.items()}
    merged, result = _cell_frame(base, candidate, {"x": xt, "b3": bt}, coverage,
                                 horizon=h, universe_n=n,
                                 logistic=config["family"] == "sklearn_logistic",
                                 include_disputed=include_disputed)
    c, nat = result["controlled"], result["natural"]
    return {"candidate_id": cid, "horizon": h, "N": n, "coverage": coverage,
            "controlled_lift": c["lift"], "controlled_se": c["bootstrap_se"],
            "controlled_ci95": [c["lift"] - 1.959964 * c["bootstrap_se"],
                                 c["lift"] + 1.959964 * c["bootstrap_se"]],
            "p_controlled": c["p"], "p_controlled_diagnostic": c["diagnostic"],
            "natural_lift": nat["lift"], "natural_se": nat["bootstrap_se"],
            "natural_ci95": [nat["lift"] - 1.959964 * nat["bootstrap_se"],
                             nat["lift"] + 1.959964 * nat["bootstrap_se"]],
            "p_natural": nat["p"], "p_natural_diagnostic": nat["diagnostic"],
            "p_joint": max(c["p"], nat["p"]),
            "coverage_x": nat["coverage_x_full_eligible"], "coverage_b3": nat["coverage_b3_full_eligible"],
            "rows_removed_common_population": nat["rows_removed_for_common_population"],
            "logistic_complete_case_share": nat["logistic_complete_case_share"],
            "paired_rows": result["paired_rows"], "eligible_rows": result["full_rows"],
            "exploratory": True, "_frame": merged}


def _summary_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    """Reported, non-gated precision/calibration and stability summaries on paired rows."""
    common = np.isfinite(frame.score_x.to_numpy(np.float64))
    paired = frame.loc[common].copy()
    y = paired.y.to_numpy(np.int64)
    is_up = paired.is_up.to_numpy(bool)
    x_selected = paired.x_selected.to_numpy(bool)
    b_selected = paired.b3_selected.to_numpy(bool)
    up_rate = float(is_up.mean()) if len(is_up) else None
    def precision(selection: np.ndarray[Any, Any]) -> float | None:
        return float(is_up[selection].mean()) if np.any(selection) else None
    x_prob = np.column_stack([paired.p_down, paired.p_sideways, paired.score_x]).astype(np.float64)
    b_prob = np.column_stack([paired.p3cal_down, paired.p3cal_sideways,
                              paired.score_b3]).astype(np.float64)
    x_brier = float(np.mean(np.sum((x_prob - np.eye(3)[y]) ** 2, axis=1)))
    b_brier = float(np.mean(np.sum((b_prob - np.eye(3)[y]) ** 2, axis=1)))
    x_ece, _ = M.reliability(paired.score_x.to_numpy(np.float64), is_up, 10)
    b_ece, _ = M.reliability(paired.score_b3.to_numpy(np.float64), is_up, 10)
    yearly: dict[str, Any] = {}
    years = np.array([int(str(np.datetime64(int(d), "D"))[:4]) for d in paired.day])
    for year in sorted(np.unique(years)):
        mask = years == year
        local_up = is_up[mask]
        local_sel = x_selected[mask]
        local_bsel = b_selected[mask]
        yearly[str(int(year))] = {"rows": int(mask.sum()), "realized_up_rate": float(local_up.mean()),
                                  "candidate_precision": float(local_up[local_sel].mean())
                                  if np.any(local_sel) else None,
                                  "b3_precision": float(local_up[local_bsel].mean())
                                  if np.any(local_bsel) else None}
    regime: dict[str, Any] = {}
    feature = pq.read_table("data/research/features/features_v1.parquet",
                            columns=["day", "symbol", "btc_above_sma_200d"]).to_pandas()
    paired = paired.merge(feature, on=["day", "symbol"], how="left", validate="one_to_one")
    for label, condition in (("BTC_ABOVE_200D", paired.btc_above_sma_200d == 1.0),
                             ("BTC_NOT_ABOVE_200D", paired.btc_above_sma_200d == 0.0)):
        mask = condition.to_numpy(bool)
        local_up = paired.is_up.to_numpy(bool)[mask]
        local_x = paired.x_selected.to_numpy(bool)[mask]
        local_b = paired.b3_selected.to_numpy(bool)[mask]
        regime[label] = {"rows": int(mask.sum()),
                         "candidate_precision": float(local_up[local_x].mean())
                         if np.any(local_x) else None,
                         "b3_precision": float(local_up[local_b].mean()) if np.any(local_b) else None,
                         "realized_up_rate": float(local_up.mean()) if len(local_up) else None}
    return {"common_scoreable_rows": int(len(paired)), "eligible_rows": int(len(frame)),
            "rows_removed": int(len(frame) - len(paired)),
            "date_matched_realized_up_rate": up_rate,
            "candidate_up_precision": precision(x_selected), "b3_up_precision": precision(b_selected),
            "candidate_brier": x_brier, "b3_brier": b_brier,
            "candidate_ece_10": x_ece, "b3_ece_10": b_ece,
            "stability_by_year": yearly, "stability_by_btc_regime": regime}


def _selection_key(row: dict[str, Any], configs: dict[str, dict[str, Any]]) -> tuple[Any, ...]:
    cfg = configs[row["candidate_id"]]
    # Primary pooled controlled lift first; registered ties, then approved D3 residual tie rules.
    if cfg["family"] == "lightgbm":
        return (-row["controlled_lift"], 1, cfg["num_leaves"], -cfg["min_data_in_leaf"],
                0 if cfg["calibration"] == "raw" else 1, 0.0)
    # D3 is the final fallback after the registered LightGBM tie-breaks: logistic wins a
    # remaining cross-family tie, and smaller C resolves a tie between logistic candidates.
    return (-row["controlled_lift"], 0, 0, 0, 0, float(cfg["C"]))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    clean = [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in clean for key in row))
    with path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(clean)


def evaluate_all() -> dict[str, Any]:
    verify_track_a_protocol()
    if hashlib.sha256(Path("artifacts/p5/track_a_protocol_v1.json").read_bytes()).hexdigest() \
            != EXPECTED_TRACK_A:
        raise RuntimeError("Track A protocol hash mismatch")
    configs = {x["candidate_id"]: x["config"] for x in candidate_family()}
    eval_started = _register_evaluation_started()
    baselines = pq.read_table(RECON, columns=["variant", "horizon", "universe_n", "day", "symbol",
                                              "fold", "y", "quality", "p3cal_down", "p3cal_sideways",
                                              "p3cal_up", "forecast_kind"])
    metrics: list[dict[str, Any]] = []
    primary: list[dict[str, Any]] = []
    primary_frames: dict[str, pd.DataFrame] = {}
    primary_sensitivity: dict[str, dict[str, Any]] = {}
    for cid, config in configs.items():
        candidate = pq.read_table(PRED / f"{cid}.parquet").to_pandas()
        for h in (7, 14, 28):
            for n in (50, 100):
                b = baselines.filter(pc.and_(pc.equal(baselines["variant"], "primary"),
                                     pc.and_(pc.equal(baselines["horizon"], h),
                                             pc.and_(pc.equal(baselines["universe_n"], n),
                                                     pc.equal(baselines["forecast_kind"], "P4A_PURGED_TEST"))))).to_pandas()
                c = candidate[(candidate.horizon == h) & (candidate.universe_n == n)
                              & (candidate.forecast_kind == "P4A_PURGED_TEST")].copy()
                b = b.rename(columns={"p3cal_up": "score_b3"})
                c = c.rename(columns={"score_up": "score_x"})
                for coverage in COVERAGES:
                    result = _run_cell(cid, h, n, coverage, config, b, c)
                    metrics.append(result)
                    if (h, n) == PRIMARY and coverage == 0.10:
                        primary.append(result)
                        primary_frames[cid] = result["_frame"]
                        sensitivity = _run_cell(cid, h, n, coverage, config, b, c,
                                                include_disputed=True)
                        primary_sensitivity[cid] = {
                            "controlled_lift_all_quality": sensitivity["controlled_lift"],
                            "natural_lift_all_quality": sensitivity["natural_lift"],
                            "eligible_rows_all_quality": sensitivity["eligible_rows"],
                            "rows_removed_disputed": int((b.quality != 0).sum()),
                        }
        print(f"evaluated {cid}", flush=True)
    holm_results = holm([float(r["p_joint"]) for r in primary], alpha=ALPHA)
    for row, adjust in zip(primary, holm_results, strict=True):
        row.update(adjust)
        row["lift_controlled"] = row["controlled_lift"]
        row["ci_low"] = row["controlled_ci95"][0]
        row["ci_high"] = row["controlled_ci95"][1]
        row["selected_for_holdout_eligible"] = (row["logistic_complete_case_share"] >= 0.90
                                                or configs[row["candidate_id"]]["family"] != "sklearn_logistic")
        row.update({f"sensitivity_{key}": value
                    for key, value in primary_sensitivity[row["candidate_id"]].items()})
    eligible = [r for r in primary if r["selected_for_holdout_eligible"]]
    selected = sorted(eligible, key=lambda r: _selection_key(r, configs))[0]
    _write_csv(ART / "all_cell_results.csv", metrics)
    _write_csv(ART / "primary_cell_results.csv", primary)
    selection = {"selected_candidate": selected["candidate_id"],
                 "selected_controlled_lift": selected["controlled_lift"],
                 "survived_holm": selected["reject"], "development_alpha_one_sided": ALPHA,
                 "holdout_alpha_track_a": 0.025,
                 "selection_rule": "best pooled primary-cell controlled lift; registered and D3 tie-breaks",
                 "exploratory": True,
                 "holm_rejections": [r["candidate_id"] for r in primary if r["reject"]],
                 "headline": ("At least one candidate beat B3 after Holm" if any(r["reject"] for r in primary)
                              else "No candidate beat B3 after Holm")}
    reported = {cid: _summary_metrics(frame) | {"disputed_row_sensitivity": primary_sensitivity[cid]}
                for cid, frame in primary_frames.items()}
    report_path = ART / "reported_primary_metrics.json"
    with report_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(reported, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    path = ART / "selection_v1.json"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(selection, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    candidate_hashes = _complete_candidate_registrations(primary, configs)
    eval_outputs = {str(p): _sha(p) for p in
                    (ART / "all_cell_results.csv", ART / "primary_cell_results.csv", path, report_path)}
    _append_registry({**eval_started, "status": "RUN_COMPLETED",
                      "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                      "metrics": {"status": "EXPLORATORY_COMPLETE", "candidate_count": len(configs),
                                  "selected_candidate": selected["candidate_id"],
                                  "holm_rejections": [r["candidate_id"] for r in primary if r["reject"]]},
                      "candidate_prediction_sha256": candidate_hashes,
                      "output_sha256": eval_outputs})
    return {"selection": selection, "primary": [{k: v for k, v in r.items() if not k.startswith("_")}
                                                  for r in primary],
            "candidate_count": len(configs)}


if __name__ == "__main__":
    print(json.dumps(evaluate_all(), sort_keys=True, ensure_ascii=False))
