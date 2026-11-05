"""Registered C4-C6 equal-skill null validation, before P5A candidate training."""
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
import pyarrow.compute as pc  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..targets import labels as L
from ..validation import folds as F
from ..validation import holdout as H
from . import baselines as B
from . import compare as C
from . import p5a_bootstrap as PB
from . import run as RUN
from .p5a_protocol import EXPECTED_TRACK_A, REGISTRY, candidate_family, verify_sources
from .p5a_stats import clopper_pearson, component_p, holm

ART = Path("artifacts/p5a")
RECON = ART / "b3_reconstruction_v1.parquet"
LABELS = Path("data/research/labels/labels_v1.parquet")
BASELINE = Path("artifacts/p4a/baseline_metrics.json")
BOOT_SEED = 20260101
OUTER_SEED = 20260202
OUTER_REPS = 1000
BLOCK_DAYS = 28
BOOT_REPS = 1000
ALPHA_COMPONENTS = (0.025, 0.05)
NOISE_MULTIPLE = 1.0
PRIMARY_HORIZON = 14
PRIMARY_N = 100
BOOT_CELL_SEED = BOOT_SEED + 1000 * PRIMARY_HORIZON + PRIMARY_N
RUN_ID = "p5a-null-validation-c4-c6-v1-r6"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _versions() -> dict[str, str]:
    return {"python_executable": sys.executable, **{name: importlib.metadata.version(pkg) for name, pkg in {
        "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow",
        "scikit_learn": "scikit-learn", "lightgbm": "lightgbm", "scipy": "scipy",
        "mypy": "mypy"}.items()}}


def _registry(status: str, config: dict[str, Any], metrics: dict[str, Any],
              output_hashes: dict[str, str] | None = None) -> None:
    rows = [json.loads(x) for x in REGISTRY.read_text("utf-8").splitlines() if x.strip()]
    seen = [x for x in rows if x.get("run_id") == RUN_ID]
    if any(x.get("status") == status for x in seen):
        raise RuntimeError(f"registry already contains {RUN_ID} {status}; registry entries are append-only")
    if status == "RUN_STARTED" and seen:
        raise RuntimeError(f"registry already contains {RUN_ID}; a run ID may not be reused")
    if status == "RUN_COMPLETED" and not any(x.get("status") == "RUN_STARTED" for x in seen):
        raise RuntimeError(f"{RUN_ID} cannot complete without RUN_STARTED")
    entry: dict[str, Any] = {
        "run_id": RUN_ID, "status": status,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                                  capture_output=True, text=True).stdout.strip(),
        "protocol_sha256": EXPECTED_TRACK_A, "config": config, "metrics": metrics,
        "versions": _versions(),
    }
    if output_hashes is not None:
        entry["output_sha256"] = output_hashes
    with REGISTRY.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")


def _selection_scores() -> dict[int, np.ndarray[Any, Any]]:
    """Recover B3 scores on the P4a selection partition through the unchanged B3 callable."""
    labels = L.load_labels(LABELS)
    H.assert_development_only(labels["day"])
    rows = RUN.rows_for(labels, 14, 100, "class_primary")
    folds = RUN.load_folds()
    out: dict[int, np.ndarray[Any, Any]] = {}
    for fold in folds:
        parts = {p.name: F.purge(rows["day"], p) for p in fold.partitions}
        ok = rows["quality"] == 0
        train = parts["train"] & ok
        selection = parts["selection"] & ok
        calibration = parts["calibration"] & ok
        if min(int(train.sum()), int(selection.sum()), int(calibration.sum())) < 50:
            continue
        model, _ = B.fit_b3(RUN.x_matrix(rows, train), rows["y"][train],
                            RUN.x_matrix(rows, selection), rows["y"][selection],
                            RUN.x_matrix(rows, calibration), rows["y"][calibration])
        # C5 fits synthetic thresholds on the chronological selection partition using scores only.
        scores = model.predict_calibrated(RUN.x_matrix(rows, selection))[:, B.UP]
        out[fold.index] = scores
    return out


def _test_frame() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any],
                            np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any],
                            np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    table = pq.read_table(RECON)
    mask = pc.and_(pc.equal(table["variant"], "primary"),
                   pc.and_(pc.equal(table["horizon"], 14),
                           pc.and_(pc.equal(table["universe_n"], 100),
                                    pc.equal(table["forecast_kind"], "P4A_PURGED_TEST"))))
    t = table.filter(mask).select(["day", "symbol", "fold", "y", "quality", "p3cal_up"])
    all_day = t["day"].to_numpy().astype(np.int64)
    grid = PB.scored_date_grid(all_day)
    quality = t["quality"].to_numpy().astype(np.int64)
    symbol_all = np.asarray(t["symbol"].to_pylist(), dtype=object)
    fold_all = t["fold"].to_numpy().astype(np.int64)
    y_all = t["y"].to_numpy().astype(np.int64)
    score_all = t["p3cal_up"].to_numpy().astype(np.float64)
    folds = RUN.load_folds()
    starts = {f.index: f.part("test").start for f in folds}
    episode_all = np.array([(int(d) - starts[int(fi)]) % 14 == 0
                            for d, fi in zip(all_day, fold_all, strict=True)])
    keep = (quality == 0) & np.isfinite(score_all)
    day, symbol, fold, y, score, episode = (a[keep] for a in
                                             (all_day, symbol_all, fold_all, y_all,
                                              score_all, episode_all))
    order = np.lexsort((symbol, day))
    day, fold, y, score, episode = (a[order] for a in (day, fold, y, score, episode))
    date_pos = PB.date_positions(day, grid)
    up = y == B.UP
    thresholds = json.loads(BASELINE.read_text("utf-8"))["cells"]["primary/h14/N100"]["folds"]
    threshold_by_fold = {int(x["fold"]): float(x["thresholds"]["B3"]["0.1"])
                         for x in thresholds if x["status"] == "OK"}
    b3_selected = episode & np.array([p >= threshold_by_fold[int(f)]
                                      for p, f in zip(score, fold, strict=True)])
    k = np.bincount(date_pos, weights=b3_selected.astype(np.float64), minlength=len(grid)).astype(np.int64)
    return day, fold, date_pos, up, score, k, episode, grid


def _selection_thresholds(calibration: dict[int, np.ndarray[Any, Any]], rng: np.random.Generator,
                           folds: np.ndarray[Any, Any], noise_sd: float,
                           n_copies: int = 1) -> np.ndarray[Any, Any]:
    result = np.empty((n_copies, len(np.unique(folds))), dtype=np.float64)
    unique_folds = np.unique(folds)
    for copy in range(n_copies):
        for j, fold in enumerate(unique_folds):
            base = calibration[int(fold)]
            noisy = base + rng.normal(0.0, noise_sd, len(base))
            result[copy, j] = np.quantile(noisy, 0.90, method="higher")
    return result


def _summaries(date_pos: np.ndarray[Any, Any], up: np.ndarray[Any, Any],
               sel_x: np.ndarray[Any, Any], sel_b: np.ndarray[Any, Any],
               k: np.ndarray[Any, Any], weights: np.ndarray[Any, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    t = weights.shape[0]
    ux = np.bincount(date_pos, weights=(sel_x & up).astype(float), minlength=t)
    ub = np.bincount(date_pos, weights=(sel_b & up).astype(float), minlength=t)
    total = float(k.sum())
    controlled_point = float((ux.sum() - ub.sum()) / total) if total else 0.0
    if total:
        with np.errstate(divide="ignore", invalid="ignore"):
            controlled_boot = ((ux @ weights) - (ub @ weights)) / (k @ weights)
    else:
        controlled_boot = np.zeros(weights.shape[1])
    controlled = component_p(controlled_point, controlled_boot)

    nx = np.bincount(date_pos, weights=sel_x.astype(float), minlength=t)
    nb = np.bincount(date_pos, weights=sel_b.astype(float), minlength=t)
    if nx.sum() == 0 or nb.sum() == 0:
        natural = {"lift": 0.0, "bootstrap_se": float("nan"), "p": 1.0,
                   "diagnostic": "INVALID_SE"}
    else:
        natural_point = float(ux.sum() / nx.sum() - ub.sum() / nb.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            natural_boot = (ux @ weights) / (nx @ weights) - (ub @ weights) / (nb @ weights)
        natural = component_p(natural_point, natural_boot)
    return controlled, natural


def _threshold_mask(score: np.ndarray[Any, Any], fold: np.ndarray[Any, Any],
                    thresholds: np.ndarray[Any, Any], fold_ids: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    lookup = {int(f): float(thresholds[i]) for i, f in enumerate(fold_ids)}
    return np.array([float(x) >= lookup[int(f)] for x, f in zip(score, fold, strict=True)])


def _simulate_components(reps: int, seed: int, calibration: dict[int, np.ndarray[Any, Any]],
                         test: tuple[Any, ...], weights: np.ndarray[Any, Any],
                         *, candidates: int) -> dict[str, Any]:
    day, fold, date_pos, up, b3_test, k, episode, _grid = test
    del day
    fold_ids = np.unique(fold)
    noise_sd = float(np.std(b3_test[episode], ddof=0))
    identity_sel = C.topk_mask(date_pos, b3_test, k)
    identity_control, identity_natural = _summaries(date_pos, up, identity_sel, identity_sel, k, weights)
    identity_ok = (identity_control["lift"] == 0.0 and identity_control["p"] == 1.0
                   and identity_control["bootstrap_se"] == 0.0
                   and identity_natural["lift"] == 0.0 and identity_natural["p"] == 1.0
                   and identity_natural["bootstrap_se"] == 0.0)
    if not identity_ok:
        raise RuntimeError("B3 compared with itself failed zero-lift, zero-SE, p=1 identity")
    rng = np.random.default_rng(seed)
    p_controlled = np.ones((reps, candidates), dtype=np.float64)
    p_natural = np.ones((reps, candidates), dtype=np.float64)
    cov_candidate = np.zeros((reps, candidates), dtype=np.float64)
    cov_b3 = np.zeros(reps, dtype=np.float64)
    for rep in range(reps):
        b_sel_base = {int(fi): calibration[int(fi)] + rng.normal(0.0, NOISE_MULTIPLE * noise_sd,
                                                                  len(calibration[int(fi)]))
                      for fi in fold_ids}
        b_test = b3_test + rng.normal(0.0, NOISE_MULTIPLE * noise_sd, len(b3_test))
        b_thr = np.array([np.quantile(b_sel_base[int(fi)], 0.90, method="higher") for fi in fold_ids])
        b_nat = _threshold_mask(b_test, fold, b_thr, fold_ids) & episode
        cov_b3[rep] = float(b_nat.sum() / max(int(episode.sum()), 1))
        for c in range(candidates):
            x_sel = {int(fi): calibration[int(fi)] + rng.normal(0.0, NOISE_MULTIPLE * noise_sd,
                                                                 len(calibration[int(fi)]))
                     for fi in fold_ids}
            x_test = b3_test + rng.normal(0.0, NOISE_MULTIPLE * noise_sd, len(b3_test))
            x_thr = np.array([np.quantile(x_sel[int(fi)], 0.90, method="higher") for fi in fold_ids])
            x_nat = _threshold_mask(x_test, fold, x_thr, fold_ids) & episode
            cov_candidate[rep, c] = float(x_nat.sum() / max(int(episode.sum()), 1))
            # Controlled pairs retain the P4a B3 per-date selected counts and population.
            x_pick = C.topk_mask(date_pos, x_test, k)
            b_pick = C.topk_mask(date_pos, b_test, k)
            controlled, natural = _summaries(date_pos, up, x_pick, b_pick, k, weights)
            p_controlled[rep, c], p_natural[rep, c] = controlled["p"], natural["p"]
            # Candidate natural thresholds were fit on the separate selection copy.
            natural = _summaries(date_pos, up, x_nat, b_nat,
                                 np.bincount(date_pos, weights=b_nat.astype(float), minlength=weights.shape[0]),
                                 weights)[1]
            p_natural[rep, c] = natural["p"]
    rates: dict[str, Any] = {}
    for component, values in (("controlled", p_controlled[:, 0]), ("natural", p_natural[:, 0])):
        alpha_results = {}
        for alpha in ALPHA_COMPONENTS:
            k_rej = int(np.sum(values < alpha))
            lo, hi = clopper_pearson(k_rej, reps)
            bounds = (0.01, 0.05) if alpha == 0.025 else (0.02, 0.09)
            alpha_results[str(alpha)] = {"rejected": k_rej, "rate": k_rej / reps,
                                         "ci95_clopper_pearson": [lo, hi],
                                         "required_rate_bounds": list(bounds),
                                         "pass": bounds[0] <= k_rej / reps <= bounds[1]}
        rates[component] = alpha_results
    # C6: each replicate is an 18-candidate family sharing the same synthetic comparator.
    # p_joint must be computed candidate-wise before Holm.
    family_reject = np.zeros(reps, dtype=bool)
    joint = np.maximum(p_controlled[:, :candidates], p_natural[:, :candidates])
    for rep in range(reps):
        family_reject[rep] = any(row["reject"] for row in holm(joint[rep].tolist(), alpha=0.05))
    family_k = int(family_reject.sum())
    family_ci = clopper_pearson(family_k, reps)
    return {
        "replicates": reps, "seed": seed, "noise_sd_multiple": NOISE_MULTIPLE,
        "noise_sd": noise_sd, "block_days": BLOCK_DAYS, "bootstrap_replicates": BOOT_REPS,
        "bootstrap_seed": BOOT_CELL_SEED, "bootstrap_seed_base": BOOT_SEED,
        "controlled": rates["controlled"], "natural": rates["natural"],
        "natural_coverage_summary": {"candidate_mean": float(cov_candidate[:, 0].mean()),
                                     "candidate_sd": float(cov_candidate[:, 0].std(ddof=1)),
                                     "shared_comparator_mean": float(cov_b3.mean()),
                                     "shared_comparator_sd": float(cov_b3.std(ddof=1))},
        "familywise": {"candidate_count": candidates, "joint_p_rule": "max(p_controlled,p_natural)",
                       "holm_alpha": 0.05, "rejected_replicates": family_k,
                       "rate": family_k / reps, "ci95_clopper_pearson": list(family_ci),
                       "pass": family_ci[0] <= 0.05},
        "b3_self_check": {"controlled": identity_control, "natural": identity_natural,
                          "pass": identity_ok},
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")


def _weights(n_dates: int) -> np.ndarray[Any, Any]:
    """Same evaluation_v1.1 weights and P4a per-cell seed schedule for primary h14/N100."""
    return PB.reference_weights(n_dates, BOOT_CELL_SEED)


def _validation_passes(results: dict[str, Any]) -> bool:
    return (all(item["pass"] for item in results["controlled"].values())
            and all(item["pass"] for item in results["natural"].values())
            and bool(results["familywise"]["pass"]))


def _amend_failed_attempts() -> None:
    rows = [json.loads(x) for x in REGISTRY.read_text("utf-8").splitlines() if x.strip()]
    head = subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    for run_id, next_id in (("p5a-null-validation-c4-c6-v1", "p5a-null-validation-c4-c6-v1-r2"),
                            ("p5a-null-validation-c4-c6-v1-r2", "p5a-null-validation-c4-c6-v1-r3")):
        if any(x.get("status") == "RUN_AMENDED" and x.get("run_id") == run_id for x in rows):
            continue
        failed = next((x for x in reversed(rows) if x.get("run_id") == run_id
                       and x.get("status") == "RUN_COMPLETED"), None)
        if failed is None:
            continue
        if failed.get("metrics", {}).get("status") != "ERROR":
            raise RuntimeError(f"unexpected completed status for invalid null run {run_id}")
        entry = {"run_id": run_id, "status": "RUN_AMENDED",
                 "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "git_sha": head,
                 "reason": "The 1000-replicate simulations completed, then the reporting aggregator raised a type error before the rates were inspected. Statistical method, generator, and seeds are unchanged; outputs are superseded by the corrected rerun.",
                 "invalidated_outputs": ["artifacts/p5a/c4_null_validation.csv",
                                         "artifacts/p5a/c5_null_validation.json",
                                         "artifacts/p5a/c6_familywise_validation.json"],
                 "superseding_run_id": next_id, "protocol_sha256": EXPECTED_TRACK_A,
                 "versions": _versions()}
        with REGISTRY.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
        rows.append(entry)
    r3_id = "p5a-null-validation-c4-c6-v1-r3"
    if (any(x.get("run_id") == r3_id and x.get("status") == "RUN_STARTED" for x in rows)
            and not any(x.get("run_id") == r3_id and x.get("status") == "RUN_AMENDED" for x in rows)):
        entry = {"run_id": r3_id, "status": "RUN_AMENDED",
                 "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "git_sha": head,
                 "reason": "Stopped before outputs after confirming C5 requires thresholds from P4a selection-partition scores, rather than calibration-partition scores. Statistical method and seeds are unchanged; corrected run uses selection scores only.",
                 "superseding_run_id": "p5a-null-validation-c4-c6-v1-r4",
                 "protocol_sha256": EXPECTED_TRACK_A, "versions": _versions()}
        with REGISTRY.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")


def run() -> dict[str, Any]:
    verify_sources()
    if hashlib.sha256(Path("artifacts/p5/track_a_protocol_v1.json").read_bytes()).hexdigest() \
            != EXPECTED_TRACK_A:
        raise RuntimeError("frozen Track A protocol hash mismatch")
    if not RECON.exists():
        raise RuntimeError("B3 reconstruction must pass before null validation")
    family = candidate_family()
    config = {"run_id": RUN_ID, "C4_C5_C6": True,
              "outer_replicates": OUTER_REPS, "outer_seed": OUTER_SEED,
              "bootstrap_replicates": BOOT_REPS, "bootstrap_seed_base": BOOT_SEED,
              "bootstrap_seed_cell": BOOT_CELL_SEED,
              "bootstrap_seed_convention": "base + 1000*horizon + universe_n; primary h14/N100",
              "block_days": BLOCK_DAYS, "noise_sd_multiple": NOISE_MULTIPLE,
              "bootstrap_axis": "D4 observed scored-date grid; unique full-panel dates before episode mask",
              "threshold_fit_partition": "P4a_selection_scores_only",
              "candidate_family": [x["candidate_id"] for x in family],
              "reconstruction_sha256": _sha(RECON), "development_alpha": 0.05,
              "holdout_alpha": 0.025,
              "D4_clarification_sha256": _sha(ART / "bootstrap_axis_clarification_v1.json"),
              "gap_audit_sha256": _sha(ART / "bootstrap_gap_audit_v1.json"),
              "planned_outputs": ["artifacts/p5a/c4_null_validation_r6.csv",
                                  "artifacts/p5a/c5_null_validation_r6.json",
                                  "artifacts/p5a/c6_familywise_validation_r6.json"],
              "features_not_built": True, "candidate_training": False}
    _registry("RUN_STARTED", config, {"stage": "started"})
    completed = False
    try:
        calibration = _selection_scores()
        test = _test_frame()
        _, _, date_pos, up, b3_test, _, episode, grid = test
        n_dates = len(grid)
        weights = _weights(n_dates)
        results = _simulate_components(OUTER_REPS, OUTER_SEED, calibration, test, weights, candidates=18)
        results["input_sha256"] = {"b3_reconstruction": _sha(RECON), "labels_v1": _sha(LABELS),
                                   "baseline_metrics": _sha(BASELINE)}
        results["test_rows"] = int(episode.sum())
        results["dates"] = n_dates
        results["episode_dates"] = int(np.unique(date_pos[episode]).size)
        results["p3cal_test_score_sd"] = float(np.std(b3_test[episode], ddof=0))
        outputs = {
            ART / "c4_null_validation_r6.csv": [
                {"component": comp, "alpha": alpha, "replicates": OUTER_REPS,
                 "seed": OUTER_SEED, "bootstrap_seed_base": BOOT_SEED,
                 "bootstrap_seed_cell": BOOT_CELL_SEED, "block_days": BLOCK_DAYS,
                 "bootstrap_replicates": BOOT_REPS, "noise_sd_multiple": NOISE_MULTIPLE,
                 **item}
                for comp in ("controlled", "natural")
                for alpha, item in results[comp].items()],
        }
        for path, rows in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="\n") as f:
                fields = list(rows[0])
                writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        _write_json(ART / "c5_null_validation_r6.json", {
            "specification": "C5 two symmetric selectors with independently perturbed selection/test scores",
            "bootstrap_axis": config["bootstrap_axis"],
            "gap_audit_sha256": config["gap_audit_sha256"],
            **{k: results[k] for k in ("replicates", "seed", "noise_sd_multiple", "noise_sd", "block_days",
                                        "bootstrap_replicates", "bootstrap_seed", "bootstrap_seed_base",
                                        "controlled", "natural",
                                        "natural_coverage_summary", "b3_self_check", "test_rows", "dates",
                                        "episode_dates", "input_sha256")}})
        _write_json(ART / "c6_familywise_validation_r6.json", results["familywise"] | {
            "replicates": OUTER_REPS, "seed": OUTER_SEED, "bootstrap_replicates": BOOT_REPS,
            "bootstrap_seed_base": BOOT_SEED, "bootstrap_seed_cell": BOOT_CELL_SEED,
            "block_days": BLOCK_DAYS,
            "noise_sd_multiple": NOISE_MULTIPLE, "noise_sd": results["noise_sd"],
            "bootstrap_axis": config["bootstrap_axis"],
            "gap_audit_sha256": config["gap_audit_sha256"],
            "shared_synthetic_comparator": True, "shared_historical_path_and_outcomes": True,
            "component_rates": {"controlled": results["controlled"], "natural": results["natural"]},
            "input_sha256": results["input_sha256"]})
        output_hashes = {p.as_posix(): _sha(p) for p in
                         (ART / "c4_null_validation_r6.csv", ART / "c5_null_validation_r6.json",
                          ART / "c6_familywise_validation_r6.json")}
        passes = _validation_passes(results)
        if not passes:
            _registry("RUN_COMPLETED", config, {"status": "FAILED_VALIDATION", "results": results},
                      output_hashes)
            completed = True
            raise RuntimeError("C4-C6 null validation failed; candidate training is prohibited")
        _registry("RUN_COMPLETED", config, {"status": "PASS", "results": results}, output_hashes)
        completed = True
        return results
    except Exception as exc:
        if not completed:
            _registry("RUN_COMPLETED", config, {"status": "ERROR",
                      "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    _amend_failed_attempts()
    print(json.dumps(run(), sort_keys=True, ensure_ascii=False))
