"""Fit and serialize the approved pre-holdout Track A models without evaluation."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from scipy.optimize import minimize_scalar  # type: ignore[import-untyped]
from scipy.special import softmax  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from ..history.store import canonical_json
from ..targets import labels as L
from ..validation import folds as F
from ..validation import holdout as H
from . import baselines as B
from . import run as RUN
from .p5a_protocol import EXPECTED_TRACK_A, verify_locked_environment, verify_track_a_protocol

ART = Path("artifacts/p5a")
FINAL = ART / "final"
FEATURES = Path("data/research/features/features_v1.parquet")
LABELS = Path("data/research/labels/labels_v1.parquet")
HOLDOUT_START = F.day_index(date(2026, 3, 1))
BOUNDARIES = {
    "train": (F.day_index(date(2022, 5, 1)), F.day_index(date(2025, 5, 1))),
    "selection": (F.day_index(date(2025, 5, 1)), F.day_index(date(2025, 11, 1))),
    "calibration": (F.day_index(date(2025, 11, 1)), F.day_index(date(2026, 2, 1))),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _temperature(logits: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> float:
    def loss(value: float) -> float:
        probs = softmax(logits / value, axis=1)
        return float(-np.mean(np.log(np.maximum(probs[np.arange(len(y)), y], 1e-12))))
    result = minimize_scalar(loss, bounds=(0.25, 4.0), method="bounded",
                             options={"xatol": 1e-10, "maxiter": 1000})
    return float(np.clip(result.x, 0.25, 4.0))


def _partition(day: np.ndarray[Any, Any], name: str) -> np.ndarray[Any, Any]:
    start, end = BOUNDARIES[name]
    return (day >= start) & (day < end - F.EMBARGO_DAYS)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(canonical_json(value))


def _append_registry(entry: dict[str, Any]) -> None:
    path = Path("artifacts/p5/experiment_registry_v1.jsonl")
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")


def fit_final(selected_id: str) -> dict[str, Any]:
    verify_track_a_protocol()
    versions = verify_locked_environment()
    selected = json.loads((ART / "selection_v1.json").read_text("utf-8"))["selected_candidate"]
    if selected_id != selected:
        raise RuntimeError("final fit candidate differs from mechanical development selection")
    config = next(x["config"] for x in __import__(
        "src.research.evaluation.p5a_protocol", fromlist=["candidate_family"]
    ).candidate_family() if x["candidate_id"] == selected_id)
    label_arrays = L.load_labels(LABELS)
    H.assert_development_only(label_arrays["day"])
    fdf = pq.read_table(FEATURES).to_pandas()
    if int(fdf.day.max()) >= HOLDOUT_START:
        raise RuntimeError("final fit feature input contains a holdout decision date")
    labels_sha, feature_sha = _sha(LABELS), _sha(FEATURES)
    feature_hash = json.loads((Path("data/research/features/features_v1_manifest.json"))
                              .read_text("utf-8"))["feature_definition_sha256"]
    if feature_hash != __import__(
        "src.research.features.features_v1", fromlist=["FEATURE_HASH"]
    ).FEATURE_HASH:
        raise RuntimeError("final-fit feature definition hash mismatch")
    FINAL.mkdir(parents=True, exist_ok=True)
    run_id = "p5a-final-prefit-models-v1"
    registry = Path("artifacts/p5/experiment_registry_v1.jsonl")
    registry_rows = [json.loads(line) for line in registry.read_text("utf-8").splitlines()
                     if line.strip()]
    if any(row.get("run_id") == run_id for row in registry_rows):
        raise RuntimeError(f"final fit run {run_id} already exists; use a new versioned run")
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                             capture_output=True, text=True).stdout.strip()
    started = {"run_id": run_id, "status": "RUN_STARTED",
               "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "git_sha": git_sha, "protocol_sha256": EXPECTED_TRACK_A,
               "config": {"selected_candidate": selected_id, "final_training_windows": BOUNDARIES,
                          "features_v1_sha256": feature_sha, "labels_v1_sha256": labels_sha,
                          "feature_definition_sha256": feature_hash, "holdout_access": "NONE"},
               "versions": versions}
    _append_registry(started)
    files: dict[str, dict[str, Any]] = {}
    proof: dict[str, Any] = {"holdout_start_day": HOLDOUT_START, "horizons": {}}

    for horizon in L.HORIZONS:
        rows = RUN.rows_for(label_arrays, horizon, 100, "class_primary")
        base = pd.DataFrame({"day": rows["day"], "symbol": rows["symbol"].astype(str),
                             "y": rows["y"], "quality": rows["quality"]})
        joined = base.merge(fdf, on=["day", "symbol"], how="left", validate="one_to_one")
        day = joined.day.to_numpy(np.int64)
        y = joined.y.to_numpy(np.int64)
        quality = joined.quality.to_numpy(np.int8)
        x = joined.loc[:, list(__import__(
            "src.research.features.features_v1", fromlist=["NAMES"]
        ).NAMES)].to_numpy(np.float64)
        if np.isinf(x).any():
            raise RuntimeError("final-fit feature matrix contains infinity")
        masks = {name: _partition(day, name) & (quality == 0) for name in BOUNDARIES}
        if any(not mask.any() for mask in masks.values()):
            raise RuntimeError(f"final fit has an empty purged partition at horizon {horizon}")
        used = np.logical_or.reduce(list(masks.values()))
        if int(day[used].max()) >= HOLDOUT_START or int((day[used] + horizon).max()) >= HOLDOUT_START:
            raise RuntimeError("final fit includes a holdout decision or a label maturing on/after holdout")
        proof["horizons"][str(horizon)] = {
            "rows": {name: int(mask.sum()) for name, mask in masks.items()},
            "max_decision_day": int(day[used].max()),
            "max_label_maturity_day": int((day[used] + horizon).max()),
            "no_holdout_input": True,
        }

        prefix = f"h{horizon}"
        thresholds: dict[str, float]
        if config["family"] == "lightgbm":
            params = {k: v for k, v in config.items()
                      if k not in {"family", "calibration", "num_class"}}
            params.update(objective="multiclass", num_class=3, metric="multi_logloss", verbosity=-1)
            dtrain = lgb.Dataset(x[masks["train"]], label=y[masks["train"]],
                                feature_name=list(__import__(
                                    "src.research.features.features_v1", fromlist=["NAMES"]
                                ).NAMES))
            dsel = lgb.Dataset(x[masks["selection"]], label=y[masks["selection"]], reference=dtrain)
            booster = lgb.train(params, dtrain, num_boost_round=2000,
                                valid_sets=[dsel], valid_names=["selection"],
                                callbacks=[lgb.early_stopping(100, verbose=False),
                                           lgb.log_evaluation(0)])
            best_iter = int(booster.best_iteration or 2000)
            logits = np.asarray(booster.predict(x[masks["calibration"]], raw_score=True,
                                                num_iteration=best_iter), dtype=np.float64)
            temp = (_temperature(logits, y[masks["calibration"]])
                    if config["calibration"] == "temperature" else 1.0)
            pcal = softmax(logits / temp, axis=1)[:, B.UP]
            thresholds = {str(k): v for k, v in B.coverage_thresholds(pcal).items()}
            model_path = FINAL / f"selected_{selected_id}_{prefix}.txt"
            booster.save_model(str(model_path), num_iteration=best_iter)
            meta_path = FINAL / f"selected_{selected_id}_{prefix}.json"
            meta = {"candidate_id": selected_id, "horizon": horizon, "configuration": config,
                    "feature_definition_sha256": feature_hash, "best_iteration": best_iter,
                    "temperature": temp, "calibration_rows": int(masks["calibration"].sum()),
                    "coverage_thresholds": thresholds, "input_sha256": {
                        "features_v1": feature_sha, "labels_v1": labels_sha}}
            _write_json(meta_path, meta)
            files[str(model_path)] = {"sha256": _sha(model_path), "kind": "lightgbm_model"}
        else:
            feature_complete = np.isfinite(x).all(axis=1)
            train = masks["train"] & feature_complete
            calibration = masks["calibration"] & feature_complete
            scaler = StandardScaler().fit(x[train])
            model = LogisticRegression(C=float(config["C"]), solver="lbfgs", penalty="l2",
                                       max_iter=5000)
            model.fit(scaler.transform(x[train]), y[train])
            pcal_all = model.predict_proba(scaler.transform(x[calibration]))
            class_to_col = {int(c): i for i, c in enumerate(model.classes_)}
            pcal = pcal_all[:, class_to_col[B.UP]]
            thresholds = {str(k): v for k, v in B.coverage_thresholds(pcal).items()}
            meta_path = FINAL / f"selected_{selected_id}_{prefix}.json"
            meta = {"candidate_id": selected_id, "horizon": horizon, "configuration": config,
                    "feature_definition_sha256": feature_hash, "best_iteration": None,
                    "temperature": 1.0, "calibration_rows": int(calibration.sum()),
                    "complete_case_train_rows": int(train.sum()), "coverage_thresholds": thresholds,
                    "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
                    "classes": model.classes_.tolist(), "coef": model.coef_.tolist(),
                    "intercept": model.intercept_.tolist(), "input_sha256": {
                        "features_v1": feature_sha, "labels_v1": labels_sha}}
            _write_json(meta_path, meta)
        files[str(meta_path)] = {"sha256": _sha(meta_path), "kind": "model_metadata"}

        # B3 remains the original in-house implementation and its P4a feature configuration.
        bx = np.column_stack([rows[name] for name in B.FEATURES])
        bday = rows["day"]
        bqual = rows["quality"]
        by = rows["y"]
        bmasks = {name: _partition(bday, name) & (bqual == 0) for name in BOUNDARIES}
        b3, info = B.fit_b3(bx[bmasks["train"]], by[bmasks["train"]],
                            bx[bmasks["selection"]], by[bmasks["selection"]],
                            bx[bmasks["calibration"]], by[bmasks["calibration"]])
        b3_thr = {str(k): v for k, v in B.coverage_thresholds(
            b3.predict_calibrated(bx[bmasks["calibration"]])[:, B.UP]).items()}
        b3_path = FINAL / f"b3_inhouse_{prefix}.json"
        b3_meta = {"model": "existing_inhouse_B3", "horizon": horizon,
                   "features": list(B.FEATURES), "mean": b3.mean.tolist(), "std": b3.std.tolist(),
                   "weights": b3.weights.tolist(), "selected_C": b3.c,
                   "temperature": b3.temperature, "selection_trials": info["c_selection_log_loss"],
                   "coverage_thresholds": b3_thr, "feature_definition_sha256": feature_hash,
                   "input_sha256": {"features_v1": feature_sha, "labels_v1": labels_sha}}
        _write_json(b3_path, b3_meta)
        files[str(b3_path)] = {"sha256": _sha(b3_path), "kind": "inhouse_b3_model"}

    manifest = {"version": "p5a_final_models_v1", "registered_protocol_sha256": EXPECTED_TRACK_A,
                "selected_candidate": selected_id, "feature_definition_sha256": feature_hash,
                "input_sha256": {"features_v1": feature_sha, "labels_v1": labels_sha},
                "training_windows": {name: {"start_day": start, "end_exclusive_day": end,
                                           "purged_end_exclusive_day": end - F.EMBARGO_DAYS}
                                    for name, (start, end) in BOUNDARIES.items()},
                "holdout_proof": proof, "files": files, "environment": versions,
                "holdout_access": "NONE; no prediction or metric generated"}
    manifest_path = FINAL / "final_models_manifest_v1.json"
    _write_json(manifest_path, manifest)
    manifest["manifest_sha256"] = _sha(manifest_path)
    outputs = {**{name: item["sha256"] for name, item in files.items()},
               str(manifest_path): _sha(manifest_path)}
    _append_registry({**started, "status": "RUN_COMPLETED",
                      "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                      "metrics": {"status": "PASS", "horizons": list(L.HORIZONS),
                                  "max_label_maturity_day": max(
                                      int(x["max_label_maturity_day"])
                                      for x in proof["horizons"].values()),
                                  "holdout_access": "NONE"},
                      "output_sha256": outputs})
    return manifest


if __name__ == "__main__":
    selected_candidate = json.loads((ART / "selection_v1.json").read_text("utf-8"))["selected_candidate"]
    print(json.dumps(fit_final(selected_candidate), sort_keys=True, ensure_ascii=False))
