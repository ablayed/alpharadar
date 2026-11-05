"""Train and cache the registered Track A candidates on frozen P4a development folds."""
from __future__ import annotations

import hashlib
import inspect
import json
import csv
import subprocess
from datetime import date, datetime, UTC
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from scipy.optimize import minimize_scalar  # type: ignore[import-untyped]
from scipy.stats import spearmanr  # type: ignore[import-untyped]
from scipy.special import softmax  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from ..history.store import canonical_json
from ..targets import labels as L
from ..validation import folds as F
from ..validation import holdout as H
from ..features.features_v1 import FEATURE_HASH, NAMES
from . import baselines as B
from . import run as RUN
from .p5a_protocol import (EXPECTED_TRACK_A, candidate_family, enforce_candidate_budget,
                           environment_versions, verify_locked_environment, verify_track_a_protocol)

OUT = Path("artifacts/p5a")
ATTEMPT = "v3"
FEATURE_PATH = Path("data/research/features/features_v1.parquet")
FEATURE_MANIFEST = Path("data/research/features/features_v1_manifest.json")
LABEL_PATH = Path("data/research/labels/labels_v1.parquet")
FOLDS_PATH = Path("artifacts/p4a/folds_v1.json")
HOLDOUT_START = F.day_index(date(2026, 3, 1))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _append_registry(entry: dict[str, Any]) -> None:
    path = Path("artifacts/p5/experiment_registry_v1.jsonl")
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")


def _temperature(logits: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> float:
    if len(y) == 0:
        raise RuntimeError("temperature calibration has no complete calibration rows")
    def loss(t: float) -> float:
        lp = logits / t
        return float(-np.mean(np.log(np.maximum(softmax(lp, axis=1)[np.arange(len(y)), y], 1e-12))))
    result = minimize_scalar(loss, bounds=(0.25, 4.0), method="bounded",
                             options={"xatol": 1e-10, "maxiter": 1000})
    return float(np.clip(result.x, 0.25, 4.0))


def _logistic_complete_case_scores(model: LogisticRegression, scaler: StandardScaler,
                                  x: np.ndarray[Any, Any], complete: np.ndarray[Any, Any],
                                  class_to_col: dict[int, int]
                                  ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Score only complete rows; an empty complete-case fold is an empty score series."""
    selected = np.flatnonzero(complete)
    if len(selected) == 0:
        return selected, np.empty((0, 3), dtype=np.float64)
    raw = model.predict_proba(scaler.transform(x[selected]))
    return selected, raw[:, [class_to_col[i] for i in range(3)]]


def _coverage_thresholds_or_abstain(cal_scores: np.ndarray[Any, Any]
                                    ) -> tuple[dict[str, float | None], str]:
    """No complete calibration rows means no natural-policy calls for that fold."""
    if len(cal_scores) == 0:
        return {str(c): None for c in B.COVERAGES}, "NO_COMPLETE_CASE_CALIBRATION_ROWS"
    return {str(k): value for k, value in B.coverage_thresholds(cal_scores).items()}, "CALIBRATED"


def _schema() -> pa.Schema:
    return pa.schema([("candidate_id", pa.string()), ("horizon", pa.int16()),
                      ("universe_n", pa.int16()), ("day", pa.int64()),
                      ("symbol", pa.string()), ("fold", pa.int16()),
                      ("score_up", pa.float64()), ("p_down", pa.float64()),
                      ("p_sideways", pa.float64()), ("y", pa.int8()),
                      ("quality", pa.int8()), ("forecast_kind", pa.string())])


def _write_batch(writer: pq.ParquetWriter, candidate: str, h: int, n: int, day: np.ndarray[Any, Any],
                 symbol: np.ndarray[Any, Any], fold: int, score: np.ndarray[Any, Any],
                 y: np.ndarray[Any, Any] | None, quality: np.ndarray[Any, Any] | None,
                 kind: str, probabilities: np.ndarray[Any, Any]) -> int:
    if len(day) == 0:
        return 0
    table = pa.table({"candidate_id": [candidate] * len(day), "horizon": np.full(len(day), h, np.int16),
                      "universe_n": np.full(len(day), n, np.int16), "day": day.astype(np.int64),
                      "symbol": symbol.astype(str), "fold": np.full(len(day), fold, np.int16),
                      "score_up": score.astype(np.float64),
                      "p_down": probabilities[:, 0].astype(np.float64),
                      "p_sideways": probabilities[:, 1].astype(np.float64),
                      "y": pa.nulls(len(day), pa.int8()) if y is None else y.astype(np.int8),
                      "quality": pa.nulls(len(day), pa.int8()) if quality is None else quality.astype(np.int8),
                      "forecast_kind": [kind] * len(day)})
    writer.write_table(table.cast(_schema()))
    return len(day)


def _register_candidates(candidates: list[dict[str, Any]], hashes: dict[str, str]) -> None:
    registry = Path("artifacts/p5/experiment_registry_v1.jsonl")
    existing = [json.loads(line) for line in registry.read_text("utf-8").splitlines() if line.strip()]
    existing_ids = {row.get("run_id") for row in existing}
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                         capture_output=True, text=True).stdout.strip()
    implementation_hashes = {str(path): _sha(Path(path)) for path in (
        "src/research/evaluation/p5a_train.py", "src/research/evaluation/p5a_protocol.py",
        "src/research/evaluation/p5a_stats.py", "src/research/features/features_v1.py")}
    for item in candidates:
        candidate_id = item["candidate_id"]
        enforce_candidate_budget(candidate_id)
        run_id = f"p5a-candidate-{candidate_id}-{ATTEMPT}"
        if run_id in existing_ids:
            continue
        _append_registry({"run_id": run_id, "candidate_id": candidate_id,
                          "status": "RUN_STARTED", "primary_cell": True,
                          "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                          "git_sha": sha, "protocol_sha256": EXPECTED_TRACK_A,
                          "config": item["config"], "configuration": item["config"],
                          "features_v1_sha256": hashes["features_v1"],
                          "labels_v1_sha256": hashes["labels_v1"],
                          "folds_v1_sha256": hashes["folds_v1"],
                          "input_sha256": hashes, "implementation_sha256": implementation_hashes,
                          "versions": environment_versions(),
                          "interpreter_path": environment_versions()["python_executable"]})


def train_all() -> dict[str, Any]:
    verify_track_a_protocol()
    verify_locked_environment()
    if _sha(Path("artifacts/p5/track_a_protocol_v1.json")) != EXPECTED_TRACK_A:
        raise RuntimeError("Track A protocol hash mismatch")
    if not FEATURE_PATH.exists() or not FEATURE_MANIFEST.exists():
        raise RuntimeError("features_v1 and its manifest must be built before candidate training")
    feature_manifest = json.loads(FEATURE_MANIFEST.read_text("utf-8"))
    if feature_manifest["feature_definition_sha256"] != FEATURE_HASH:
        raise RuntimeError("feature definition hash differs from the registered list")
    labels_sha, feature_sha, folds_sha = (_sha(LABEL_PATH), _sha(FEATURE_PATH),
                                         str(json.loads(FOLDS_PATH.read_text("utf-8"))["folds_sha256"]))
    hashes = {"features_v1": feature_sha, "labels_v1": labels_sha, "folds_v1": folds_sha,
              "feature_definition": FEATURE_HASH, "feature_manifest": _sha(FEATURE_MANIFEST)}
    candidates = candidate_family()
    _register_candidates(candidates, hashes)
    labels = L.load_labels(LABEL_PATH)
    H.assert_development_only(labels["day"])
    folds = RUN.load_folds()
    ftable = pq.read_table(FEATURE_PATH, columns=["day", "symbol", *NAMES])
    fdf = ftable.to_pandas()
    if fdf.day.max() >= HOLDOUT_START:
        raise RuntimeError("feature table reaches the protected holdout")
    outdir = OUT / "predictions"
    outdir.mkdir(parents=True, exist_ok=True)
    thresholds: dict[str, dict[str, Any]] = {x["candidate_id"]: {} for x in candidates}
    row_counts: dict[str, int] = {x["candidate_id"]: 0 for x in candidates}
    shap_by_candidate: dict[str, dict[int, np.ndarray[Any, Any]]] = {
        x["candidate_id"]: {} for x in candidates}
    writers: dict[str, pq.ParquetWriter] = {}
    for item in candidates:
        cid = item["candidate_id"]
        path = outdir / f"{cid}.parquet"
        writers[cid] = pq.ParquetWriter(path, _schema(), compression="zstd", version="2.6")
    deterministic_checked = False

    # The joined labels are only development targets; no evaluation-quality field enters X.
    for h in L.HORIZONS:
        for n in (50, 100):
            rows = RUN.rows_for(labels, h, n, "class_primary")
            rframe = pd.DataFrame({"day": rows["day"], "symbol": rows["symbol"].astype(str),
                                   "y": rows["y"], "quality": rows["quality"]})
            frame = rframe.merge(fdf, on=["day", "symbol"], how="left", validate="one_to_one")
            x_all = frame.loc[:, list(NAMES)].to_numpy(dtype=np.float64)
            if np.isinf(x_all).any():
                raise RuntimeError("features_v1 contains infinite values")
            days = frame.day.to_numpy(np.int64)
            symbols = frame.symbol.to_numpy(dtype=object)
            y = frame.y.to_numpy(np.int64)
            quality = frame.quality.to_numpy(np.int8)
            feature_complete = np.isfinite(x_all).all(axis=1)
            for fold in folds:
                part = {p.name: F.purge(days, p) for p in fold.partitions}
                train = part["train"] & (quality == 0)
                selection = part["selection"] & (quality == 0)
                calibration = part["calibration"] & (quality == 0)
                test = part["test"]
                if min(int(train.sum()), int(selection.sum()), int(calibration.sum()), int(test.sum())) < 50:
                    raise RuntimeError(f"fold {fold.index} has insufficient rows at h={h}, N={n}")
                # Candidate configurations with shared LightGBM parameters fit once for raw/temp.
                cfg_groups: dict[str, list[dict[str, Any]]] = {}
                for item in candidates:
                    cfg = item["config"]
                    if cfg["family"] == "lightgbm":
                        base = {k: v for k, v in cfg.items() if k != "calibration"}
                        key = json.dumps(base, sort_keys=True)
                    else:
                        key = item["candidate_id"]
                    cfg_groups.setdefault(key, []).append(item)
                for group in cfg_groups.values():
                    config = group[0]["config"]
                    if config["family"] == "lightgbm":
                        params = {k: v for k, v in config.items()
                                  if k not in {"family", "calibration", "num_class"}}
                        params.update(objective="multiclass", num_class=3, metric="multi_logloss",
                                      verbosity=-1)
                        dtrain = lgb.Dataset(x_all[train], label=y[train], feature_name=list(NAMES))
                        dsel = lgb.Dataset(x_all[selection], label=y[selection], reference=dtrain)
                        booster = lgb.train(params, dtrain, num_boost_round=2000,
                                            valid_sets=[dsel], valid_names=["selection"],
                                            callbacks=[lgb.early_stopping(100, verbose=False),
                                                       lgb.log_evaluation(0)])
                        best_iter = int(booster.best_iteration or 2000)
                        cal_logits = np.asarray(booster.predict(x_all[calibration], raw_score=True,
                                                              num_iteration=best_iter))
                        cal_prob = softmax(cal_logits, axis=1)
                        temp = _temperature(cal_logits, y[calibration]) if any(
                            x["config"]["calibration"] == "temperature" for x in group) else 1.0
                        test_logits = np.asarray(booster.predict(x_all[test], raw_score=True,
                                                                 num_iteration=best_iter))
                        if h == 14 and n == 100:
                            shap_rows = test & (quality == 0)
                            if np.any(shap_rows):
                                contrib = np.asarray(booster.predict(
                                    x_all[shap_rows], pred_contrib=True, num_iteration=best_iter),
                                    dtype=np.float64)
                                expected = 3 * (len(NAMES) + 1)
                                if contrib.ndim != 2 or contrib.shape[1] != expected:
                                    raise RuntimeError(f"unexpected LightGBM SHAP shape: {contrib.shape}")
                                shap_class_up = contrib.reshape(len(contrib), 3, len(NAMES) + 1)[:, B.UP, :-1]
                                mean_abs = np.mean(np.abs(shap_class_up), axis=0)
                                for member in group:
                                    shap_by_candidate[member["candidate_id"]][fold.index] = mean_abs.copy()
                        test_raw_prob = softmax(test_logits, axis=1)
                        test_temp_prob = softmax(test_logits / temp, axis=1)
                        test_raw = test_raw_prob[:, B.UP]
                        test_temp = test_temp_prob[:, B.UP]
                        if not deterministic_checked and h == 14 and n == 100:
                            booster2 = lgb.train(params, dtrain, num_boost_round=2000,
                                                 valid_sets=[dsel], valid_names=["selection"],
                                                 callbacks=[lgb.early_stopping(100, verbose=False),
                                                            lgb.log_evaluation(0)])
                            repeat = softmax(np.asarray(booster2.predict(
                                x_all[test], raw_score=True, num_iteration=int(booster2.best_iteration or 2000)),
                                dtype=np.float64), axis=1)[:, B.UP]
                            if not np.array_equal(test_raw, repeat):
                                raise RuntimeError("fixed LightGBM fit produced different predictions on repeat")
                            deterministic_checked = True
                        cal_raw = cal_prob[:, B.UP]
                        cal_temp = softmax(cal_logits / temp, axis=1)[:, B.UP]
                        forecast_frame = fdf
                        tpart = fold.part("test")
                        fm = (forecast_frame.day.to_numpy(np.int64) >= tpart.start) & \
                             (forecast_frame.day.to_numpy(np.int64) < tpart.end) & \
                             (forecast_frame.day.to_numpy(np.int64) < HOLDOUT_START)
                        xf = forecast_frame.loc[fm, list(NAMES)].to_numpy(dtype=np.float64)
                        if np.isinf(xf).any():
                            raise RuntimeError("full-calendar features contain infinity")
                        fday = forecast_frame.loc[fm, "day"].to_numpy(np.int64)
                        fsym = forecast_frame.loc[fm, "symbol"].to_numpy(dtype=object)
                        f_logits = np.asarray(booster.predict(xf, raw_score=True,
                                                             num_iteration=best_iter))
                        f_raw_prob = softmax(f_logits, axis=1)
                        f_temp_prob = softmax(f_logits / temp, axis=1)
                        f_all = f_raw_prob[:, B.UP]
                        f_temp = f_temp_prob[:, B.UP]
                        for item in group:
                            cid = item["candidate_id"]
                            calibrated = item["config"]["calibration"] == "temperature"
                            ct = cal_temp if calibrated else cal_raw
                            tt = test_temp if calibrated else test_raw
                            ft = f_temp if calibrated else f_all
                            tprob = test_temp_prob if calibrated else test_raw_prob
                            fprob = f_temp_prob if calibrated else f_raw_prob
                            threshold = B.coverage_thresholds(ct)
                            thresholds[cid][f"h{h}/N{n}/fold{fold.index}"] = {
                                "thresholds": {str(k): v for k, v in threshold.items()},
                                "best_iteration": best_iter, "temperature": temp if calibrated else 1.0,
                                "calibration_rows": int(len(calibration)), "complete_case_share": 1.0}
                            row_counts[cid] += _write_batch(writers[cid], cid, h, n, days[test],
                                symbols[test], fold.index, tt, y[test], quality[test], "P4A_PURGED_TEST",
                                tprob)
                            if h == 14 and n == 100:
                                row_counts[cid] += _write_batch(writers[cid], cid, h, n, fday, fsym,
                                    fold.index, ft, None, None, "P4B_FULL_TEST_CALENDAR", fprob)
                    else:
                        complete_train = train & feature_complete
                        complete_cal = calibration & feature_complete
                        scaler = StandardScaler().fit(x_all[complete_train])
                        xtr = scaler.transform(x_all[complete_train])
                        logistic_params: dict[str, Any] = {"C": float(config["C"]), "solver": "lbfgs",
                                                           "penalty": "l2", "max_iter": 5000}
                        # New sklearn releases default lbfgs to multinomial and remove the old
                        # multi_class parameter; older locked interfaces still accept it.
                        if "multi_class" in inspect.signature(LogisticRegression).parameters:
                            logistic_params["multi_class"] = "multinomial"
                        model = LogisticRegression(**logistic_params)
                        model.fit(xtr, y[complete_train])
                        class_to_col = {int(c): i for i, c in enumerate(model.classes_)}
                        if set(class_to_col) != {0, 1, 2}:
                            raise RuntimeError("logistic training did not contain all three classes")
                        if np.any(complete_cal):
                            cal_proba = model.predict_proba(scaler.transform(x_all[complete_cal]))
                            cal_up = cal_proba[:, class_to_col[B.UP]]
                        else:
                            cal_up = np.empty(0, dtype=np.float64)
                        test_complete = test & feature_complete
                        test_idx, test_prob = _logistic_complete_case_scores(
                            model, scaler, x_all, test_complete, class_to_col)
                        test_up = test_prob[:, B.UP]
                        ff = fdf
                        tpart = fold.part("test")
                        fm = (ff.day.to_numpy(np.int64) >= tpart.start) & \
                             (ff.day.to_numpy(np.int64) < tpart.end) & \
                             (ff.day.to_numpy(np.int64) < HOLDOUT_START)
                        xf = ff.loc[fm, list(NAMES)].to_numpy(dtype=np.float64)
                        fcomp = np.isfinite(xf).all(axis=1)
                        fday = ff.loc[fm, "day"].to_numpy(np.int64)[fcomp]
                        fsym = ff.loc[fm, "symbol"].to_numpy(dtype=object)[fcomp]
                        _, fprob = _logistic_complete_case_scores(
                            model, scaler, xf, fcomp, class_to_col)
                        fup = fprob[:, B.UP]
                        if h == 14 and n == 100:
                            shap_rows = test_complete & (quality == 0)
                            if np.any(shap_rows):
                                x_shap = x_all[shap_rows]
                                scaled_shap = scaler.transform(x_shap)
                                up_col = class_to_col[B.UP]
                                shap_by_candidate[group[0]["candidate_id"]][fold.index] = np.mean(
                                    np.abs(scaled_shap * model.coef_[up_col][None, :]), axis=0)
                        logistic_thresholds, threshold_status = _coverage_thresholds_or_abstain(cal_up)
                        cid = group[0]["candidate_id"]
                        thresholds[cid][f"h{h}/N{n}/fold{fold.index}"] = {
                            "thresholds": logistic_thresholds, "threshold_status": threshold_status,
                            "temperature": 1.0,
                            "best_iteration": None, "calibration_rows": int(len(complete_cal)),
                            "complete_case_share": float(len(complete_cal) / max(int(calibration.sum()), 1))}
                        row_counts[cid] += _write_batch(writers[cid], cid, h, n,
                            days[test_idx], symbols[test_idx], fold.index, test_up,
                            y[test_idx], quality[test_idx], "P4A_PURGED_TEST", test_prob)
                        if h == 14 and n == 100:
                            row_counts[cid] += _write_batch(writers[cid], cid, h, n, fday, fsym,
                                fold.index, fup, None, None, "P4B_FULL_TEST_CALENDAR", fprob)
        print(f"trained horizon={h} N={n} fold={fold.index}", flush=True)
    for writer in writers.values():
        writer.close()
    # Candidate sidecars make the threshold and iteration cache explicit and hashed.
    manifests: dict[str, Any] = {}
    for item in candidates:
        cid = item["candidate_id"]
        pred_path = outdir / f"{cid}.parquet"
        threshold_path = OUT / "thresholds" / f"{cid}.json"
        threshold_path.parent.mkdir(parents=True, exist_ok=True)
        body = {"candidate_id": cid, "config": item["config"], "feature_definition_sha256": FEATURE_HASH,
                "thresholds": thresholds[cid], "prediction_sha256": _sha(pred_path),
                "rows": row_counts[cid], "inputs": hashes}
        body["prediction_cache_keys"] = {
            key: hashlib.sha256(canonical_json({"candidate_id": cid, "cell": key,
                                                "input_sha256": hashes})).hexdigest()
            for key in thresholds[cid]}
        with threshold_path.open("wb") as f:
            f.write(canonical_json(body))
        manifests[cid] = {"prediction": _sha(pred_path), "thresholds": _sha(threshold_path),
                          "rows": row_counts[cid]}
    shap_rows_out = []
    shap_stability = []
    for item in candidates:
        cid = item["candidate_id"]
        fold_importance = shap_by_candidate[cid]
        ranked = []
        for fold_id, values in sorted(fold_importance.items()):
            order = np.argsort(-values, kind="stable")
            ranks = np.empty(len(values), dtype=np.int64)
            ranks[order] = np.arange(1, len(values) + 1)
            ranked.append(ranks)
            for name, value, rank in zip(NAMES, values, ranks, strict=True):
                shap_rows_out.append({"candidate_id": cid, "fold": fold_id, "feature": name,
                                      "mean_abs_shap": float(value), "rank": int(rank),
                                      "output_scale": "class_UP_raw_score"})
        correlations = [float(spearmanr(a, b).statistic) for i, a in enumerate(ranked)
                        for b in ranked[i + 1:]]
        shap_stability.append({"candidate_id": cid, "folds": len(ranked),
                               "mean_pairwise_spearman_rank": float(np.mean(correlations))
                               if correlations else None})
    shap_path = OUT / "shap_importance_by_fold.csv"
    with shap_path.open("w", encoding="utf-8", newline="\n") as f:
        fields = ["candidate_id", "fold", "feature", "mean_abs_shap", "rank", "output_scale"]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(shap_rows_out)
    stability_path = OUT / "shap_rank_stability.csv"
    with stability_path.open("w", encoding="utf-8", newline="\n") as f:
        fields = ["candidate_id", "folds", "mean_pairwise_spearman_rank"]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(shap_stability)
    if not deterministic_checked:
        raise RuntimeError("determinism repeat check was not executed")
    return {"candidates": candidates, "hashes": hashes, "candidate_outputs": manifests,
            "shap_importance_sha256": _sha(shap_path), "shap_rank_stability_sha256": _sha(stability_path),
            "determinism_repeat_passed": deterministic_checked}


if __name__ == "__main__":
    print(json.dumps(train_all(), sort_keys=True, ensure_ascii=False))
