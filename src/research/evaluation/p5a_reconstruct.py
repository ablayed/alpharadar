"""Reconstruct frozen P4a B3 predictions through the original evaluation code paths."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..economics import signals as SG
from ..economics.config import Config
from ..history.store import canonical_json
from ..targets import labels as L
from ..validation import holdout as H
from . import run as RUN
from .p5a_protocol import EXPECTED_TRACK_A, REGISTRY, verify_sources

ART = Path("artifacts/p5a")
P4A = Path("artifacts/p4a")
LABELS = Path("data/research/labels/labels_v1.parquet")
BASELINE = P4A / "baseline_metrics.json"
TOL_ATOL = 1e-12
TOL_RTOL = 1e-10


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _versions() -> dict[str, str]:
    return {name: importlib.metadata.version(package) for name, package in {
        "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow",
        "scikit_learn": "scikit-learn", "lightgbm": "lightgbm", "scipy": "scipy",
        "mypy": "mypy",
    }.items()} | {"python_executable": sys.executable}


def _append(entry: dict[str, Any]) -> None:
    with REGISTRY.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")


def _registry_status(run_id: str, status: str, *, config: dict[str, Any], metrics: dict[str, Any],
                     outputs: dict[str, str] | None = None) -> None:
    existing = [json.loads(line) for line in REGISTRY.read_text("utf-8").splitlines() if line.strip()]
    if any(e.get("run_id") == run_id and e.get("status") == status for e in existing):
        return
    entry: dict[str, Any] = {
        "run_id": run_id, "status": status,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                                  capture_output=True, text=True).stdout.strip(),
        "protocol_sha256": EXPECTED_TRACK_A, "config": config, "versions": _versions(),
        "metrics": metrics,
    }
    if outputs is not None:
        entry["output_sha256"] = outputs
    _append(entry)


def _compare(expected: Any, actual: Any, path: str, out: list[dict[str, Any]]) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            out.append({"path": path, "kind": "KEYS", "expected": str(sorted(expected)),
                        "actual": str(sorted(actual) if isinstance(actual, dict) else type(actual)),
                        "pass": False})
            return
        for key in expected:
            _compare(expected[key], actual[key], f"{path}.{key}" if path else key, out)
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            out.append({"path": path, "kind": "LENGTH", "expected": len(expected),
                        "actual": len(actual) if isinstance(actual, list) else None, "pass": False})
            return
        for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
            _compare(a, b, f"{path}[{i}]", out)
        return
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        passed = type(expected) is type(actual) and expected == actual
        out.append({"path": path, "kind": "EXACT", "expected": expected, "actual": actual,
                    "abs_diff": 0 if passed else None, "rel_diff": 0 if passed else None,
                    "pass": passed})
        return
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        adiff: float | int | None
        rdiff: float | None
        if isinstance(expected, int) and not isinstance(expected, bool):
            passed = isinstance(actual, int) and not isinstance(actual, bool) and expected == actual
            adiff = abs(actual - expected) if isinstance(actual, int) else None
            rdiff = 0.0 if passed else None
            kind = "EXACT_COUNT"
        else:
            if isinstance(actual, (int, float)) and not isinstance(actual, bool):
                expected_value = float(expected)
                actual_value = float(actual)
                float_adiff = abs(actual_value - expected_value)
                adiff = float_adiff
                rdiff = float_adiff / abs(expected_value) if expected_value != 0 else float_adiff
                passed = math.isfinite(float_adiff) and float_adiff <= TOL_ATOL + TOL_RTOL * abs(expected_value)
            else:
                adiff, rdiff, passed = None, None, False
            kind = "FLOAT_TOLERANCE"
        out.append({"path": path, "kind": kind, "expected": expected, "actual": actual,
                    "abs_diff": adiff, "rel_diff": rdiff, "pass": passed})
        return
    passed = expected == actual
    out.append({"path": path, "kind": "OTHER", "expected": str(expected), "actual": str(actual),
                "pass": passed})


def _rows_to_table(rows: list[dict[str, Any]]) -> pa.Table:
    columns: dict[str, list[Any]] = {
        "variant": [], "horizon": [], "universe_n": [], "day": [], "symbol": [], "fold": [],
        "y": [], "quality": [], "r": [],
        "p3raw_down": [], "p3raw_sideways": [], "p3raw_up": [],
        "p3cal_down": [], "p3cal_sideways": [], "p3cal_up": [],
        "forecast_kind": [], "purge_tail": [],
    }
    for row in rows:
        for name in columns:
            columns[name].append(row.get(name))
    return pa.Table.from_pydict(columns)


def _reconstruct_once(d: dict[str, np.ndarray[Any, Any]], folds: list[Any], frozen: dict[str, Any],
                      pred_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    comparisons: list[dict[str, Any]] = []
    reconstructed: dict[str, Any] = {"evaluation": "evaluation_v1", "cells": {}}
    row_count = 0
    with pq.ParquetWriter(pred_path, pa.schema([
        ("variant", pa.string()), ("horizon", pa.int64()), ("universe_n", pa.int64()),
        ("day", pa.int64()), ("symbol", pa.string()), ("fold", pa.int64()),
        ("y", pa.int64()), ("quality", pa.int64()), ("r", pa.float64()),
        ("p3raw_down", pa.float64()), ("p3raw_sideways", pa.float64()), ("p3raw_up", pa.float64()),
        ("p3cal_down", pa.float64()), ("p3cal_sideways", pa.float64()), ("p3cal_up", pa.float64()),
        ("forecast_kind", pa.string()), ("purge_tail", pa.bool_()),
    ]), compression="zstd", version="2.6") as parquet_writer:
        for variant, cls in (("primary", "class_primary"), ("secondary", "class_secondary")):
            for h in L.HORIZONS:
                for n in ((50, 100) if variant == "primary" else (100,)):
                    cell_name = f"{variant}/h{h}/N{n}"
                    rows = RUN.rows_for(d, h, n, cls)
                    forecast_rows = None
                    is_economic_cell = variant == "primary" and h == 14 and n == 100
                    if is_economic_cell:
                        cfg = Config()
                        forecast_rows = SG.forecast_rows(d, cfg.last_day)
                        H.assert_development_only(forecast_rows["day"])
                    fit = RUN.fit_and_predict(rows, folds, predict_rows=forecast_rows)
                    rng = np.random.default_rng(RUN.SEEDS["bootstrap"] + 1000 * h + n
                                                + (0 if variant == "primary" else 7))
                    actual = RUN.evaluate_cell(rows, fit, h, n, rng, variant == "primary")
                    reconstructed["cells"][cell_name] = actual
                    _compare(frozen["cells"][cell_name], actual, cell_name, comparisons)
                    cat = fit["pooled"]
                    chunk: list[dict[str, Any]] = []
                    if cat is not None:
                        for j, ix in enumerate(cat["idx"]):
                            chunk.append({
                            "variant": variant, "horizon": h, "universe_n": n,
                            "day": int(rows["day"][ix]), "symbol": str(rows["symbol"][ix]),
                            "fold": int(cat["fold"][j]), "y": int(rows["y"][ix]),
                            "quality": int(rows["quality"][ix]), "r": float(rows["r"][ix]),
                            "p3raw_down": float(cat["p3raw"][j, 0]),
                            "p3raw_sideways": float(cat["p3raw"][j, 1]),
                            "p3raw_up": float(cat["p3raw"][j, 2]),
                            "p3cal_down": float(cat["p3cal"][j, 0]),
                            "p3cal_sideways": float(cat["p3cal"][j, 1]),
                            "p3cal_up": float(cat["p3cal"][j, 2]),
                            "forecast_kind": "P4A_PURGED_TEST", "purge_tail": False,
                            })
                    if is_economic_cell:
                        fc = fit["forecast"]
                        if fc is None:
                            raise RuntimeError("P4b forecast path returned no full-test-calendar scores")
                        if forecast_rows is None:
                            raise RuntimeError("P4b full-calendar input rows were not prepared")
                        consistency = SG._consistency(rows, fit, forecast_rows, fc)
                        if consistency["max_abs_difference"] > 1e-12:
                            raise RuntimeError(f"P4a/P4b out-of-sample scores diverge: {consistency}")
                        day0 = int(forecast_rows["day"].min())
                        day1 = int(forecast_rows["day"].max())
                        for j, ix in enumerate(fc["idx"]):
                            dd = int(forecast_rows["day"][ix])
                            fold = int(fc["fold"][j])
                            fobj = next(f for f in folds if f.index == fold)
                            test = fobj.part("test")
                            if dd < test.start or dd >= test.end:
                                raise RuntimeError("P4b forecast escaped its fold's test calendar")
                            label_tail = dd >= test.kept_end
                            chunk.append({
                            "variant": "p4b_full_calendar", "horizon": 14, "universe_n": 100,
                            "day": dd, "symbol": str(forecast_rows["symbol"][ix]), "fold": fold,
                            "y": None, "quality": None, "r": None,
                            "p3raw_down": None, "p3raw_sideways": None,
                            "p3raw_up": float(fc["p3raw"][j]),
                            "p3cal_down": None, "p3cal_sideways": None,
                            "p3cal_up": float(fc["p3cal"][j]),
                            "forecast_kind": "P4B_FULL_TEST_CALENDAR", "purge_tail": label_tail,
                            })
                        reconstructed["p4b_calendar"] = {
                            "rows": int(len(fc["idx"])), "first_day": day0, "last_day": day1,
                            "consistency": consistency,
                        }
                    if chunk:
                        parquet_writer.write_table(_rows_to_table(chunk))
                        row_count += len(chunk)
    # Compare independently after all cells have been reconstructed.
    comparisons = []
    for key, actual in reconstructed["cells"].items():
        _compare(frozen["cells"][key], actual, key, comparisons)
    return comparisons, reconstructed, row_count


def run() -> dict[str, Any]:
    source_hashes = verify_sources()
    labels_sha = _sha(LABELS)
    baseline_sha = _sha(BASELINE)
    folds_path = P4A / "folds_v1.json"
    folds_json = json.loads(folds_path.read_text("utf-8"))
    folds_sha = str(folds_json["folds_sha256"])
    run_id = "p5a-b3-reconstruction-v1"
    config = {
        "run_id": run_id, "track": "A", "purpose": "R5_PRETRAINING",
        "method_commit": "44a3aadeb01984c2295b688c15bcda9bc2dc4e1e",
        "p4b_signal_commit": "3ab4c7fde24a024b0b85fd2ef3a6f07a466cc895",
        "track_a_protocol_sha256": EXPECTED_TRACK_A,
        "labels_v1_sha256": labels_sha, "folds_v1_sha256": folds_sha,
        "baseline_metrics_sha256": baseline_sha, "source_hashes": source_hashes,
        "planned_outputs": [
            "artifacts/p5a/b3_reconstruction_v1.parquet",
            "artifacts/p5a/b3_reconstruction_v1_manifest.json",
            "artifacts/p5a/b3_reconstruction_metrics_diff.csv",
        ],
    }
    _registry_status(run_id, "RUN_STARTED", config=config, metrics={"stage": "started"})
    try:
        labels = L.load_labels(LABELS)
        H.assert_development_only(labels["day"])
        folds = RUN.load_folds()
        frozen = json.loads(BASELINE.read_text("utf-8"))
        tmp1 = Path(".tmp/p5a_b3_reconstruction_1.parquet")
        tmp2 = Path(".tmp/p5a_b3_reconstruction_2.parquet")
        tmp1.parent.mkdir(parents=True, exist_ok=True)
        first_cmp, first_metrics, first_rows = _reconstruct_once(labels, folds, frozen, tmp1)
        second_cmp, second_metrics, second_rows = _reconstruct_once(labels, folds, frozen, tmp2)
        if first_metrics != second_metrics:
            raise RuntimeError("two B3 reconstructions produced different metric records")
        if first_rows != second_rows or _sha(tmp1) != _sha(tmp2):
            raise RuntimeError("two B3 reconstructions produced different prediction arrays or hashes")
        if any(not row["pass"] for row in first_cmp):
            failed = [row for row in first_cmp if not row["pass"]]
            raise RuntimeError(f"R5 frozen-metric reconstruction failed ({len(failed)} differences): {failed[:8]}")
        ART.mkdir(parents=True, exist_ok=True)
        pred_path = ART / "b3_reconstruction_v1.parquet"
        shutil.copyfile(tmp1, pred_path)
        pred_hash = _sha(pred_path)
        diff_path = ART / "b3_reconstruction_metrics_diff.csv"
        with diff_path.open("w", encoding="utf-8", newline="\n") as f:
            fields = ["path", "kind", "expected", "actual", "abs_diff", "rel_diff", "pass"]
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for row in first_cmp:
                writer.writerow({k: row.get(k) for k in fields})
        manifest = {
            "version": "b3_reconstruction_v1", "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "method_commit": config["method_commit"], "p4b_signal_commit": config["p4b_signal_commit"],
            "registered_git_sha": config["method_commit"], "p4a_registry_git_sha_limitation":
                "P4a registry SHA 33c6f27 was the parent before uncommitted P4a source was committed at 44a3aad.",
            "source_hashes": source_hashes, "labels_v1_sha256": labels_sha,
            "folds_v1_sha256": folds_sha, "baseline_metrics_sha256": baseline_sha,
            "track_a_protocol_sha256": EXPECTED_TRACK_A, "prediction_sha256": pred_hash,
            "prediction_rows": first_rows, "aggregate_metric_fields_compared": len(first_cmp),
            "numeric_tolerance": {"atol": TOL_ATOL, "rtol": TOL_RTOL},
            "exact_fields": ["counts", "eligible populations", "fold membership", "categorical classifications"],
            "two_reconstructions_equal": True, "p4a_metrics_all_within_tolerance": True,
            "p4b_full_calendar_check": first_metrics.get("p4b_calendar"),
            "environment": _versions(),
        }
        manifest_path = ART / "b3_reconstruction_v1_manifest.json"
        manifest_body = canonical_json(manifest)
        with manifest_path.open("wb") as f:
            f.write(manifest_body)
        outputs = {str(p): _sha(p) for p in (pred_path, diff_path, manifest_path)}
        metrics = {"status": "PASS", "reconstruction_runs": 2, "prediction_rows": first_rows,
                   "metric_fields": len(first_cmp), "max_absolute_metric_difference":
                   max((float(row.get("abs_diff") or 0.0) for row in first_cmp), default=0.0),
                   "prediction_sha256": pred_hash, "p4b_consistency": first_metrics.get("p4b_calendar")}
        _registry_status(run_id, "RUN_COMPLETED", config=config, metrics=metrics, outputs=outputs)
        return {"metrics": metrics, "outputs": outputs}
    except Exception as exc:
        _registry_status(run_id, "RUN_COMPLETED", config=config,
                         metrics={"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, ensure_ascii=False))
