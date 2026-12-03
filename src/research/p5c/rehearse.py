"""P5C-1 rehearsal command (development data only) and its verification evidence.

The command runs the exact shared evaluator on the 2025-06-02..2025-12-31 stand-in twice, requires
byte-identical outputs, replays P5B's BTC-TREND/TB1 from the original start with the same code path
and compares the overlap, and records access-log evidence. It has no option that selects HOLDOUT.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..economics import policies as PO
from ..economics.config import Config
from ..features import features_v1 as FV
from ..p5b import engine as E
from ..p5b import protocol as P
from . import constants as K
from . import evaluate as EV
from . import hb as HB
from .access import AccessLog, DataAccess, Mode, protected_read_trap
from .guard import authoritative_freeze
from .features import build_features

RUN_ID = f"p5c1-rehearsal-{K.FREEZE_VERSION}"
V = K.FREEZE_VERSION
LABEL = "REHEARSAL_NOT_EVIDENCE"


def registered_freeze() -> dict[str, str]:
    """The spec/manifest hashes registered before the rehearsal (T147); refuses on any mismatch."""
    cfg = authoritative_freeze(K.REGISTRY)
    if cfg is None:
        raise RuntimeError("spec and manifest hashes are not registered; freeze first")
    if P.sha256_file(K.SPEC_PATH) != cfg["spec_sha256"] or P.sha256_file(K.MANIFEST_PATH) != cfg["manifest_sha256"]:
        raise RuntimeError("spec or manifest differ from the registered hashes")
    return {"spec_sha256": cfg["spec_sha256"], "manifest_sha256": cfg["manifest_sha256"]}


def _sha_dir(out_dir: Path, names: list[str]) -> dict[str, str]:
    return {n: hashlib.sha256((out_dir / n).read_bytes()).hexdigest() for n in names}


def feature_equivalence() -> dict[str, Any]:
    access = DataAccess(Mode.REHEARSAL)
    win = EV.windows(Mode.REHEARSAL)
    with protected_read_trap(Mode.REHEARSAL):
        lab = access.read_labels(["day", "symbol", "reason"], K.HA["horizon"], win["first_day"], win["last_day"])
        feats = build_features(access, "HA_FEATURES", lab["day"], lab["symbol"], lab["reason"] == 0,
                               win["last_day"] + 1)
        stored = pq.read_table(K.FEATURES_DEV).to_pandas()
    base = pd.DataFrame({"day": lab["day"], "symbol": lab["symbol"].astype(str)})
    joined = base.merge(stored, on=["day", "symbol"], how="left", validate="one_to_one")
    worst, nan_ok = 0.0, True
    for name in FV.NAMES:
        a, b = feats[name], joined[name].to_numpy(np.float64)
        nan_ok &= bool(np.array_equal(np.isnan(a), np.isnan(b)))
        ok = ~np.isnan(a) & ~np.isnan(b)
        if ok.any():
            worst = max(worst, float(np.max(np.abs(a[ok] - b[ok]))))
    return {"rows": int(len(base)), "max_abs_difference": worst, "nan_masks_identical": nan_ok,
            "feature_order_identical": list(FV.NAMES) == [c for c in stored.columns if c in FV.NAMES],
            "atol": 1e-12, "pass": bool(nan_ok and worst <= 1e-12)}


def reference_reproduction() -> dict[str, Any]:
    """Full-origin replay (2022-07-01 start, 2,000 USDT) with the evaluator's own code path."""
    access = DataAccess(Mode.REHEARSAL, AccessLog())
    cfg = Config()
    with protected_read_trap(Mode.REHEARSAL):
        world = HB.load_world(access, cfg)
        runs = HB.run_pair(world)
        frozen_world = E.build_world(cfg)                 # frozen default loader (bars through 2026-01-01 00:00)
        frozen_trend = E.run_policy(frozen_world, PO.build_policy("BTC-TREND", cfg))
    saved_eq = pd.read_parquet("artifacts/p5b/daily_equity.parquet")
    saved_fills = pd.read_parquet("artifacts/p5b/fills.parquet")
    overlap_start = K.day_idx(K.REHEARSAL_START)
    out: dict[str, Any] = {"origin": "2022-07-01", "initial_capital": 2000, "overlap_start": K.REHEARSAL_START.isoformat(),
                           "atol_usdt": 1e-9, "runs": {}}
    ok = True
    for name in ("BTC-TREND", "TB1"):
        res = runs[name]
        mine = np.asarray(res.equity["b"], dtype=np.float64)
        ref = saved_eq[saved_eq.run == name].sort_values("day")
        diff = np.abs(mine - ref["equity"].to_numpy(np.float64))
        sl = np.asarray(res.days) >= overlap_start
        rep = E.replay_accounting(world, res, mondays_only=True)
        pos_diff = max(float(np.max(np.abs(rep["btc_share"] - ref["btc_share"].to_numpy(np.float64)))),
                       float(np.max(np.abs(rep["cash_share"] - ref["cash_share"].to_numpy(np.float64)))))
        fm = E.fills_frame(name, res)
        fr = saved_fills[saved_fills.run == name].reset_index(drop=True)
        cols = ["symbol", "side", "intended_slot", "actual_slot", "qty", "price", "fee", "cash_after", "holdings_after"]
        fills_equal = bool(len(fm) == len(fr) and fm[cols].astype(str).reset_index(drop=True)
                           .equals(fr[cols].astype(str)))
        passed = bool(float(diff[sl].max()) <= 1e-9 and float(diff.max()) <= 1e-9 and fills_equal and pos_diff <= 1e-9)
        ok &= passed
        out["runs"][name] = {"days_compared": int(len(diff)), "overlap_days": int(sl.sum()),
                             "max_abs_equity_diff_full": float(diff.max()),
                             "max_abs_equity_diff_overlap": float(diff[sl].max()),
                             "max_position_share_diff": pos_diff, "fills": int(len(fm)),
                             "fills_identical_to_saved": fills_equal, "pass": passed}
    cap_equal = bool(np.array_equal(runs["BTC-TREND"].equity["b"], frozen_trend.equity["b"])
                     and [(f.actual_slot, f.qty, f.price) for f in runs["BTC-TREND"].ledger.fills]
                     == [(f.actual_slot, f.qty, f.price) for f in frozen_trend.ledger.fills])
    out["explicit_bar_cap_vs_frozen_default_loader_identical"] = cap_equal
    out["pass"] = bool(ok and cap_equal)
    out["note"] = ("The fresh 2025-06-02 rehearsal portfolio starts at 2,000 USDT and is never compared in "
                   "absolute terms with the 2022-07-01 P5B portfolio; only this full-origin replay is.")
    return out


def previous_comparison(out_dir: Path, hashes: dict[str, str]) -> dict[str, Any]:
    """Byte comparison with the previous freeze's rehearsal outputs (gates run only in HOLDOUT mode)."""
    out: dict[str, Any] = {}
    for key in ("HA", "HB", "summary"):
        prev = out_dir / f"rehearsal_{key}_{K.PREVIOUS_FREEZE_VERSION}.json"
        now = hashes[f"rehearsal_{key}_{V}.json"]
        out[key] = {"previous_sha256": hashlib.sha256(prev.read_bytes()).hexdigest() if prev.exists() else None,
                    "current_sha256": now,
                    "identical": bool(prev.exists() and hashlib.sha256(prev.read_bytes()).hexdigest() == now)}
    out["all_identical"] = all(v["identical"] for v in out.values())
    out["explanation"] = ("the post-claim gates, the launcher and the durable writers exist only in HOLDOUT mode, so "
                          "they cannot change any rehearsal number; identical bytes are the expected result")
    return out


def run_rehearsal(out_dir: Path = K.OUT) -> dict[str, Any]:
    t0 = time.time()
    frozen = registered_freeze()
    P.append_registry({"run_id": RUN_ID, "status": "RUN_STARTED", "track": "P5C", "timestamp_utc": P.utc_now(),
                       "git_sha": P.git_sha(), "config": {"mode": "REHEARSAL", "evidence_label": LABEL,
                                                          "window": ["2025-06-02", "2025-12-31"], **frozen,
                                                          "protected_data_accessed": False}})
    first = EV.run_evaluation(Mode.REHEARSAL)
    hashes1 = EV.write_outputs(first, out_dir, "rehearsal")
    repeat_dir = Path(".tmp/p5c_rehearsal_repeat")
    shutil.rmtree(repeat_dir, ignore_errors=True)
    second = EV.run_evaluation(Mode.REHEARSAL)
    hashes2 = EV.write_outputs(second, repeat_dir, "rehearsal")
    identical = hashes1 == hashes2
    access_body = P.canonical_bytes({"label": LABEL, "mode": "REHEARSAL", "entries": first["access_log"]})
    (out_dir / f"rehearsal_access_log_{V}.json").write_bytes(access_body)
    classes = sorted({str(e.get("classification")) for e in first["access_log"]})
    hourly_max = max(int(e["last_slot"]) for e in first["access_log"] if e.get("kind") == "hourly" and "last_slot" in e)
    label_reads = [e for e in first["access_log"] if e.get("kind") == "labels"]
    feats = feature_equivalence()
    ref = reference_reproduction()
    verification = {
        "version": f"p5c_rehearsal_verification_{V}", "evidence_label": LABEL,
        "deterministic_repeat": {"identical": identical, "first": hashes1, "second": hashes2},
        "evidence_labels_present": all(first[k]["evidence_label"] == LABEL for k in ("H_A", "H_B", "summary")),
        "access": {"protected_value_reads": first["summary"]["access"]["protected_value_reads"],
                   "classifications_seen": classes, "trap_denials": first["summary"]["trap_denials"],
                   "reads": first["summary"]["access"]["reads"],
                   "max_hourly_bar_open_slot_requested": hourly_max,
                   "protected_first_slot": K.PROTECTED_FIRST_DAY * 24,
                   "label_reads": [{k: e[k] for k in ("path", "horizon", "first_day", "last_day")} for e in label_reads],
                   "access_log_sha256": hashlib.sha256(access_body).hexdigest()},
        "feature_builder_equivalence": feats, "benchmark_reproduction": ref,
        "tie_diagnostics": first["H_A"]["tie_diagnostics"],
        "comparison_with_previous_rehearsal": previous_comparison(out_dir, hashes1),
        "pass": bool(identical and feats["pass"] and ref["pass"]
                     and first["summary"]["access"]["protected_value_reads"] == 0 and classes == ["DEVELOPMENT"]),
        "seconds": round(time.time() - t0, 1)}
    vbody = P.canonical_bytes(verification)
    (out_dir / f"rehearsal_verification_{V}.json").write_bytes(vbody)
    P.append_registry({"run_id": RUN_ID, "status": "RUN_COMPLETED", "track": "P5C", "timestamp_utc": P.utc_now(),
                       "git_sha": P.git_sha(),
                       "metrics": {"evidence_label": LABEL, "pass": verification["pass"], "identical_repeat": identical,
                                   "protected_value_reads": verification["access"]["protected_value_reads"]},
                       "output_sha256": {**{f"artifacts/p5c/{k}": v for k, v in hashes1.items()},
                                         f"artifacts/p5c/rehearsal_verification_{V}.json": hashlib.sha256(vbody).hexdigest(),
                                         f"artifacts/p5c/rehearsal_access_log_{V}.json": verification["access"]["access_log_sha256"]}})
    return verification


if __name__ == "__main__":
    result = run_rehearsal()
    print(json.dumps({"pass": result["pass"], "identical": result["deterministic_repeat"]["identical"],
                      "seconds": result["seconds"]}))
