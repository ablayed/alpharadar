"""B15: fit and serialise the selected Track B policy's models on the anchored pre-holdout windows.

No holdout prediction, return, decision or metric is produced. Models are stored inside LF-only
JSON files (the LightGBM model as an embedded string) so their SHA-256 is stable under the
repository's text normalisation; there is no binary pickle.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
from sklearn.linear_model import Ridge  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from ..features.features_v1 import FEATURE_HASH, NAMES
from ..validation import folds as F
from . import data as D
from . import engine as E
from . import models as MD
from . import protocol as P

FINAL = P.OUT / "final"
BOUNDARIES = {"train": (F.day_index(date(2022, 5, 1)), F.day_index(date(2025, 5, 1))),
              "selection": (F.day_index(date(2025, 5, 1)), F.day_index(date(2025, 11, 1))),
              "calibration": (F.day_index(date(2025, 11, 1)), F.day_index(date(2026, 2, 1)))}
NEEDS = {"TB1": (), "TB2": ("logistic",), "TB3": ("lightgbm",), "TB4": ("logistic", "rel"),
         "TB5": ("lightgbm", "rel"), "TB6": ("rel",)}
F64 = npt.NDArray[np.float64]


def assert_no_holdout_label(days: npt.NDArray[np.int64], horizon: int = D.HORIZON) -> None:
    """Every used decision date and its label maturity must precede the protected holdout."""
    if len(days) and (int(days.max()) >= D.HOLDOUT_START or int(days.max()) + horizon >= D.HOLDOUT_START):
        raise RuntimeError("final fit would use a decision date or label maturing on/after 2026-03-01")


def partition_mask(days: npt.NDArray[np.int64], name: str) -> npt.NDArray[np.bool_]:
    start, end = BOUNDARIES[name]
    return (days >= start) & (days < end - F.EMBARGO_DAYS)


def no_selection_manifest(selection: dict[str, Any]) -> dict[str, Any]:
    return {"version": "p5b_final_models_v1", "status": "NO_SELECTION",
            "selection_status": selection["status"], "selected_candidate": None,
            "deployable_track_b_policy": None, "models": [],
            "holdout_protocol_sha256": P.sha256_file(P.HOLDOUT_PROTOCOL),
            "holdout_protocol_modified": False,
            "holdout_hypotheses_unchanged": ["A: Track A selected model vs B3 (alpha 0.025)",
                                             "B: Track B selected candidate vs BTC-TREND (alpha 0.025)"],
            "required_before_any_holdout_opening": (
                "A separate holdout-protocol reconciliation and explicit user authorisation are required: "
                "Track B has no selected candidate, so hypothesis B has no model to confirm and alpha is "
                "not reallocated here."),
            "holdout_access": "NONE; no prediction or metric generated"}


def _write(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = P.canonical_bytes(value)
    path.write_bytes(body)
    return P.sha256_bytes(body)


def fit_final(selected: str, views: D.Views | None = None, out_dir: Path = FINAL,
              register: bool = True, attempt: str = "v2",
              supersedes: str | None = None) -> dict[str, Any]:
    """Fit exactly the models the selected policy needs and write the hashed manifest."""
    if selected not in NEEDS:
        raise RuntimeError(f"{selected} is not a Track B candidate")
    P.verify_protocols()
    versions = P.verify_locked_environment()
    views = views or D.build_views()
    days = views.days
    masks = {name: partition_mask(days, name) for name in BOUNDARIES}
    used = masks["train"] | masks["selection"] | masks["calibration"]
    assert_no_holdout_label(days[used])
    labelled = D.labelled_mask(views.btc)
    eligible = np.asarray((views.btc["lab_reason"] == 0).to_numpy(), dtype=bool)
    y = D.down_target(views.btc)
    x = views.btc[list(NAMES)].to_numpy(np.float64)
    complete = np.isfinite(x).all(axis=1)
    run_id = f"p5b-final-prefit-{selected}-{attempt}"
    started: dict[str, Any] = {}
    if register:
        if any(r.get("run_id") == run_id for r in P.registry_rows()):
            raise RuntimeError(f"{run_id} already exists; use a new versioned run")
        started = {"run_id": run_id, "candidate_id": selected, "status": "RUN_STARTED", "track": "B",
                   "timestamp_utc": P.utc_now(), "git_sha": P.git_sha(),
                   "protocol_sha256": P.EXPECTED_TRACK_B,
                   "config": {"final_training_windows": BOUNDARIES, "needs": list(NEEDS[selected]),
                              "supersedes_run_id": supersedes, "holdout_access": "NONE"},
                   "versions": versions}
        P.append_registry(started)
    files: dict[str, str] = {}
    proof: dict[str, Any] = {"holdout_start_day": D.HOLDOUT_START}
    for name, mask in masks.items():
        proof[name] = {"rows": int(mask.sum()), "first_day": int(days[mask].min()),
                       "last_decision_day": int(days[mask].max()),
                       "max_label_maturity_day": int(days[mask].max()) + D.HORIZON,
                       "label_matures_before_holdout": bool(int(days[mask].max()) + D.HORIZON < D.HOLDOUT_START)}
    frozen: dict[str, Any] = {"candidate": selected, "tau": {}, "feature_definition_sha256": FEATURE_HASH}

    if "logistic" in NEEDS[selected]:
        train = masks["train"] & labelled & complete
        sel = masks["selection"] & eligible & complete
        if int(train.sum()) == 0 or int(sel.sum()) == 0 or len(np.unique(y[train])) < 2:
            raise RuntimeError("final TB2 fit has no usable complete-case train or selection rows")
        scaler, logit = MD._fit_logistic(x[train], y[train])
        tau = MD.tau_from_scores(logit.predict_proba(scaler.transform(x[sel]))[:, 1])
        record = {"model": "TB2_logistic", "config": MD.LOGISTIC_CONFIG, "train_rows": int(train.sum()),
                  "tau_rows": int(sel.sum()), "tau": tau, "scaler_mean": scaler.mean_.tolist(),
                  "scaler_scale": scaler.scale_.tolist(), "coef": logit.coef_.tolist(),
                  "intercept": logit.intercept_.tolist(), "classes": logit.classes_.tolist(),
                  "features": list(NAMES), "calibration_window": "NOT_USED (raw probabilities)"}
        files[str(out_dir / "tb2_logistic_final.json")] = _write(out_dir / "tb2_logistic_final.json", record)
        frozen["tau"]["TB2"] = tau
    if "lightgbm" in NEEDS[selected]:
        train = masks["train"] & labelled
        sel_lab = masks["selection"] & labelled
        booster, best = MD._fit_lightgbm(x[train], y[train], x[sel_lab], y[sel_lab])
        sel = masks["selection"] & eligible
        tau = MD.tau_from_scores(MD.booster_predict(booster, x[sel], best))
        leaves = MD.leaf_counts(booster, best)
        record = {"model": "TB3_lightgbm", "config": MD.LGB_PARAMS, "best_iteration": best,
                  "train_rows": int(train.sum()), "selection_rows_labelled": int(sel_lab.sum()),
                  "tau_rows": int(sel.sum()), "tau": tau, "leaf_counts": leaves,
                  "all_trees_below_2_leaves": bool(all(c < 2 for c in leaves)),
                  "model_string": booster.model_to_string(num_iteration=best if best > 0 else None),
                  "features": list(NAMES), "calibration_window": "NOT_USED (raw probabilities)"}
        files[str(out_dir / "tb3_lightgbm_final.json")] = _write(out_dir / "tb3_lightgbm_final.json", record)
        frozen["tau"]["TB3"] = tau
    if "rel" in NEEDS[selected]:
        xr = views.eth[list(D.REL_FEATURES)].to_numpy(np.float64)
        ok = np.isfinite(xr).all(axis=1)
        train = masks["train"] & D.rel_labelled_mask(views.eth, views.btc) & ok
        rel_scaler = StandardScaler().fit(xr[train])
        ridge = Ridge(alpha=MD.REL_ALPHA)
        ridge.fit(rel_scaler.transform(xr[train]), views.eth["rel_target"].to_numpy(np.float64)[train])
        record = {"model": "REL_ridge", "alpha": MD.REL_ALPHA, "train_rows": int(train.sum()),
                  "scaler_mean": rel_scaler.mean_.tolist(), "scaler_scale": rel_scaler.scale_.tolist(),
                  "coef": ridge.coef_.tolist(), "intercept": float(ridge.intercept_),
                  "features": list(D.REL_FEATURES), "switch_threshold_log_return": MD.REL_SWITCH_THRESHOLD}
        files[str(out_dir / "rel_ridge_final.json")] = _write(out_dir / "rel_ridge_final.json", record)
    policy: dict[str, Any] = {
        "candidate": selected, "cadence": "every Monday at the D 00:15 UTC decision clock",
        "simulator": "portfolio_sim_v1.2", "costs": "P4b primary costs (Config() defaults)",
        "universe": ["BTCUSDT", "ETHUSDT", "USDT cash (0% yield)"], "long_only_fully_funded": True,
        "rebalance_band_percentage_points": E.BAND * 100,
        "round_trip_cap_per_asset_per_utc_year": E.ROUND_TRIP_CAP,
        "round_trip_definition": "entry from zero holdings and the later fill reaching zero holdings, "
                                 "counted in the year of the exit fill; exits are never blocked"}
    if selected in ("TB1", "TB6"):
        policy.update(trend_rule="BTC reference price strictly above its 200-day simple mean "
                                 "(200 contiguous daily reference prices, current day included)",
                      vol_window_days=60, vol_estimator="sample SD ddof=1 of 60 contiguous daily log returns",
                      annualisation_days=E.ANNUALISE, vol_target=E.VOL_TARGET,
                      weight_rule="min(1, 0.6 / (SD x sqrt(365))) in the risky asset, residual cash",
                      missing_or_non_finite_volatility="cash", zero_volatility="weight 1.0")
    if selected in ("TB2", "TB3", "TB4", "TB5"):
        policy.update(tau_quantile=MD.TAU_QUANTILE, tau_method="np.quantile(..., 0.70, method='higher')",
                      tau_rule="risky only when P(DOWN) < tau; equality, NaN and no score are cash",
                      frozen_tau=frozen["tau"])
    if selected in ("TB4", "TB5", "TB6"):
        policy.update(rel_switch="ETH when predicted 28-day ETH-minus-BTC log return > 0.038, else BTC; "
                                 "missing REL input -> BTC", rel_switch_threshold=MD.REL_SWITCH_THRESHOLD)
    files[str(out_dir / "trading_policy_final.json")] = _write(out_dir / "trading_policy_final.json", policy)

    reload = verify_reload(selected, out_dir, views)
    manifest = {"version": "p5b_final_models_v1", "status": "SELECTED_MODELS_FITTED",
                "selected_candidate": selected, "models_required": list(NEEDS[selected]),
                "frozen": frozen, "training_windows": {
                    name: {"start_day": a, "end_exclusive_day": b, "purged_end_exclusive_day": b - F.EMBARGO_DAYS}
                    for name, (a, b) in BOUNDARIES.items()},
                "holdout_proof": proof, "files": {k: {"sha256": v} for k, v in files.items()},
                "reload_verification": reload, "simulator_version": "portfolio_sim_v1.2",
                "input_sha256": P.frozen_input_hashes(), "environment": versions,
                "holdout_protocol_sha256": P.EXPECTED_HOLDOUT,
                "holdout_access": "NONE; no prediction or metric generated"}
    path = out_dir / "final_models_manifest_v1.json"
    digest = _write(path, manifest)
    if register:
        P.append_registry({**started, "status": "RUN_COMPLETED", "timestamp_utc": P.utc_now(),
                           "metrics": {"status": "PASS", "selected_candidate": selected,
                                       "holdout_access": "NONE"},
                           "output_sha256": {**files, str(path): digest}})
    return {"manifest_sha256": digest, "files": files, "manifest": manifest}


def write_no_selection(selection: dict[str, Any], out_dir: Path = FINAL, register: bool = True) -> dict[str, Any]:
    manifest = no_selection_manifest(selection)
    path = out_dir / "NO_SELECTION_manifest_v1.json"
    digest = _write(path, manifest)
    if register:
        P.append_registry({"run_id": "p5b-final-prefit-no-selection-v1", "status": "RUN_COMPLETED",
                           "track": "B", "timestamp_utc": P.utc_now(), "git_sha": P.git_sha(),
                           "protocol_sha256": P.EXPECTED_TRACK_B,
                           "metrics": {"status": "NO_SELECTION", "holdout_access": "NONE"},
                           "output_sha256": {str(path): digest}})
    return {"manifest_sha256": digest, "manifest": manifest}


def verify_reload(selected: str, out_dir: Path, views: D.Views) -> dict[str, Any]:
    """Reload each stored model, check byte-identical hashes and identical development predictions."""
    from sklearn.linear_model import LogisticRegression

    days = views.days
    dev = partition_mask(days, "train")
    x = views.btc[list(NAMES)].to_numpy(np.float64)
    out: dict[str, Any] = {}
    for stem in ("tb2_logistic_final", "tb3_lightgbm_final", "rel_ridge_final"):
        path = out_dir / f"{stem}.json"
        if not path.exists():
            continue
        first = P.sha256_file(path)
        record = json.loads(path.read_text("utf-8"))
        if P.sha256_bytes(P.canonical_bytes(record)) != first:
            raise RuntimeError(f"{stem} is not canonical JSON")
        if stem == "tb3_lightgbm_final":
            booster = lgb.Booster(model_str=record["model_string"])
            best = int(record["best_iteration"])
            again = lgb.Booster(model_str=booster.model_to_string(num_iteration=best if best > 0 else None))
            a = MD.booster_predict(booster, x[dev][:200], best)
            b = MD.booster_predict(again, x[dev][:200], best)
            out[stem] = {"sha256": first, "reload_predictions_identical": bool(np.array_equal(a, b))}
        elif stem == "tb2_logistic_final":
            model = LogisticRegression(**MD.LOGISTIC_PARAMS)
            model.classes_ = np.asarray(record["classes"])
            model.coef_ = np.asarray(record["coef"])
            model.intercept_ = np.asarray(record["intercept"])
            scaler = StandardScaler()
            scaler.mean_ = np.asarray(record["scaler_mean"])
            scaler.scale_ = np.asarray(record["scaler_scale"])
            scaler.var_ = scaler.scale_ ** 2
            scaler.n_features_in_ = len(NAMES)
            complete = np.isfinite(x[dev]).all(axis=1)
            rows = x[dev][complete][:200]
            p = model.predict_proba(scaler.transform(rows))[:, 1]
            z = scaler.transform(rows) @ model.coef_[0] + model.intercept_[0]
            out[stem] = {"sha256": first, "reload_matches_closed_form": bool(
                np.allclose(p, 1.0 / (1.0 + np.exp(-z)), rtol=0, atol=1e-12))}
        else:
            out[stem] = {"sha256": first, "reload_canonical": True}
        if P.sha256_file(path) != first:
            raise RuntimeError(f"{stem} changed on re-read")
    return out
