"""TB2 / TB3 / REL fold fits, selection-only tau and full-calendar out-of-sample forecasts.

Everything is fitted per frozen P4a fold on train rows only (purge and embargo from
``folds.purge``). Forecasts cover the whole test calendar of the fold, including the purge tail
that statistics must exclude but the economic simulation needs.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression, Ridge  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from ..features.features_v1 import NAMES
from ..validation import folds as F
from ..validation import holdout as H
from . import data as D

TAU_QUANTILE = 0.70
REL_ALPHA = 1.0
REL_SWITCH_THRESHOLD = 0.038   # 2 x the 1.9% round-trip cost, applied directly to the log return
LGB_ROUNDS = 2000
LGB_PATIENCE = 100
# L2 is scikit-learn's default penalty; the explicit ``penalty`` argument is deprecated since 1.8.
LOGISTIC_PARAMS: dict[str, Any] = {"C": 1.0, "solver": "lbfgs", "max_iter": 5000}
LOGISTIC_CONFIG: dict[str, Any] = {**LOGISTIC_PARAMS, "penalty": "l2 (library default)"}
LGB_PARAMS: dict[str, Any] = {
    "objective": "binary", "metric": "binary_logloss", "num_leaves": 7, "min_data_in_leaf": 50,
    "lambda_l2": 5.0, "learning_rate": 0.05, "bagging_fraction": 0.8, "bagging_freq": 1,
    "seed": 42, "deterministic": True, "num_threads": 1, "verbosity": -1}
F64 = npt.NDArray[np.float64]


def tau_from_scores(scores: F64) -> float:
    """B5: np.quantile(selection P(DOWN) scores, 0.70, method='higher'); outcomes are not an input."""
    values = np.asarray(scores, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise RuntimeError("tau needs at least one finite selection-window score")
    return float(np.quantile(values, TAU_QUANTILE, method="higher"))


@dataclass
class FoldFit:
    fold: int
    tau: dict[str, float]
    forecast: pd.DataFrame            # one row per test-calendar day (purge tail included)
    detail: dict[str, Any]            # row counts, iterations, leaves, degeneracy diagnostics
    params: dict[str, Any]            # fitted parameters for hashing / serialisation
    leaf_counts: list[int]


@dataclass(frozen=True)
class FoldMasks:
    train: npt.NDArray[np.bool_]
    selection: npt.NDArray[np.bool_]
    test_stat: npt.NDArray[np.bool_]     # purged test rows used for statistics
    test_calendar: npt.NDArray[np.bool_]  # full test calendar, purge tail included


def fold_masks(days: npt.NDArray[np.int64], fold: F.Fold) -> FoldMasks:
    parts = {p.name: F.purge(days, p) for p in fold.partitions}
    test = fold.part("test")
    calendar = (days >= test.start) & (days < test.end)
    return FoldMasks(parts["train"], parts["selection"], parts["test"], calendar)


def _fit_logistic(x: F64, y: npt.NDArray[np.int64]) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(**LOGISTIC_PARAMS)
    model.fit(scaler.transform(x), y)
    if list(model.classes_) != [0, 1]:
        raise RuntimeError("TB2 training did not contain both classes")
    return scaler, model


def _fit_lightgbm(x_train: F64, y_train: npt.NDArray[np.int64], x_sel: F64,
                  y_sel: npt.NDArray[np.int64]) -> tuple[lgb.Booster, int]:
    dtrain = lgb.Dataset(x_train, label=y_train, feature_name=list(NAMES), free_raw_data=False)
    dsel = lgb.Dataset(x_sel, label=y_sel, reference=dtrain)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        booster = lgb.train(LGB_PARAMS, dtrain, num_boost_round=LGB_ROUNDS, valid_sets=[dsel],
                            valid_names=["selection"],
                            callbacks=[lgb.early_stopping(LGB_PATIENCE, verbose=False),
                                       lgb.log_evaluation(0)])
    best = int(booster.best_iteration or booster.current_iteration())
    return booster, best


def booster_predict(booster: lgb.Booster, x: F64, best: int) -> F64:
    if len(x) == 0:
        return np.empty(0, dtype=np.float64)
    return np.asarray(booster.predict(x, num_iteration=best if best > 0 else None), dtype=np.float64)


def leaf_counts(booster: lgb.Booster, best: int) -> list[int]:
    info = booster.dump_model(num_iteration=best if best > 0 else None)["tree_info"]
    return [int(tree["num_leaves"]) for tree in info]


def fit_fold(views: D.Views, fold: F.Fold) -> FoldFit:
    days = views.days
    masks = fold_masks(days, fold)
    x = views.btc[list(NAMES)].to_numpy(np.float64)
    if np.isinf(x).any():
        raise RuntimeError("features_v1 contains infinite values")
    complete = np.isfinite(x).all(axis=1)
    labelled = D.labelled_mask(views.btc)
    y = D.down_target(views.btc)
    eligible = np.asarray((views.btc["lab_reason"] == 0).to_numpy(), dtype=bool)
    H.assert_development_only(days[masks.train | masks.selection | masks.test_calendar])
    last_input_day = int(days[masks.train | masks.selection].max())
    if last_input_day + D.HORIZON >= D.HOLDOUT_START:
        raise RuntimeError("fold training would use a label maturing in the protected holdout")

    # ------------------------------------------------------------------ TB2
    # I21: with no usable complete-case train or selection rows the fold abstains (no scores, cash),
    # the same convention P5A applied when a fold had no complete-case threshold rows.
    train2 = masks.train & labelled & complete
    sel2 = masks.selection & eligible & complete       # outcome-free population for tau
    p2 = np.full(len(days), np.nan)
    tau2 = float("nan")
    status2 = "OK"
    scaler: StandardScaler | None = None
    logit: LogisticRegression | None = None
    if int(train2.sum()) == 0 or len(np.unique(y[train2])) < 2:
        status2 = "ABSTAIN_NO_TWO_CLASS_COMPLETE_CASE_TRAIN_ROWS"
    elif int(sel2.sum()) == 0:
        status2 = "ABSTAIN_NO_COMPLETE_CASE_SELECTION_ROWS"
    else:
        scaler, logit = _fit_logistic(x[train2], y[train2])
        tau2 = tau_from_scores(logit.predict_proba(scaler.transform(x[sel2]))[:, 1])
        cal2 = masks.test_calendar & complete
        p2[cal2] = logit.predict_proba(scaler.transform(x[cal2]))[:, 1]

    # ------------------------------------------------------------------ TB3
    train3 = masks.train & labelled
    sel3_lab = masks.selection & labelled
    booster, best = _fit_lightgbm(x[train3], y[train3], x[sel3_lab], y[sel3_lab])
    sel3 = masks.selection & eligible                  # outcome-free population for tau
    tau3 = tau_from_scores(booster_predict(booster, x[sel3], best))
    p3 = np.full(len(days), np.nan)
    p3[masks.test_calendar] = booster_predict(booster, x[masks.test_calendar], best)
    leaves = leaf_counts(booster, best)

    # ------------------------------------------------------------------ REL
    xr = views.eth[list(D.REL_FEATURES)].to_numpy(np.float64)
    rel_complete = np.isfinite(xr).all(axis=1)
    train_rel = masks.train & D.rel_labelled_mask(views.eth, views.btc) & rel_complete
    rel_scaler = StandardScaler().fit(xr[train_rel])
    ridge = Ridge(alpha=REL_ALPHA)
    ridge.fit(rel_scaler.transform(xr[train_rel]), views.eth["rel_target"].to_numpy(np.float64)[train_rel])
    rel_pred = np.full(len(days), np.nan)
    cal_rel = masks.test_calendar & rel_complete
    rel_pred[cal_rel] = ridge.predict(rel_scaler.transform(xr[cal_rel]))

    cal_days = days[masks.test_calendar]
    test = fold.part("test")
    forecast = pd.DataFrame({
        "day": cal_days, "fold": fold.index,
        "p_down_tb2": p2[masks.test_calendar], "p_down_tb3": p3[masks.test_calendar],
        "rel_pred": rel_pred[masks.test_calendar],
        "tau_tb2": tau2, "tau_tb3": tau3,
        "purge_tail": cal_days >= test.kept_end})
    stat = masks.test_stat
    detail = {
        "fold": fold.index, "tau_tb2": None if np.isnan(tau2) else tau2, "tau_tb3": tau3,
        "tb2_status": status2,
        "tb2_complete_case_share_test_calendar": float(complete[masks.test_calendar].mean()),
        "rows": {"tb2_train": int(train2.sum()), "tb3_train": int(train3.sum()),
                 "tb3_selection_labelled": int(sel3_lab.sum()), "tb2_tau_scores": int(sel2.sum()),
                 "tb3_tau_scores": int(sel3.sum()), "rel_train": int(train_rel.sum()),
                 "test_calendar_days": int(masks.test_calendar.sum()),
                 "test_statistical_days": int(stat.sum()),
                 "purge_tail_days": int(masks.test_calendar.sum() - stat.sum())},
        "tb3_best_iteration": best, "tb3_trees": len(leaves),
        "tb3_all_trees_below_2_leaves": bool(all(c < 2 for c in leaves)),
        "tb2_p_down_sd_test_stat": float(np.nanstd(p2[stat])) if np.isfinite(p2[stat]).any() else float("nan"),
        "tb3_p_down_sd_test_stat": float(np.nanstd(p3[stat])),
        "rel_pred_sd_test_stat": float(np.nanstd(rel_pred[stat])) if np.isfinite(rel_pred[stat]).any() else float("nan"),
        "tb2_missing_scores_in_calendar": int((~np.isfinite(p2[masks.test_calendar])).sum()),
        "rel_missing_in_calendar": int((~np.isfinite(rel_pred[masks.test_calendar])).sum()),
        "train_label_max_maturity_day": int(days[masks.train & labelled].max()) + D.HORIZON,
        "selection_label_max_maturity_day": int(days[sel3_lab].max()) + D.HORIZON,
        "first_selection_day": int(days[masks.selection].min()),
        "test_start_day": test.start, "test_end_day": test.end}
    params = {
        "tb2": ({"status": status2, "config": LOGISTIC_CONFIG} if scaler is None or logit is None else
                {"status": status2, "scaler_mean": scaler.mean_.tolist(),
                 "scaler_scale": scaler.scale_.tolist(), "coef": logit.coef_.tolist(),
                 "intercept": logit.intercept_.tolist(), "classes": logit.classes_.tolist(),
                 "config": LOGISTIC_CONFIG}),
        "tb3": {"best_iteration": best, "model_string": booster.model_to_string(
            num_iteration=best if best > 0 else None), "config": LGB_PARAMS},
        "rel": {"scaler_mean": rel_scaler.mean_.tolist(), "scaler_scale": rel_scaler.scale_.tolist(),
                "coef": ridge.coef_.tolist(), "intercept": float(ridge.intercept_),
                "alpha": REL_ALPHA, "features": list(D.REL_FEATURES)}}
    return FoldFit(fold.index, {"TB2": tau2, "TB3": tau3}, forecast, detail, params, leaves)


def fit_all_folds(views: D.Views, folds: list[F.Fold]) -> list[FoldFit]:
    fits = [fit_fold(views, fold) for fold in folds]
    calendar = np.concatenate([fit.forecast["day"].to_numpy() for fit in fits])
    if len(calendar) != len(set(calendar.tolist())) or not np.array_equal(
            calendar, np.arange(calendar[0], calendar[0] + len(calendar))):
        raise RuntimeError("fold test calendars do not tile one contiguous full calendar")
    return fits


def assemble_forecasts(fits: list[FoldFit]) -> pd.DataFrame:
    frame = pd.concat([fit.forecast for fit in fits], ignore_index=True)
    return frame.sort_values("day", kind="stable").reset_index(drop=True)
