"""Out-of-sample B3 forecasts for the simulator.

Each decision day is scored by the model of the fold whose TEST window contains it, using only the
features known at that day. That includes the last 29 days of every test quarter, which P4a drops
only when scoring labels. An in-sample prediction raises ``OutOfSampleViolation``.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..evaluation import run as RUN
from ..validation import folds as F
from ..validation import holdout as H
from .sim import SignalDay

Array = np.ndarray[Any, Any]
HORIZON = 14
N_UNIVERSE = 100
COVERAGE = 0.10


class OutOfSampleViolation(F.ProtocolError):
    """A forecast was requested for a day outside the test window of the model's fold."""


def assert_out_of_sample(days: Array, fold_index: int, folds: list[F.Fold]) -> None:
    fold = next((f for f in folds if f.index == fold_index), None)
    if fold is None:
        raise OutOfSampleViolation(f"unknown fold {fold_index}")
    test = fold.part("test")
    if len(days) and (int(days.min()) < test.start or int(days.max()) >= test.end):
        raise OutOfSampleViolation(
            f"fold {fold_index}: forecast days outside its test window [{test.start}, {test.end})")


def forecast_rows(d: dict[str, Array], last_day: int) -> dict[str, Array]:
    """Decision-time rows of the 14 d / top-100 universe: as-of ELIGIBLE rows with finite features.
    No label, label quality or censoring is used (those are retrospective)."""
    H.assert_development_only(d["day"][d["day"] <= last_day])
    m = (d["horizon"] == HORIZON) & (d["reason"] == 0) & (d["day"] <= last_day) \
        & ~np.isnan(d["r28"]) & ~np.isnan(d["r90"]) & ~np.isnan(d["z28"])
    out = {k: d[k][m] for k in ("day", "symbol", "r28", "r90", "z28", "qv30")}
    order = np.lexsort((out["symbol"], out["day"]))
    return {k: v[order] for k, v in out.items()}


def build_signals(d: dict[str, Array], folds: list[F.Fold], first_day: int, last_day: int
                  ) -> dict[str, Any]:
    """Fit each fold exactly as P4a does and score every eligible decision day of its test window."""
    train_rows = RUN.rows_for(d, HORIZON, N_UNIVERSE, "class_primary")
    pred = forecast_rows(d, last_day)
    fit = RUN.fit_and_predict(train_rows, folds, predict_rows=pred)
    fc = fit["forecast"]
    if fc is None:
        raise F.ProtocolError("no fold produced a forecast")
    # out-of-sample guard: every scored row lies in the test window of the fold that scored it
    for fold_index in np.unique(fc["fold"]):
        sel = fc["fold"] == fold_index
        assert_out_of_sample(pred["day"][fc["idx"][sel]], int(fold_index), folds)
    # consistency with P4a: identical scores on rows both pipelines score
    check = _consistency(train_rows, fit, pred, fc)
    thr = fc["thresholds"]
    idx = fc["idx"]
    fold_of_row = fc["fold"]
    thr_cal = np.array([thr[int(f)]["B3"][COVERAGE] for f in fold_of_row])
    thr_raw = np.array([thr[int(f)]["B3raw"][COVERAGE] for f in fold_of_row])
    day = pred["day"][idx]
    symbol = pred["symbol"][idx]
    r28, qv30 = pred["r28"][idx], pred["qv30"][idx]
    sel_cal = fc["p3cal"] >= thr_cal
    sel_raw = fc["p3raw"] >= thr_raw
    signals: dict[int, SignalDay] = {}
    for dd in np.unique(day):
        if not (first_day <= int(dd) <= last_day):
            continue
        m = day == dd
        signals[int(dd)] = SignalDay(tuple(str(s) for s in symbol[m]), fc["p3cal"][m], fc["p3raw"][m],
                                     sel_cal[m], sel_raw[m], r28[m], qv30[m])
    # eligible-only rows (MOM, RANDOM, basket) for days that no model scored
    scored_days = set(signals)
    unscored = pred["day"][(pred["day"] >= first_day) & (pred["day"] <= last_day)]
    for dd in np.unique(unscored):
        if int(dd) in scored_days:
            continue
        m = pred["day"] == dd
        nan = np.full(int(m.sum()), np.nan)
        signals[int(dd)] = SignalDay(tuple(str(s) for s in pred["symbol"][m]), nan, nan,
                                     np.zeros(int(m.sum()), dtype=bool),
                                     np.zeros(int(m.sum()), dtype=bool), pred["r28"][m], pred["qv30"][m])
    status = {i["fold"]: i["status"] for i in fit["fold_info"]}
    no_forecast: dict[int, str] = {}
    for dd in range(first_day, last_day + 1):
        sig = signals.get(dd)
        fold = next((f for f in folds if f.part("test").start <= dd < f.part("test").end), None)
        if fold is None:
            no_forecast[dd] = "NO_FOLD_WITH_THIS_TEST_DAY"
        elif status.get(fold.index) != "OK":
            no_forecast[dd] = "FOLD_NOT_FITTED_INSUFFICIENT_ROWS"
        elif sig is None or len(sig.symbols) == 0:
            no_forecast[dd] = "NO_ELIGIBLE_ROWS_AT_DECISION"
        elif bool(np.all(np.isnan(sig.score_cal))):
            no_forecast[dd] = "NO_MODEL_SCORE"
    return {"signals": signals, "no_forecast": no_forecast, "fold_info": fit["fold_info"],
            "consistency": check, "rows_scored": int(len(idx))}


def _consistency(train_rows: dict[str, Array], fit: dict[str, Any], pred: dict[str, Array],
                 fc: dict[str, Any]) -> dict[str, Any]:
    cat = fit["pooled"]
    if cat is None:
        return {"compared": 0, "max_abs_difference": 0.0}
    a = {(int(train_rows["day"][i]), str(train_rows["symbol"][i])): float(p)
         for i, p in zip(cat["idx"], cat["p3cal"][:, 2], strict=True)}
    worst, n = 0.0, 0
    for i, p in zip(fc["idx"], fc["p3cal"], strict=True):
        key = (int(pred["day"][i]), str(pred["symbol"][i]))
        if key in a:
            worst = max(worst, abs(a[key] - float(p)))
            n += 1
    if worst > 1e-12:
        raise F.ProtocolError(f"forecast scores differ from the P4a pooled test scores ({worst})")
    return {"compared": n, "max_abs_difference": worst,
            "meaning": "forecasts reproduce the P4a out-of-sample scores on every row both score"}
