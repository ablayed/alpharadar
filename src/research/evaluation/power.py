"""power_v1: conditional-null calibration and minimum detectable paired lift.

The test statistic is the paired lift over the date-matched realised UP rate. The conditional null
keeps the cross-coin dependence and regime structure of each date: for every date, the same number
of eligible rows as the evaluated selector picked is drawn at random (no information beyond the
date). Replicates are tested with the same moving-block bootstrap over dates used for the real
statistic.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .metrics import Z95, effective_independent_observations

Array = np.ndarray[Any, Any]
REPLICATES = 1000
FLIP_GRID = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60)
TARGET_POWER = 0.80
FPR_BOUNDS = (0.02, 0.09)


def random_picks(
    date_pos: Array, n_sel: Array, reps: int, rng: np.random.Generator
) -> Array:
    """Boolean (reps x rows) matrix: per date, ``n_sel[date]`` rows chosen uniformly at random.
    ``date_pos`` must be sorted (rows grouped by date)."""
    rows = len(date_pos)
    picks = np.zeros((reps, rows), dtype=bool)
    bounds = np.concatenate([[0], np.nonzero(np.diff(date_pos))[0] + 1, [rows]])
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        k = int(n_sel[date_pos[a]])
        m = b - a
        if k <= 0:
            continue
        k = min(k, m)
        order = np.argsort(rng.random((reps, m)), axis=1)[:, :k]
        block = np.zeros((reps, m), dtype=bool)
        np.put_along_axis(block, order, True, axis=1)
        picks[:, a:b] = block
    return picks


def _by_date(matrix: Array, date_pos: Array, n_dates: int) -> Array:
    """Sum the columns of ``matrix`` (reps x rows) per date -> (reps x n_dates)."""
    out = np.zeros((matrix.shape[0], n_dates))
    bounds = np.concatenate([[0], np.nonzero(np.diff(date_pos))[0] + 1, [len(date_pos)]])
    sums = np.add.reduceat(matrix.astype(float), bounds[:-1], axis=1)
    out[:, date_pos[bounds[:-1]]] = sums
    return out


def _ci_flags(lift_boot: Array, point: Array) -> tuple[Array, Array]:
    """Bootstrap-standard-error interval per replicate (same interval as the real statistic)."""
    se = np.nanstd(lift_boot, axis=1, ddof=1)
    return point - Z95 * se, point + Z95 * se


def cell_power(
    date_pos: Array, n_dates: int, is_up: Array, b2_up: Array, n_sel_by_date: Array,
    weights: Array, rng: np.random.Generator, reps: int = REPLICATES,
) -> dict[str, Any]:
    """FPR of the paired test (and of the B2-predicted comparator) under the conditional null, and
    the minimum detectable paired lift at 80% power / two-sided alpha 0.05."""
    m_by_date = np.bincount(date_pos, minlength=n_dates).astype(float)
    up_by_date = np.bincount(date_pos, weights=is_up.astype(float), minlength=n_dates)
    safe_m = np.where(m_by_date > 0, m_by_date, 1.0)
    null_w = n_sel_by_date * up_by_date / safe_m
    w = weights.astype(float)
    n_boot = n_sel_by_date @ w
    null_boot = null_w @ w
    total_calls = float(n_sel_by_date.sum())
    if total_calls == 0:
        return {"status": "NO_CALLS"}
    picks = random_picks(date_pos, n_sel_by_date, reps, rng)
    up_sel = _by_date(picks & is_up[None, :], date_pos, n_dates)
    b2_sel = _by_date(np.where(picks, b2_up[None, :], 0.0), date_pos, n_dates)
    flip_u = rng.random(picks.shape)
    non_up_picks = picks & ~is_up[None, :]

    def detect(ups: Array, comparator: Array | None = None) -> tuple[Array, Array, Array]:
        up_boot = ups @ w
        ref_boot = null_boot[None, :] if comparator is None else comparator @ w
        lift_boot = (up_boot - ref_boot) / n_boot[None, :]
        point = (ups.sum(axis=1) - (null_w.sum() if comparator is None else comparator.sum(axis=1))) / total_calls
        lo, hi = _ci_flags(lift_boot, point)
        return lo, hi, point

    lo, hi, point = detect(up_sel)
    fpr_two = float(np.mean((lo > 0) | (hi < 0)))
    fpr_pos = float(np.mean(lo > 0))
    lo_b, hi_b, _ = detect(up_sel, b2_sel)
    fpr_b2_two = float(np.mean((lo_b > 0) | (hi_b < 0)))
    fpr_b2_pos = float(np.mean(lo_b > 0))
    p_boot = (up_sel @ w) / n_boot[None, :]
    null_rate = float(null_w.sum() / total_calls)
    n_eff = effective_independent_observations(p_boot[0], null_rate)
    curve = []
    for f in FLIP_GRID:
        flips = np.where(non_up_picks & (flip_u < f), 1.0, 0.0)
        ups = up_sel + _by_date(flips, date_pos, n_dates)
        lo_f, _, point_f = detect(ups)
        curve.append({"flip_fraction": f, "detection_rate": float(np.mean(lo_f > 0)),
                      "mean_lift": float(np.mean(point_f))})
    mde = None
    for a, b in zip(curve[:-1], curve[1:], strict=True):
        if a["detection_rate"] < TARGET_POWER <= b["detection_rate"]:
            span = b["detection_rate"] - a["detection_rate"]
            frac = (TARGET_POWER - a["detection_rate"]) / span if span > 0 else 1.0
            mde = a["mean_lift"] + frac * (b["mean_lift"] - a["mean_lift"])
            break
    if mde is None and curve[0]["detection_rate"] >= TARGET_POWER:
        mde = curve[0]["mean_lift"]
    return {
        "status": "OK", "replicates": reps, "total_calls": int(total_calls),
        "dates_with_calls": int(np.sum(n_sel_by_date > 0)), "date_matched_up_rate": null_rate,
        "fpr_two_sided": fpr_two, "fpr_positive_side": fpr_pos,
        "fpr_within_bounds": FPR_BOUNDS[0] <= fpr_two <= FPR_BOUNDS[1],
        "fpr_b2_pred_comparator_two_sided": fpr_b2_two, "fpr_b2_pred_comparator_positive": fpr_b2_pos,
        "mean_lift_under_null": float(np.mean(point)),
        "effective_independent_observations": n_eff,
        "mde_paired_lift": mde,
        "mde_note": "smallest paired lift (precision points over the date-matched UP rate) "
                    "detected in at least 80% of replicates; null means above the grid",
        "power_curve": curve,
    }
