"""evaluation_v1 metrics: probability quality, selective UP calls, paired lift, episodes, bootstrap.

All lift statistics are per-date sufficient statistics, so a moving-block bootstrap over calendar
dates (whole dates with all their coins) is a matrix product. Daily and weekly metrics overlap in
time and are never called independent.
"""
from __future__ import annotations

from typing import Any

import numpy as np

Array = np.ndarray[Any, Any]
UP = 2
BINS = 10
BLOCK_DAYS = 28
BLOCK_SENSITIVITY = (14, 56)
EPS = 1e-12


def brier(p: Array, y: Array) -> float:
    onehot = np.eye(p.shape[1])[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    denom = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / denom
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / denom
    return (float(centre - half), float(centre + half))


def reliability(p_up: Array, is_up: Array, bins: int = BINS) -> tuple[float, list[dict[str, Any]]]:
    """Expected calibration error of P(UP) on fixed equal-width bins, plus the table."""
    idx = np.minimum((p_up * bins).astype(int), bins - 1)
    table: list[dict[str, Any]] = []
    ece = 0.0
    n = len(p_up)
    for b in range(bins):
        m = idx == b
        cnt = int(m.sum())
        if cnt == 0:
            table.append({"bin": [b / bins, (b + 1) / bins], "count": 0, "mean_predicted": None,
                          "observed_frequency": None, "interval95": None})
            continue
        obs = float(is_up[m].mean())
        pred = float(p_up[m].mean())
        ece += cnt / n * abs(obs - pred)
        lo, hi = wilson(int(is_up[m].sum()), cnt)
        table.append({"bin": [b / bins, (b + 1) / bins], "count": cnt, "mean_predicted": pred,
                      "observed_frequency": obs, "interval95": [lo, hi]})
    return float(ece), table


def episode_mask(day: Array, fold_start: Array, h: int, offset: int = 0) -> Array:
    """Non-overlapping decisions every ``h`` days, anchored at the fold's first test day."""
    rel = day - fold_start - offset
    return np.asarray((rel >= 0) & (rel % h == 0))


def block_weights(n_dates: int, block: int, reps: int, rng: np.random.Generator) -> Array:
    """T x B matrix of resample counts for a moving-block bootstrap over date positions."""
    block = max(1, min(block, n_dates))
    n_blocks = -(-n_dates // block)
    starts = rng.integers(0, n_dates - block + 1, size=(reps, n_blocks))
    weights = np.zeros((n_dates, reps), dtype=np.float32)
    offsets = np.arange(block)
    for b in range(reps):
        pos = (starts[b][:, None] + offsets[None, :]).ravel()[:n_dates]
        np.add.at(weights[:, b], pos, 1.0)
    return weights


Z95 = 1.959964


def se_interval(point: float, boot: Array) -> tuple[float, float]:
    """95% interval point +- 1.96 x the bootstrap standard error. A percentile interval of the
    resampled ratio statistic was anti-conservative under the conditional null (false-positive
    rate up to 10%), so every interval in evaluation_v1 uses the bootstrap standard error."""
    finite = boot[np.isfinite(boot)]
    if len(finite) < 2 or not np.isfinite(point):
        return float("nan"), float("nan")
    se = float(np.std(finite, ddof=1))
    return point - Z95 * se, point + Z95 * se


def classify_lift(lo: float, hi: float) -> str:
    if lo > 0:
        return "LIFT_DETECTED"
    if hi < 0:
        return "NEGATIVE_LIFT_DETECTED"
    return "INSUFFICIENT_EVIDENCE"


def date_stats(
    date_pos: Array, n_dates: int, sel: Array, rows: Array, is_up: Array, positive: Array,
    b2_up: Array,
) -> dict[str, Array]:
    """Per-date sufficient statistics. ``rows`` marks the rows that count as eligible (the episode
    rows), ``sel`` the selected UP calls among them. Every eligible row is in the denominator."""
    def agg(values: Array) -> Array:
        return np.bincount(date_pos, weights=values.astype(float), minlength=n_dates)

    m = agg(rows)
    up_all = agg(rows & is_up)
    n_sel = agg(sel & rows)
    safe_m = np.where(m > 0, m, 1.0)
    return {
        "m": m, "up_all": up_all, "n_sel": n_sel, "up_sel": agg(sel & rows & is_up),
        "pos_sel": agg(sel & rows & positive), "null_w": n_sel * up_all / safe_m,
        "b2_sel": agg(np.where(sel & rows, b2_up, 0.0)),
        "m_rows": m,
    }


def lift_from_sums(s: dict[str, Any]) -> dict[str, Any]:
    n = s["n_sel"]
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = s["up_sel"] / n
        null = s["null_w"] / n
        return {"precision": precision, "date_matched_up_rate": null, "lift_date": precision - null,
                "b2_predicted_up": s["b2_sel"] / n, "lift_b2_pred": precision - s["b2_sel"] / n,
                "hit_rate_positive": s["pos_sel"] / n, "n_calls": n}


def bootstrap_lift(stats: dict[str, Array], weights: Array) -> dict[str, Any]:
    """Point estimates and 95% intervals of every lift statistic."""
    point = lift_from_sums({k: v.sum() for k, v in stats.items()})
    boot_sums = {k: v.astype(float) @ weights.astype(float) for k, v in stats.items()}
    boot = lift_from_sums(boot_sums)
    out: dict[str, Any] = {}
    for name in ("precision", "date_matched_up_rate", "lift_date", "b2_predicted_up", "lift_b2_pred",
                 "hit_rate_positive"):
        lo, hi = se_interval(float(point[name]), boot[name])
        out[name] = {"value": float(point[name]), "ci95": [lo, hi]}
    out["n_calls"] = int(point["n_calls"])
    out["classification_vs_date_matched"] = classify_lift(*out["lift_date"]["ci95"]) \
        if np.isfinite(out["lift_date"]["ci95"][0]) else "INSUFFICIENT_EVIDENCE"
    out["classification_vs_b2_pred"] = classify_lift(*out["lift_b2_pred"]["ci95"]) \
        if np.isfinite(out["lift_b2_pred"]["ci95"][0]) else "INSUFFICIENT_EVIDENCE"
    return out


def bootstrap_loss_difference(
    loss_a: Array, loss_b: Array, date_pos: Array, n_dates: int, weights: Array
) -> dict[str, Any]:
    """Mean per-row loss of A minus B, resampling whole dates (negative favours A)."""
    sa = np.bincount(date_pos, weights=loss_a, minlength=n_dates)
    sb = np.bincount(date_pos, weights=loss_b, minlength=n_dates)
    cnt = np.bincount(date_pos, minlength=n_dates).astype(float)
    point = (sa.sum() - sb.sum()) / max(cnt.sum(), 1.0)
    w = weights.astype(float)
    num = (sa - sb) @ w
    den = cnt @ w
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = num / den
    lo, hi = se_interval(float(point), boot)
    return {"value": float(point), "ci95": [lo, hi]}


def effective_independent_observations(
    precision_boot: Array, null_rate: float
) -> float | None:
    """Binomial-equivalent sample size implied by the block-bootstrap variance of the precision."""
    var = float(np.nanvar(precision_boot, ddof=1))
    if var <= 0 or not np.isfinite(var):
        return None
    return float(null_rate * (1 - null_rate) / var)
