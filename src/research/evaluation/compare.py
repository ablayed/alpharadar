"""X-versus-B3 comparison harness for P5 (compare_v1).

Two comparisons, both reported:

* **Controlled selection.** X and B3 are scored on the same dates and eligible rows and pick the
  *same number of coins per date* (each its own top-k by score; k per date is B3's natural count).
  The statistic is the pooled difference in selected-UP precision, with a bootstrap-standard-error
  interval from a moving-block bootstrap over dates. This isolates ranking skill within a date.
* **Natural policy.** X and B3 each use their own frozen coverage thresholds, so either may select
  different dates or abstain. Both precisions, both realised coverages, the dates selected by only
  one of them, and the precision difference with an interval are reported.

Validation lives in ``validate_harness``: an equal-skill null (two independent noisy copies of the
B3 score), a sign-flip permutation check, the identity case and a power check against a
random-within-date selector.
"""
from __future__ import annotations

from statistics import NormalDist
from typing import Any

import numpy as np

from .metrics import Z95, classify_lift, se_interval

Array = np.ndarray[Any, Any]
NOISE_SCALE = 1.0  # declared up front: noise sd = 1.0 x the sd of the B3 score
REPLICATES = 1000
PERMUTATIONS = 1000
BLOCK = 28


def _segments(date_pos: Array) -> Array:
    return np.concatenate([[0], np.nonzero(np.diff(date_pos))[0] + 1, [len(date_pos)]])


def topk_mask(date_pos: Array, score: Array, k_by_date: Array, tiebreak: Array | None = None) -> Array:
    """Top-k rows per date by score (rows grouped by date). Ties are broken by ``tiebreak``."""
    mask = np.zeros(len(score), dtype=bool)
    tb = np.zeros(len(score)) if tiebreak is None else tiebreak
    bounds = _segments(date_pos)
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        k = min(int(k_by_date[date_pos[a]]), b - a)
        if k > 0:
            order = np.lexsort((tb[a:b], -score[a:b]))[:k]
            mask[a + order] = True
    return mask


def topk_batch(date_pos: Array, scores: Array, k_by_date: Array) -> Array:
    """Top-k per date for a (replicates x rows) score matrix."""
    out = np.zeros(scores.shape, dtype=bool)
    bounds = _segments(date_pos)
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        k = min(int(k_by_date[date_pos[a]]), b - a)
        if k > 0:
            order = np.argsort(-scores[:, a:b], axis=1, kind="stable")[:, :k]
            block = np.zeros((scores.shape[0], b - a), dtype=bool)
            np.put_along_axis(block, order, True, axis=1)
            out[:, a:b] = block
    return out


def _sum_by_date(matrix: Array, date_pos: Array, n_dates: int) -> Array:
    out = np.zeros((matrix.shape[0], n_dates))
    bounds = _segments(date_pos)
    out[:, date_pos[bounds[:-1]]] = np.add.reduceat(matrix.astype(float), bounds[:-1], axis=1)
    return out


def _interval(point: Array, boot: Array) -> tuple[Array, Array]:
    se = np.nanstd(boot, axis=-1, ddof=1)
    return point - Z95 * se, point + Z95 * se


def controlled(
    date_pos: Array, n_dates: int, is_up: Array, score_x: Array, score_b3: Array,
    k_by_date: Array, weights: Array, tiebreak: Array | None = None,
) -> dict[str, Any]:
    """Pooled precision(X) - precision(B3) at equal k per date."""
    total = float(k_by_date.sum())
    if total == 0:
        return {"status": "NO_CALLS"}
    sel_x = topk_mask(date_pos, score_x, k_by_date, tiebreak)
    sel_b = topk_mask(date_pos, score_b3, k_by_date, tiebreak)
    ux = np.bincount(date_pos, weights=(sel_x & is_up).astype(float), minlength=n_dates)
    ub = np.bincount(date_pos, weights=(sel_b & is_up).astype(float), minlength=n_dates)
    w = weights.astype(float)
    point = float((ux.sum() - ub.sum()) / total)
    boot = (ux @ w - ub @ w) / (k_by_date @ w)
    lo, hi = se_interval(point, boot)
    return {"status": "OK", "precision_x": float(ux.sum() / total), "precision_b3": float(ub.sum() / total),
            "difference_x_minus_b3": point, "ci95": [lo, hi], "calls_per_selector": int(total),
            "dates": int((k_by_date > 0).sum()), "classification": classify_lift(lo, hi)}


def natural(
    date_pos: Array, n_dates: int, is_up: Array, sel_x: Array, sel_b3: Array, weights: Array
) -> dict[str, Any]:
    """Each selector with its own frozen thresholds (rows = the eligible rows scored)."""
    nx = np.bincount(date_pos, weights=sel_x.astype(float), minlength=n_dates)
    nb = np.bincount(date_pos, weights=sel_b3.astype(float), minlength=n_dates)
    ux = np.bincount(date_pos, weights=(sel_x & is_up).astype(float), minlength=n_dates)
    ub = np.bincount(date_pos, weights=(sel_b3 & is_up).astype(float), minlength=n_dates)
    rows = len(is_up)
    out: dict[str, Any] = {
        "coverage_x": float(sel_x.sum() / max(rows, 1)), "coverage_b3": float(sel_b3.sum() / max(rows, 1)),
        "dates_selected_only_by_x": int(np.sum((nx > 0) & (nb == 0))),
        "dates_selected_only_by_b3": int(np.sum((nb > 0) & (nx == 0))),
        "dates_selected_by_both": int(np.sum((nx > 0) & (nb > 0))),
        "calls_x": int(nx.sum()), "calls_b3": int(nb.sum())}
    if nx.sum() == 0 or nb.sum() == 0:
        out.update(status="ONE_SELECTOR_ABSTAINED_THROUGHOUT", precision_x=None, precision_b3=None,
                   difference_x_minus_b3=None, ci95=None, classification="INSUFFICIENT_EVIDENCE")
        return out
    w = weights.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (ux @ w) / (nx @ w) - (ub @ w) / (nb @ w)
    point = float(ux.sum() / nx.sum() - ub.sum() / nb.sum())
    lo, hi = se_interval(point, boot)
    out.update(status="OK", precision_x=float(ux.sum() / nx.sum()), precision_b3=float(ub.sum() / nb.sum()),
               difference_x_minus_b3=point, ci95=[lo, hi], classification=classify_lift(lo, hi))
    return out


def sign_flip_p(diff_by_date: Array, block: int, perms: int, rng: np.random.Generator) -> float:
    """Permutation p-value: within date blocks, randomly swap which selector is labelled X."""
    n_blocks = -(-len(diff_by_date) // block)
    padded = np.zeros(n_blocks * block)
    padded[: len(diff_by_date)] = diff_by_date
    sums = padded.reshape(n_blocks, block).sum(axis=1)
    signs = rng.choice([-1.0, 1.0], size=(perms, n_blocks))
    perm_stats = np.abs(signs @ sums)
    return float((1 + np.sum(perm_stats >= abs(sums.sum()))) / (1 + perms))


def validate_harness(
    date_pos: Array, n_dates: int, is_up: Array, score_b3: Array, k_by_date: Array,
    weights: Array, rng: np.random.Generator, reps: int = REPLICATES,
    perms: int = PERMUTATIONS, noise_scale: float = NOISE_SCALE,
) -> dict[str, Any]:
    """Equal-skill null, sign-flip check, identity and power (random-within-date vs B3)."""
    total = float(k_by_date.sum())
    w = weights.astype(float)
    denom_boot = k_by_date @ w
    sd = float(np.std(score_b3))
    n = len(score_b3)
    x1 = topk_batch(date_pos, score_b3[None, :] + noise_scale * sd * rng.standard_normal((reps, n)), k_by_date)
    x2 = topk_batch(date_pos, score_b3[None, :] + noise_scale * sd * rng.standard_normal((reps, n)), k_by_date)
    u1 = _sum_by_date(x1 & is_up[None, :], date_pos, n_dates)
    u2 = _sum_by_date(x2 & is_up[None, :], date_pos, n_dates)
    point = (u1.sum(axis=1) - u2.sum(axis=1)) / total
    boot = (u1 @ w - u2 @ w) / denom_boot[None, :]
    lo, hi = _interval(point, boot)
    reject = (lo > 0) | (hi < 0)
    flips = np.array([sign_flip_p(u1[i] - u2[i], BLOCK, perms, rng) < 0.05 for i in range(reps)])
    # identity
    ident = controlled(date_pos, n_dates, is_up, score_b3, score_b3, k_by_date, weights)
    # power: a random-within-date selector against B3 (a power check, not a false-positive rate)
    xr = topk_batch(date_pos, rng.random((reps, n)), k_by_date)
    ur = _sum_by_date(xr & is_up[None, :], date_pos, n_dates)
    sel_b = topk_mask(date_pos, score_b3, k_by_date)
    ub = np.bincount(date_pos, weights=(sel_b & is_up).astype(float), minlength=n_dates)
    p_r = (ur.sum(axis=1) - ub.sum()) / total
    boot_r = (ur @ w - (ub @ w)[None, :]) / denom_boot[None, :]
    lo_r, hi_r = _interval(p_r, boot_r)
    return {
        "replicates": reps, "noise_scale_sd_multiple": noise_scale, "block_days": BLOCK,
        "equal_skill_null": {"rejection_rate_two_sided": float(np.mean(reject)),
                             "rejection_rate_positive": float(np.mean(lo > 0)),
                             "within_2_to_9_percent": bool(0.02 <= float(np.mean(reject)) <= 0.09),
                             "sign_flip_permutation_rejection_rate": float(np.mean(flips)),
                             "mean_difference": float(np.mean(point))},
        "identity_b3_vs_b3": {"difference": ident["difference_x_minus_b3"], "ci95": ident["ci95"],
                              "classification": ident["classification"]},
        "power_random_within_date_vs_b3": {
            "b3_advantage_detected_rate": float(np.mean(hi_r < 0)),
            "mean_x_minus_b3": float(np.mean(p_r)),
            "note": "power, not a false-positive rate: B3 has skill, so a correct test should reject"},
    }


def bonferroni(alpha: float, comparisons: int) -> dict[str, float]:
    """Corrected level and the matching two-sided normal critical value."""
    if comparisons < 1:
        raise ValueError("comparisons must be at least 1")
    corrected = alpha / comparisons
    return {"alpha": alpha, "comparisons": float(comparisons), "alpha_corrected": corrected,
            "z_two_sided": NormalDist().inv_cdf(1 - corrected / 2)}
