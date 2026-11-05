"""Pre-registered P5A component inference and multiplicity helpers."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import beta, norm  # type: ignore[import-untyped]


def component_p(lift: float, bootstrap: np.ndarray[Any, Any]) -> dict[str, Any]:
    """C4 one-sided normal p-value using the registered bootstrap standard error."""
    values = np.asarray(bootstrap, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if len(finite) < 2:
        return {"lift": float(lift), "bootstrap_se": float("nan"), "p": 1.0,
                "diagnostic": "INVALID_SE"}
    se = float(np.std(finite, ddof=1))
    if not np.isfinite(se):
        diagnostic = "INVALID_SE"
        p = 1.0
    elif se == 0:
        diagnostic = "DEGENERATE_SE"
        p = 1.0
    else:
        diagnostic = None
        p = float(norm.sf(float(lift) / se)) if np.isfinite(lift) else 1.0
    return {"lift": float(lift), "bootstrap_se": se, "p": p, "diagnostic": diagnostic}


def holm(p_values: list[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Holm step-down adjusted p-values and rejection flags, stable under ties."""
    if not p_values or any(not np.isfinite(p) or p < 0 or p > 1 for p in p_values):
        raise ValueError("Holm requires a non-empty family of finite p-values in [0, 1]")
    m = len(p_values)
    order = np.argsort(np.asarray(p_values), kind="stable")
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[int(idx)]))
        adjusted[int(idx)] = running
    return [{"p_holm": float(adjusted[i]), "reject": bool(adjusted[i] <= alpha)}
            for i in range(m)]


def clopper_pearson(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    if n <= 0 or k < 0 or k > n:
        raise ValueError("invalid binomial counts")
    tail = (1.0 - confidence) / 2.0
    low = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1.0 - tail, k + 1, n - k))
    return low, high


def p95_decision_consistent(lift: float, se: float) -> bool:
    """T129: away from boundary, one-sided p and descriptive two-sided 95% CI agree."""
    if not np.isfinite(lift) or not np.isfinite(se) or se <= 0:
        raise ValueError("requires positive finite lift and standard error")
    # A two-sided 95% interval corresponds to a one-sided tail of 0.025.
    p_reject = norm.sf(lift / se) < 0.025
    interval_reject = lift - 1.959964 * se > 0
    if abs(lift / se - 1.959964) < 1e-6:
        return True
    return bool(p_reject == interval_reject)
