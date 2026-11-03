"""Statistical baselines B0-B3, refit per fold on train only (evaluation_v1).

B0 always-UP diagnostic; B1 unconditional class frequencies; B2 regime-conditioned frequencies
(BTC above/below its 200-day average x BTC 30-day volatility tercile; cut points from train only);
B3 compact multinomial logistic regression (L2, C chosen on selection only) on 28-day return,
90-day return and 28-day return / sigma_past, scaled with train-only statistics.

Calibration order, with no outcome reused: fit on train; choose C on selection; fit the
temperature on calibration; set the coverage thresholds as quantiles of the calibrated P(UP)
*scores* of the calibration rows (no outcomes); freeze; score test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

Array = np.ndarray[Any, Any]
CLASSES = 3
UP = 2
C_GRID = (0.01, 0.1, 1.0, 10.0)
COVERAGES = (0.05, 0.10, 0.20)
EPS = 1e-12
FEATURES = ("r28", "r90", "z28")


def softmax(z: Array) -> Array:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return np.asarray(e / e.sum(axis=1, keepdims=True))


def log_loss(p: Array, y: Array) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))))


def frequencies(y: Array, alpha: float = 1.0) -> Array:
    """Class frequencies with add-alpha smoothing (so no class has probability zero)."""
    counts = np.bincount(y, minlength=CLASSES).astype(float) + alpha
    return np.asarray(counts / counts.sum())


def b0_predict(n: int) -> Array:
    p = np.zeros((n, CLASSES))
    p[:, UP] = 1.0
    return p


@dataclass(frozen=True)
class B2Model:
    cuts: tuple[float, float]
    tables: dict[int, Array]
    fallback: Array

    def cell(self, above: Array, vol: Array) -> Array:
        tercile = np.digitize(vol, self.cuts)  # 0,1,2
        return np.asarray(above.astype(int) * 3 + tercile)

    def predict(self, above: Array, vol: Array) -> Array:
        cells = self.cell(above, vol)
        out = np.empty((len(cells), CLASSES))
        for i, c in enumerate(cells):
            out[i] = self.tables.get(int(c), self.fallback)
        return out


def fit_b2(above: Array, vol: Array, y: Array, train_dates: Array, train_date_vol: Array) -> B2Model:
    """Tercile cut points come from the BTC volatility of the *train dates* only."""
    cuts = (float(np.quantile(train_date_vol, 1 / 3)), float(np.quantile(train_date_vol, 2 / 3)))
    model = B2Model(cuts, {}, frequencies(y))
    cells = model.cell(above, vol)
    tables = {int(c): frequencies(y[cells == c]) for c in np.unique(cells)}
    del train_dates
    return B2Model(cuts, tables, model.fallback)


@dataclass(frozen=True)
class B3Model:
    mean: Array
    std: Array
    weights: Array   # (features + 1, CLASSES); last row is the intercept
    c: float
    temperature: float = 1.0

    def logits(self, x: Array) -> Array:
        z = (x - self.mean) / self.std
        return np.asarray(np.hstack([z, np.ones((len(z), 1))]) @ self.weights)

    def predict_raw(self, x: Array) -> Array:
        return softmax(self.logits(x))

    def predict_calibrated(self, x: Array) -> Array:
        return softmax(self.logits(x) / self.temperature)


def fit_logistic(x: Array, y: Array, c: float, w0: Array | None = None, iters: int = 40) -> Array:
    """Multinomial logistic regression, mean NLL + ||W||^2 / (2 C n), intercept unpenalised,
    damped Newton. ``x`` is already scaled."""
    n, d = x.shape
    xb = np.hstack([x, np.ones((n, 1))])
    onehot = np.eye(CLASSES)[y]
    w = np.zeros((d + 1, CLASSES)) if w0 is None else w0.copy()
    reg = np.ones((d + 1, CLASSES)) / (c * n)
    reg[-1, :] = 0.0

    def objective(wm: Array) -> float:
        p = softmax(xb @ wm)
        return float(-np.mean(np.log(np.clip(p[np.arange(n), y], EPS, 1.0))) + 0.5 * np.sum(reg * wm * wm))

    current = objective(w)
    for _ in range(iters):
        p = softmax(xb @ w)
        grad = xb.T @ (p - onehot) / n + reg * w
        s = np.einsum("ik,kl->ikl", p, np.eye(CLASSES)) - np.einsum("ik,il->ikl", p, p)
        h = np.einsum("ikl,ia,ib->kalb", s, xb, xb, optimize=True) / n
        h = h.reshape((CLASSES * (d + 1), CLASSES * (d + 1)))
        # w is stored (feature, class); flatten as (class, feature) to match the Hessian layout
        g = grad.T.reshape(-1)
        h = h + np.diag((reg.T.reshape(-1)) + 1e-6)
        step = np.linalg.solve(h, g).reshape((CLASSES, d + 1)).T
        t = 1.0
        while t > 1e-6:
            cand = w - t * step
            val = objective(cand)
            if val <= current:
                break
            t /= 2
        else:
            break
        improved = current - val
        w, current = cand, val
        if improved < 1e-10:
            break
    return w


def fit_temperature(logits: Array, y: Array) -> float:
    """Scalar temperature minimising the calibration-window log loss (grid + refinement)."""
    def loss(t: float) -> float:
        return log_loss(softmax(logits / t), y)

    grid = np.exp(np.linspace(np.log(0.25), np.log(50.0), 81))
    best = float(grid[int(np.argmin([loss(float(t)) for t in grid]))])
    lo, hi = best / 1.1, best * 1.1
    for _ in range(40):  # golden section
        a = hi - (hi - lo) / 1.618
        b = lo + (hi - lo) / 1.618
        if loss(a) < loss(b):
            hi = b
        else:
            lo = a
    return float((lo + hi) / 2)


def fit_b3(
    x_train: Array, y_train: Array, x_sel: Array, y_sel: Array, x_cal: Array, y_cal: Array
) -> tuple[B3Model, dict[str, Any]]:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1.0
    zt = (x_train - mean) / std
    zs = (x_sel - mean) / std
    best_c, best_loss, best_w, w0 = C_GRID[0], np.inf, None, None
    trials: dict[str, float] = {}
    for c in C_GRID:
        w = fit_logistic(zt, y_train, c, w0)
        w0 = w
        model = B3Model(mean, std, w, c)
        loss = log_loss(model.predict_raw(x_sel), y_sel)
        trials[str(c)] = loss
        if loss < best_loss:
            best_c, best_loss, best_w = c, loss, w
    del zs
    assert best_w is not None
    base = B3Model(mean, std, best_w, best_c)
    temperature = fit_temperature(base.logits(x_cal), y_cal)
    return B3Model(mean, std, best_w, best_c, temperature), {
        "c_selection_log_loss": trials, "chosen_c": best_c, "temperature": temperature}


def coverage_thresholds(cal_scores: Array) -> dict[float, float]:
    """Thresholds at coverage 5%, 10%, 20% as quantiles of the calibrated P(UP) *scores* of the
    calibration rows. No outcome is used."""
    return {cov: float(np.quantile(cal_scores, 1.0 - cov, method="higher")) for cov in COVERAGES}


@dataclass
class FoldFit:
    """Everything frozen for one fold, per target definition."""

    b1: Array = field(default_factory=lambda: np.zeros(CLASSES))
    b2: B2Model | None = None
    b3: B3Model | None = None
    info: dict[str, Any] = field(default_factory=dict)
    thresholds: dict[str, dict[float, float]] = field(default_factory=dict)
