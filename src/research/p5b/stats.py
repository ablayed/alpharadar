"""Performance metrics, the paired daily-log-return B13 statistic and the mechanical B14 selection.

One bootstrap implementation serves both the final candidate comparisons and the tests: it
resamples the paired daily net log-return differences on the simulator's real, contiguous daily
equity-date axis (never Mondays, trade dates or non-zero-return days).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm  # type: ignore[import-untyped]

from ..evaluation import metrics as M
from .engine import IntegrityError

F64 = npt.NDArray[np.float64]
ANNUALISE = 365.0
BLOCK_DAYS = 14
REPLICATES = 1000
SEED = 20260303
Z95 = 1.959964
MDD_ALLOWANCE = 0.05
TIE_TOL = 1e-12
SE_FLOOR = 1e-12   # an SE at float-noise level is a degenerate (non-positive) SE


def day_to_date(day: int) -> date:
    return date(1970, 1, 1) + timedelta(days=int(day))


def log_returns(equity: F64) -> F64:
    """Daily net log returns. Zero, negative or non-finite equity is an integrity failure."""
    eq = np.asarray(equity, dtype=np.float64)
    if len(eq) < 2 or not np.isfinite(eq).all() or (eq <= 0).any():
        raise IntegrityError("equity must be finite and strictly positive for every daily mark")
    return np.asarray(np.diff(np.log(eq)), dtype=np.float64)


def max_drawdown_fraction(equity: F64) -> float:
    """B12: max(1 - equity_t / running peak) on daily marks, initial anchor included (0.2 = 20%)."""
    eq = np.asarray(equity, dtype=np.float64)
    if len(eq) == 0 or not np.isfinite(eq).all() or (eq <= 0).any():
        raise IntegrityError("drawdown needs finite positive equity")
    return float(np.max(1.0 - eq / np.maximum.accumulate(eq)))


def assert_contiguous_days(days: npt.NDArray[np.int64]) -> None:
    d = np.asarray(days, dtype=np.int64)
    if len(d) < 2 or not np.array_equal(np.diff(d), np.ones(len(d) - 1, dtype=np.int64)):
        raise ValueError("the bootstrap axis must be the contiguous daily equity-date axis; "
                         "missing dates are never compacted")


def bootstrap_weights(n_dates: int, block: int = BLOCK_DAYS, reps: int = REPLICATES,
                      seed: int = SEED) -> F64:
    """Moving-block resample counts (frozen evaluation_v1.1 implementation), date positions x reps."""
    if n_dates < block:
        raise ValueError("fewer dates than one block")
    return np.asarray(M.block_weights(n_dates, block, reps, np.random.default_rng(seed)))


def paired_b13(candidate_equity: F64, reference_equity: F64, days: npt.NDArray[np.int64],
               weights: F64 | None = None, block: int = BLOCK_DAYS, reps: int = REPLICATES,
               seed: int = SEED) -> dict[str, Any]:
    """B13 = mean(d_t) * 365 with d_t = candidate daily log return - reference daily log return."""
    assert_contiguous_days(days)
    if not (len(candidate_equity) == len(reference_equity) == len(days)):
        raise ValueError("candidate, reference and day axes must have equal length")
    d = log_returns(candidate_equity) - log_returns(reference_equity)   # d_t on days[1:]
    n = len(d)
    w = bootstrap_weights(n, block, reps, seed) if weights is None else weights
    if w.shape != (n, w.shape[1]):
        raise ValueError("bootstrap weights do not match the return axis")
    boot = (d @ w.astype(np.float64)) / n
    point = float(d.mean())
    se = float(np.std(boot, ddof=1))
    b13 = point * ANNUALISE
    se_ann = se * ANNUALISE
    if not math.isfinite(se_ann) or se_ann <= SE_FLOOR:
        p, diag = 1.0, "NON_POSITIVE_OR_NON_FINITE_SE"
    else:
        p, diag = float(norm.sf(b13 / se_ann)), None
    lo = b13 - Z95 * se_ann if math.isfinite(se_ann) else float("nan")
    hi = b13 + Z95 * se_ann if math.isfinite(se_ann) else float("nan")
    return {"b13": b13, "mean_daily_log_difference": point, "bootstrap_se_annualised": se_ann,
            "ci95_low": lo, "ci95_high": hi, "p_one_sided_reference": p, "p_diagnostic": diag,
            "percentile_ci95_low": float(np.quantile(boot, 0.025) * ANNUALISE),
            "percentile_ci95_high": float(np.quantile(boot, 0.975) * ANNUALISE),
            "n_days": int(n), "first_return_date": day_to_date(int(days[1])).isoformat(),
            "last_return_date": day_to_date(int(days[-1])).isoformat(), "block_days": block,
            "replicates": reps, "seed": seed}


def performance(equity: F64, days: npt.NDArray[np.int64], totals: dict[str, float]
                ) -> dict[str, Any]:
    eq = np.asarray(equity, dtype=np.float64)
    ret = np.diff(eq) / eq[:-1]
    n = len(ret)
    years = n / ANNUALISE
    total = float(eq[-1] / eq[0] - 1.0)
    sd = float(np.std(ret, ddof=1))
    avg_eq = float(np.mean(eq))
    gross = float(totals["gross_traded"])
    return {"start_equity": float(eq[0]), "final_equity": float(eq[-1]), "total_net_return": total,
            "cagr": float((eq[-1] / eq[0]) ** (1.0 / years) - 1.0),
            "volatility_annualised": sd * math.sqrt(ANNUALISE),
            "max_drawdown": max_drawdown_fraction(eq),
            "sharpe_rf0": float(np.mean(ret) / sd * math.sqrt(ANNUALISE)) if sd > 0 else float("nan"),
            "turnover_gross_over_avg_equity": gross / avg_eq,
            "turnover_per_year": gross / avg_eq / years, "gross_traded": gross,
            "fees_paid": float(totals["fees"]), "slippage_cost": float(totals["slippage_cost"]),
            "total_trading_cost": float(totals["fees"] + totals["slippage_cost"]),
            "fills": int(totals["fills"]), "return_days": int(n)}


def yearly(equity: F64, days: npt.NDArray[np.int64]) -> list[dict[str, Any]]:
    """Calendar-year return and max drawdown; each year starts from the prior year-end mark."""
    eq = np.asarray(equity, dtype=np.float64)
    years = np.array([day_to_date(int(d)).year for d in days])
    out = []
    for year in sorted(set(years[1:].tolist())):
        idx = np.flatnonzero(years == year)
        start = max(int(idx[0]) - 1, 0)
        seg = eq[start:int(idx[-1]) + 1]
        out.append({"year": int(year), "days": int(len(seg) - 1),
                    "return": float(seg[-1] / seg[0] - 1.0), "max_drawdown": max_drawdown_fraction(seg)})
    return out


def percentile_within(value: float, sample: F64) -> float:
    return float((np.sum(sample < value) + 0.5 * np.sum(sample == value)) / len(sample))


def describe(sample: F64) -> dict[str, float]:
    qs = np.quantile(sample, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": float(len(sample)), "mean": float(sample.mean()), "sd": float(sample.std(ddof=1)),
            "min": float(sample.min()), "q05": float(qs[0]), "q25": float(qs[1]),
            "median": float(qs[2]), "q75": float(qs[3]), "q95": float(qs[4]), "max": float(sample.max())}


# --------------------------------------------------------------------------- B14 selection
@dataclass(frozen=True)
class Contender:
    candidate: str          # TB1 ... TB6
    valid: bool
    degenerate: bool
    max_drawdown: float
    b13: float
    turnover: float

    @property
    def number(self) -> int:
        return int(self.candidate[2:])


def eligibility(rows: list[Contender], btc_trend_max_drawdown: float) -> list[dict[str, Any]]:
    limit = btc_trend_max_drawdown + MDD_ALLOWANCE
    out = []
    for row in rows:
        reasons = []
        if not row.valid:
            reasons.append("INVALID_RUN")
        if row.degenerate:
            reasons.append("DEGENERATE")
        if not (row.max_drawdown <= limit + TIE_TOL):
            reasons.append("MAX_DRAWDOWN_ABOVE_BTC_TREND_PLUS_5PP")
        out.append({"candidate": row.candidate, "eligible": not reasons, "reasons": reasons,
                    "max_drawdown": row.max_drawdown, "drawdown_limit": limit, "b13": row.b13,
                    "turnover": row.turnover})
    return out


def select_candidate(rows: list[Contender], btc_trend_max_drawdown: float) -> dict[str, Any]:
    """Highest B13 among eligible; ties -> lower turnover -> lower candidate number."""
    table = eligibility(rows, btc_trend_max_drawdown)
    by_id = {r.candidate: r for r in rows}
    eligible = [by_id[t["candidate"]] for t in table if t["eligible"]]
    if not eligible:
        return {"selected": None, "status": "NO_ELIGIBLE_TRACK_B_CANDIDATE", "table": table,
                "tie_break_used": None}
    best = max(r.b13 for r in eligible)
    tied = [r for r in eligible if abs(r.b13 - best) <= TIE_TOL]
    used = None
    if len(tied) > 1:
        low = min(r.turnover for r in tied)
        used = "LOWER_TURNOVER"
        tied = [r for r in tied if abs(r.turnover - low) <= TIE_TOL]
        if len(tied) > 1:
            used = "LOWER_CANDIDATE_NUMBER"
    winner = min(tied, key=lambda r: r.number)
    return {"selected": winner.candidate, "status": "SELECTED", "table": table, "tie_break_used": used}
