"""Performance statistics on daily as-of equity curves. All curves are measured at D 00:15 UTC."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np

from ..evaluation import metrics as M

Array = np.ndarray[Any, Any]
ANN = 365.0
SHARPE_CAVEAT = ("daily Sharpe, annualised by sqrt(365): crypto trades every day; daily returns are "
                 "autocorrelated and heavy-tailed, so the ratio is a descriptive number, not a test "
                 "statistic, and is unreliable over 3.5 years")


def daily_returns(eq: Array) -> Array:
    prev = eq[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(prev > 0, eq[1:] / prev - 1.0, 0.0)
    return np.asarray(r)


def max_drawdown(eq: Array) -> tuple[float, int]:
    """(maximum drawdown as a negative fraction, longest underwater spell in days)."""
    peak = np.maximum.accumulate(eq)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0, eq / peak - 1.0, 0.0)
    longest = cur = 0
    for under in eq < peak:
        cur = cur + 1 if under else 0
        longest = max(longest, cur)
    return float(dd.min()), int(longest)


def to_date(day: int) -> date:
    return date(1970, 1, 1) + timedelta(days=int(day))


def summarise(eq: Array, days: Array, exposure: Array, trades: list[dict[str, Any]],
              totals: dict[str, float], capital: float, btc_above: Array | None) -> dict[str, Any]:
    r = daily_returns(eq)
    n = len(r)
    years = n / ANN
    total = float(eq[-1] / eq[0] - 1.0)
    ann = float((eq[-1] / eq[0]) ** (1.0 / years) - 1.0) if eq[-1] > 0 and years > 0 else -1.0
    mdd, dur = max_drawdown(eq)
    vol = float(np.std(r, ddof=1) * np.sqrt(ANN)) if n > 1 else 0.0
    downside = np.minimum(r, 0.0)
    dd_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(ANN))
    mean_ann = float(np.mean(r) * ANN)
    sharpe = float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(ANN)) if np.std(r, ddof=1) > 0 else None
    sortino = float(mean_ann / dd_dev) if dd_dev > 0 else None
    gross_pnl = float(eq[-1] - eq[0]) + totals["fees"]
    nets = np.array([t["net_return"] for t in trades]) if trades else np.array([])
    wins, losses = nets[nets > 0], nets[nets <= 0]
    payoff = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) and losses.mean() != 0 else None
    avg_eq = float(np.mean(eq))
    years_list = sorted({to_date(int(d)).year for d in days[1:]})
    yearly = {}
    for y in years_list:
        m = np.array([to_date(int(d)).year == y for d in days[1:]])
        yearly[str(y)] = {"return": float(np.prod(1.0 + r[m]) - 1.0), "days": int(m.sum()),
                          "max_drawdown": max_drawdown(np.concatenate([[1.0], np.cumprod(1.0 + r[m])]))[0]}
    regime: dict[str, Any] = {}
    if btc_above is not None:
        # return of day t uses the regime known at the start of the day (as-of at day t-1)
        prev_flag = btc_above[: n]
        for name, mask in (("BTC_ABOVE_MA200", prev_flag == 1), ("BTC_NOT_ABOVE_MA200", prev_flag == 0),
                           ("BTC_REGIME_UNAVAILABLE", prev_flag == -1)):
            if mask.sum():
                regime[name] = {"days": int(mask.sum()), "mean_daily_return": float(r[mask].mean()),
                                "annualised_arithmetic": float(r[mask].mean() * ANN),
                                "compounded_return": float(np.prod(1.0 + r[mask]) - 1.0)}
    return {
        "start_equity": float(eq[0]), "final_equity": float(eq[-1]), "net_return": total,
        "annualised_return": ann, "max_drawdown": mdd, "max_drawdown_duration_days": dur,
        "volatility_annualised": vol, "sortino": sortino, "sharpe_daily": sharpe,
        "sharpe_caveat": SHARPE_CAVEAT,
        "turnover_gross_traded_over_avg_equity": float(totals["gross_traded"] / avg_eq) if avg_eq > 0 else None,
        "turnover_per_year": float(totals["gross_traded"] / avg_eq / years) if avg_eq > 0 else None,
        "total_fees": totals["fees"], "total_slippage_cost": totals["slippage_cost"],
        "gross_pnl_before_fees": gross_pnl,
        "fees_share_of_gross_pnl": float(totals["fees"] / gross_pnl) if gross_pnl > 0 else None,
        "fees_share_note": None if gross_pnl > 0 else "gross P&L is not positive, the ratio is undefined",
        "exposure_mean": float(np.mean(exposure)),
        "time_in_market": float(np.mean(exposure > 1e-9)),
        "trades_closed": len(trades), "hit_rate": float((nets > 0).mean()) if len(nets) else None,
        "payoff_ratio": payoff, "worst_trade_net_return": float(nets.min()) if len(nets) else None,
        "mean_net_return_per_trade": float(nets.mean()) if len(nets) else None,
        "mean_gross_return_per_trade_mid": float(np.mean([t["gross_return_mid"] for t in trades]))
        if trades else None,
        "yearly": yearly, "by_btc_regime": regime, "fills": int(totals["fills"]),
    }


def paired_difference(ra: Array, rb: Array, block: int, reps: int, rng: np.random.Generator
                      ) -> dict[str, Any]:
    """Mean daily return difference a - b with a moving-block bootstrap over dates (evaluation_v1.1:
    point +- 1.96 bootstrap standard errors)."""
    delta = ra - rb
    t = len(delta)
    w = M.block_weights(t, block, reps, rng).astype(float)
    boot = (delta @ w) / t
    point = float(delta.mean())
    lo, hi = M.se_interval(point, boot)
    se = float(np.std(boot, ddof=1))
    return {"mean_daily_difference": point, "annualised_arithmetic_difference": point * ANN,
            "ci95_annualised": [lo * ANN, hi * ANN], "bootstrap_se_annualised": se * ANN,
            "block_days": block, "replicates": reps,
            "classification": "A_BETTER" if lo > 0 else "B_BETTER" if hi < 0 else "INSUFFICIENT_EVIDENCE",
            "days": t}


def percentile_within(value: float, sample: Array) -> float:
    """Share of the sample strictly below value plus half of the ties (0..1)."""
    return float((np.sum(sample < value) + 0.5 * np.sum(sample == value)) / len(sample))


def distribution(sample: Array) -> dict[str, float]:
    qs = np.quantile(sample, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": float(len(sample)), "mean": float(sample.mean()), "sd": float(sample.std(ddof=1)),
            "q05": float(qs[0]), "q25": float(qs[1]), "median": float(qs[2]), "q75": float(qs[3]),
            "q95": float(qs[4])}
