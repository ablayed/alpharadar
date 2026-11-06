"""T135 (mechanical selection), T140 (paired bootstrap indexing) and the statistic helpers."""
from __future__ import annotations

import numpy as np
import pytest

from src.research.p5b import engine as E
from src.research.p5b import stats as S


def c(name: str, b13: float, mdd: float = 0.30, turnover: float = 2.0, valid: bool = True,
      degenerate: bool = False) -> S.Contender:
    return S.Contender(name, valid, degenerate, mdd, b13, turnover)


# ----------------------------------------------------------------------------- T135
def test_t135_each_eligibility_condition_and_the_drawdown_boundary() -> None:
    base = 0.30
    rows = [c("TB1", 0.9, valid=False), c("TB2", 0.8, degenerate=True), c("TB3", 0.7, mdd=base + 0.05 + 1e-6),
            c("TB4", 0.6, mdd=base + 0.05), c("TB5", 0.5, mdd=base + 0.05 - 1e-6), c("TB6", 0.4, mdd=0.1)]
    table = {t["candidate"]: t for t in S.eligibility(rows, base)}
    assert table["TB1"]["reasons"] == ["INVALID_RUN"]
    assert table["TB2"]["reasons"] == ["DEGENERATE"]
    assert table["TB3"]["reasons"] == ["MAX_DRAWDOWN_ABOVE_BTC_TREND_PLUS_5PP"]
    assert table["TB4"]["eligible"] and table["TB5"]["eligible"] and table["TB6"]["eligible"]
    result = S.select_candidate(rows, base)
    assert result["selected"] == "TB4"                      # highest B13 among the eligible, boundary included


def test_t135_ties_lower_turnover_then_candidate_number() -> None:
    rows = [c("TB2", 0.5, turnover=3.0), c("TB3", 0.5, turnover=2.0), c("TB5", 0.5, turnover=2.0)]
    result = S.select_candidate(rows, 0.3)
    assert result["selected"] == "TB3" and result["tie_break_used"] == "LOWER_CANDIDATE_NUMBER"
    only_turnover = S.select_candidate([c("TB2", 0.5, turnover=3.0), c("TB3", 0.5, turnover=2.0)], 0.3)
    assert only_turnover["selected"] == "TB3" and only_turnover["tie_break_used"] == "LOWER_TURNOVER"
    clear = S.select_candidate([c("TB2", 0.5), c("TB6", 0.6)], 0.3)
    assert clear["selected"] == "TB6" and clear["tie_break_used"] is None


def test_t135_negative_b13_is_still_selected_when_it_is_the_best_eligible() -> None:
    result = S.select_candidate([c("TB1", -0.2), c("TB2", -0.1)], 0.3)
    assert result["selected"] == "TB2"                      # selection is mechanical, not a profit test


def test_t135_no_eligible_candidate_records_the_status_and_no_fallback() -> None:
    rows = [c("TB1", 0.9, degenerate=True), c("TB2", 0.8, mdd=0.9), c("TB3", 0.7, valid=False)]
    result = S.select_candidate(rows, 0.3)
    assert result["selected"] is None and result["status"] == "NO_ELIGIBLE_TRACK_B_CANDIDATE"
    assert not any(t["eligible"] for t in result["table"])


# ----------------------------------------------------------------------------- T140
def sparse_equities(n: int = 400, seed: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    days = np.arange(19000, 19000 + n + 1, dtype=np.int64)
    move = np.where(rng.random(n) < 0.2, rng.normal(0.004, 0.02, n), 0.0)   # 80% zero-return days
    ref = np.where(rng.random(n) < 0.3, rng.normal(0.001, 0.03, n), 0.0)
    cand = 1000.0 * np.exp(np.r_[0.0, np.cumsum(move)])
    base = 1000.0 * np.exp(np.r_[0.0, np.cumsum(ref)])
    return cand, base, days


def test_t140_blocks_live_on_the_complete_daily_axis() -> None:
    cand, base, days = sparse_equities()
    full = S.paired_b13(cand, base, days)
    assert full["n_days"] == len(days) - 1 == 400
    assert full["block_days"] == 14 and full["replicates"] == 1000 and full["seed"] == 20260303
    d = S.log_returns(cand) - S.log_returns(base)
    assert (S.log_returns(cand) == 0).sum() > 250            # many zero-return days stay in the axis
    assert full["b13"] == pytest.approx(float(d.mean()) * 365)
    # Removing zero-return days changes the index axis, so the same test must refuse it.
    keep = np.r_[True, S.log_returns(cand) != 0]
    with pytest.raises(ValueError, match="contiguous"):
        S.paired_b13(cand[keep], base[keep], days[keep])
    compact_weights = S.bootstrap_weights(int(keep.sum()) - 1)
    full_weights = S.bootstrap_weights(400)
    assert compact_weights.shape != full_weights.shape       # a different index, hence a different test
    forced = (d[keep[1:]] @ compact_weights) / compact_weights.shape[0]
    assert abs(float(np.std(forced, ddof=1)) * 365 - full["bootstrap_se_annualised"]) > 1e-6


def test_t140_same_weights_for_every_candidate_and_deterministic_seed() -> None:
    cand, base, days = sparse_equities()
    w = S.bootstrap_weights(400)
    assert np.array_equal(w, S.bootstrap_weights(400))
    assert S.paired_b13(cand, base, days, w) == S.paired_b13(cand, base, days)
    assert np.all(w.sum(axis=0) == 400)                      # each replicate resamples exactly n dates


def test_b13_matches_a_known_drift_and_reports_degenerate_se() -> None:
    n = 300
    days = np.arange(20000, 20000 + n + 1, dtype=np.int64)
    base = np.full(n + 1, 1000.0)
    cand = 1000.0 * np.exp(0.001 * np.arange(n + 1))
    result = S.paired_b13(cand, base, days)
    assert result["b13"] == pytest.approx(0.001 * 365)
    assert result["p_one_sided_reference"] == 1.0 and result["p_diagnostic"] == "NON_POSITIVE_OR_NON_FINITE_SE"
    rng = np.random.default_rng(1)
    noisy = 1000.0 * np.exp(np.cumsum(np.r_[0.0, rng.normal(0.003, 0.01, n)]))
    r = S.paired_b13(noisy, base, days)
    assert r["p_diagnostic"] is None and 0 < r["p_one_sided_reference"] < 0.5
    assert r["ci95_low"] < r["b13"] < r["ci95_high"]


def test_log_returns_refuse_invalid_equity() -> None:
    with pytest.raises(E.IntegrityError):
        S.log_returns(np.array([100.0, 0.0, 50.0]))
    with pytest.raises(E.IntegrityError):
        S.log_returns(np.array([100.0, np.nan]))
    with pytest.raises(E.IntegrityError):
        S.max_drawdown_fraction(np.array([100.0, -1.0]))


def test_max_drawdown_is_a_nonnegative_fraction_including_the_anchor() -> None:
    assert S.max_drawdown_fraction(np.array([100.0, 120.0, 60.0, 90.0])) == pytest.approx(0.5)
    assert S.max_drawdown_fraction(np.array([100.0, 80.0, 70.0])) == pytest.approx(0.3)   # anchor is the peak
    assert S.max_drawdown_fraction(np.array([100.0, 110.0])) == 0.0


def test_performance_and_yearly_identities() -> None:
    days = np.arange(19358, 19358 + 366, dtype=np.int64)      # 2023-01-01 .. 2024-01-01
    eq = 2000.0 * np.exp(np.linspace(0.0, 0.2, len(days)))
    totals = {"fees": 10.0, "slippage_cost": 5.0, "gross_traded": 4000.0, "fills": 4.0}
    perf = S.performance(eq, days, totals)
    assert perf["total_net_return"] == pytest.approx(np.exp(0.2) - 1.0)
    assert perf["total_trading_cost"] == 15.0 and perf["max_drawdown"] == 0.0
    years = S.yearly(eq, days)
    assert [y["year"] for y in years] == [2023, 2024]
    assert np.prod([1 + y["return"] for y in years]) == pytest.approx(eq[-1] / eq[0])
