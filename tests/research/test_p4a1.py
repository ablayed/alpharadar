"""P4a.1 tests: T78-T80. Synthetic fixtures; T78 also checks the stored development labels."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.research.evaluation import compare as C
from src.research.evaluation import diagnostics as D
from src.research.evaluation import metrics as M
from src.research.history import valuation
from src.research.history.store import Layout
from src.research.targets import labels as L
from src.research.targets.panel import load_series

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "research"


# ---------------------------------------------------------------------------------------------
# T78: one endpoint rule
# ---------------------------------------------------------------------------------------------

def test_t78_label_endpoint_v2_codes_on_a_synthetic_series() -> None:
    day = 1000
    hours = np.arange((day - 5) * 24, (day + 30) * 24)
    hours = hours[~((hours >= (day + 7) * 24 - 40) & (hours < (day + 7) * 24))]  # 40-slot hole at t+7
    hours = hours[~((hours >= (day + 14) * 24 - 5) & (hours < (day + 14) * 24))]  # 5-slot hole at t+14
    close = np.arange(len(hours), dtype=float) + 1.0
    last = int(hours[-1])
    gap = valuation.label_endpoint_v2(hours, close, day, 7, last)
    assert gap["censor"] == "CENSORED_BY_GAP" and gap["price"] is None and gap["missing_hour_slots"] == 40
    short = valuation.label_endpoint_v2(hours, close, day, 14, last)
    assert short["status"] == "OBSERVED" and short["missing_hour_slots"] == 5 and short["price"] is not None
    assert valuation.label_endpoint_v2(hours, close, day, 31, last)["censor"] == "IMMATURE"
    ended = hours[hours < (day + 10) * 24]
    assert valuation.label_endpoint_v2(ended, close[: len(ended)], day, 28, last)["censor"] == \
        "CENSORED_END_OF_SERIES"
    assert valuation.label_endpoint_v2(hours, close, day - 100, 7, last)["censor"] == "NO_DATA"


def test_t78_v1_is_unchanged_and_deprecated() -> None:
    assert "DEPRECATED" in (valuation.label_endpoint.__doc__ or "")
    bars = [{"open_time_utc": i * 3_600_000, "close_time_utc": i * 3_600_000 + 3_599_999, "close": 10.0}
            for i in range(10)]
    assert valuation.label_endpoint(bars, 0, 5)["status"] == "OBSERVED"


@pytest.mark.skipif(not (DATA / "labels" / "labels_v1.parquet").exists(), reason="no development labels")
def test_t78_label_endpoint_v2_reproduces_every_endpoint_and_code_in_labels_v1() -> None:
    d = L.load_labels(DATA / "labels" / "labels_v1.parquet")
    layout = Layout(DATA)
    last_global = max(s.last_hour for s in (load_series(layout, "BTCUSDT"),) if s)
    mismatches = 0
    checked = 0
    for symbol in sorted(set(d["symbol"].tolist())):
        series = load_series(layout, symbol)
        assert series is not None
        idx = np.nonzero(d["symbol"] == symbol)[0]
        for i in idx:
            got = valuation.label_endpoint_v2(series.hours, series.close, int(d["day"][i]),
                                              int(d["horizon"][i]), last_global)
            price = d["end_price"][i]
            same = (got["censor"] == L.CENSOR_CODES[int(d["censor"][i])]
                    and got["end_hour"] == int(d["end_hour"][i])
                    and ((got["price"] is None and np.isnan(price))
                         or (got["price"] is not None and got["price"] == price)))
            mismatches += 0 if same else 1
            checked += 1
    assert checked == len(d["day"]) and mismatches == 0


# ---------------------------------------------------------------------------------------------
# T79: X-vs-B3 harness
# ---------------------------------------------------------------------------------------------

def fixture(T: int, per_date: int, skill: float, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    date_pos = np.repeat(np.arange(T), per_date)
    latent = rng.standard_normal(T * per_date)
    date_effect = rng.uniform(-0.5, 0.5, T)[date_pos]
    is_up = rng.random(T * per_date) < 1 / (1 + np.exp(-(-1.0 + date_effect + skill * latent)))
    return {"date_pos": date_pos, "is_up": is_up, "score_b3": latent + 0.5 * rng.standard_normal(len(latent)),
            "T": T, "k": np.full(T, 3.0)}


def test_t79_b3_against_itself_is_exactly_zero_with_a_zero_width_interval() -> None:
    f = fixture(120, 12, 0.8, 1)
    w = M.block_weights(f["T"], 28, 100, np.random.default_rng(2))
    with np.errstate(all="raise"):
        out = C.controlled(f["date_pos"], f["T"], f["is_up"], f["score_b3"], f["score_b3"], f["k"], w)
        nat = C.natural(f["date_pos"], f["T"], f["is_up"], f["score_b3"] > 0.5, f["score_b3"] > 0.5, w)
    assert out["difference_x_minus_b3"] == 0.0 and out["ci95"] == [0.0, 0.0]
    assert out["classification"] == "INSUFFICIENT_EVIDENCE"
    assert nat["difference_x_minus_b3"] == 0.0 and nat["dates_selected_only_by_x"] == 0
    assert C.controlled(f["date_pos"], f["T"], f["is_up"], f["score_b3"], f["score_b3"],
                        np.zeros(f["T"]), w)["status"] == "NO_CALLS"


def test_t79_two_equal_skill_noisy_copies_reject_at_about_alpha() -> None:
    f = fixture(200, 15, 0.8, 3)
    w = M.block_weights(f["T"], 28, 300, np.random.default_rng(4))
    out = C.validate_harness(f["date_pos"], f["T"], f["is_up"], f["score_b3"], f["k"], w,
                             np.random.default_rng(5), reps=1000, perms=500)
    null = out["equal_skill_null"]
    assert 0.02 <= null["rejection_rate_two_sided"] <= 0.09, null
    assert 0.02 <= null["sign_flip_permutation_rejection_rate"] <= 0.09, null
    assert abs(null["mean_difference"]) < 0.01
    assert out["identity_b3_vs_b3"] == {"difference": 0.0, "ci95": [0.0, 0.0],
                                        "classification": "INSUFFICIENT_EVIDENCE"}


def test_t79_power_against_a_random_selector_rises_with_sample_size() -> None:
    rates = []
    for T in (10, 40, 400):
        f = fixture(T, 15, 0.45, 7)
        w = M.block_weights(T, 28, 300, np.random.default_rng(8))
        out = C.validate_harness(f["date_pos"], T, f["is_up"], f["score_b3"], f["k"], w,
                                 np.random.default_rng(9), reps=300, perms=100)
        rates.append(out["power_random_within_date_vs_b3"]["b3_advantage_detected_rate"])
    assert rates[0] < rates[1] < rates[2] and rates[2] > 0.5, rates


def test_t79_natural_policy_reports_dates_selected_by_only_one_selector() -> None:
    date_pos = np.repeat(np.arange(4), 3)
    is_up = np.array([1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0], dtype=bool)
    sel_x = np.zeros(12, dtype=bool)
    sel_b = np.zeros(12, dtype=bool)
    sel_x[[0, 3]] = True   # dates 0 and 1
    sel_b[[3, 6, 9]] = True  # dates 1, 2, 3
    w = M.block_weights(4, 2, 50, np.random.default_rng(1))
    out = C.natural(date_pos, 4, is_up, sel_x, sel_b, w)
    assert out["dates_selected_only_by_x"] == 1 and out["dates_selected_only_by_b3"] == 2
    assert out["dates_selected_by_both"] == 1 and out["coverage_x"] == pytest.approx(2 / 12)
    assert out["precision_x"] == 1.0 and out["precision_b3"] == pytest.approx(2 / 3)
    abstain = C.natural(date_pos, 4, is_up, np.zeros(12, dtype=bool), sel_b, w)
    assert abstain["status"] == "ONE_SELECTOR_ABSTAINED_THROUGHOUT" and abstain["difference_x_minus_b3"] is None


def test_t79_controlled_selection_uses_the_same_k_per_date() -> None:
    f = fixture(100, 10, 1.0, 11)
    sel_x = C.topk_mask(f["date_pos"], np.random.default_rng(0).random(len(f["is_up"])), f["k"])
    sel_b = C.topk_mask(f["date_pos"], f["score_b3"], f["k"])
    assert np.array_equal(np.bincount(f["date_pos"], weights=sel_x), np.bincount(f["date_pos"], weights=sel_b))
    assert C.bonferroni(0.05, 42)["alpha_corrected"] == pytest.approx(0.05 / 42)
    with pytest.raises(ValueError):
        C.bonferroni(0.05, 0)


# ---------------------------------------------------------------------------------------------
# T80: MDE consistency
# ---------------------------------------------------------------------------------------------

def test_t80_consistency_row_on_a_fixture_with_known_variance() -> None:
    rng = np.random.default_rng(0)
    boot = rng.normal(0.01, 0.01, 200_000)
    row = D.consistency_row("cell", 0.01, boot, rng.normal(0.3, 0.03, 200_000), 0.028, 40, 500)
    assert row["bootstrap_se_paired_lift"] == pytest.approx(0.01, rel=0.02)
    assert row["z2_8_x_se"] == pytest.approx(0.028, rel=0.02)
    assert abs(row["relative_difference"]) < 0.05 and not row["flag_mde_differs_over_15pct"]
    assert abs(row["paired_lift_skewness"]) < 0.05 and abs(row["quantile_asymmetry"]) < 0.02
    assert not row["flag_abs_skewness_over_0_5"]
    assert row["pairing_gain_se_ratio"] == pytest.approx(3.0, rel=0.05)


def test_t80_flags_a_skewed_distribution_and_a_mismatched_mde() -> None:
    rng = np.random.default_rng(1)
    skewed = rng.exponential(0.01, 200_000)  # skewness 2
    row = D.consistency_row("cell", float(skewed.mean()), skewed, rng.normal(0.3, 0.03, 1000), 0.05, 30, 300)
    assert row["paired_lift_skewness"] == pytest.approx(2.0, abs=0.15)
    assert row["flag_abs_skewness_over_0_5"] and row["quantile_asymmetry"] > 0.2
    assert row["flag_mde_differs_over_15pct"]  # 2.8 x 0.01 = 0.028 vs 0.05
    assert D.skewness(np.array([1.0, 1.0])) == 0.0
    assert D.quantile_asymmetry(0.0, np.zeros(10)) == 0.0
