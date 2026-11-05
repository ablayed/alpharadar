from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from src.research.features.features_v1 import NAMES, _eligible_percentile_rank, _ratio_log
from src.research.targets import panel
from src.research.validation import holdout as H


def test_t120_feature_names_and_eligible_average_tie_ranks() -> None:
    protocol = json.loads(Path("artifacts/p5/track_a_protocol_v1.json").read_text("utf-8"))
    assert list(NAMES) == protocol["features"]["names"]
    ranks = _eligible_percentile_rank(np.array([4.0, 4.0, 1.0, 99.0]),
                                      np.array([True, True, True, False]))
    np.testing.assert_allclose(ranks[:3], [5 / 6, 5 / 6, 1 / 3])
    assert np.isnan(ranks[3])


def test_t120_features_reuse_b3_reference_rows() -> None:
    features_path = Path("data/research/features/features_v1.parquet")
    labels_path = Path("data/research/labels/labels_v1.parquet")
    if not features_path.exists():
        return
    features_table = pq.read_table(features_path, columns=["day", "symbol", "log_return_28d",
                                                           "log_return_90d", "return_28d_over_sigma_past"])
    labels_table = pq.read_table(labels_path, columns=["day", "symbol", "horizon", "r28", "r90", "z28"])
    labels_table = labels_table.filter(pc.equal(labels_table["horizon"], 14))
    joined = features_table.join(labels_table, keys=["day", "symbol"], join_type="inner")
    for feature, b3 in (("log_return_28d", "r28"), ("log_return_90d", "r90"),
                        ("return_28d_over_sigma_past", "z28")):
        a = joined.column(feature).to_numpy()
        b = joined.column(b3).to_numpy()
        valid = np.isfinite(a) & np.isfinite(b)
        np.testing.assert_allclose(a[valid], b[valid], atol=1e-12, rtol=0.0)


def test_t120_reference_ignores_future_candles() -> None:
    d0 = 10
    hours = np.arange(24 * d0 - 5, 24 * (d0 + 2), dtype=np.int64)
    closes = np.linspace(1.0, 2.0, len(hours))
    base = panel.Series("X", hours, closes, closes, closes, closes)
    ref = panel.reference(base, d0, d0)
    later_hours = np.r_[hours, np.arange(hours[-1] + 1, hours[-1] + 50)]
    later_close = np.r_[closes, np.full(49, 1e9)]
    perturbed = panel.Series("X", later_hours, later_close, later_close, later_close, later_close)
    ref2 = panel.reference(perturbed, d0, d0)
    np.testing.assert_array_equal(ref.price, ref2.price)


def test_t121_invalid_ratio_operands_remain_nan_without_imputation() -> None:
    out = _ratio_log(np.array([2.0, 0.0, np.nan, np.inf]), np.array([1.0, 1.0, 1.0, 2.0]))
    assert out[0] == np.log(2.0)
    assert np.isnan(out[1:]).all()


def test_t126_holdout_guard_refuses_decision_date() -> None:
    holdout_start = int(np.datetime64("2026-03-01", "D").astype(np.int64))
    with pytest.raises(H.HoldoutLocked):
        H.assert_development_only(np.array([holdout_start]))
