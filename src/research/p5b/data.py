"""Causal BTC/ETH data views for P5B built only from frozen P4a/P5A inputs.

Nothing here regenerates ``features_v1`` or ``labels_v1``: both are read as frozen files, filtered
to the BTCUSDT and ETHUSDT rows. The two additional REL inputs that ``features_v1`` does not carry
(ETH/BTC ratio versus its own 200-day mean, and the ETH/BTC volatility ratio) are computed from the
existing as-of daily reference (``panel.reference``) shared by P4a and P5A.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..features.features_v1 import NAMES, _ratio_log, _rolling_mean
from ..history.store import Layout
from ..targets import panel
from ..validation import folds as F
from ..validation import holdout as H

BTC = "BTCUSDT"
ETH = "ETHUSDT"
HORIZON = 28
DOWN_CLASS = 0
HOLDOUT_START = F.day_index(date(2026, 3, 1))
FEATURES_PATH = Path("data/research/features/features_v1.parquet")
LABELS_PATH = Path("data/research/labels/labels_v1.parquet")
FEATURE_MANIFEST = Path("data/research/features/features_v1_manifest.json")
FOLDS_PATH = Path("artifacts/p4a/folds_v1.json")
DATA_ROOT = Path("data/research")
RATIO_SMA_DAYS = 200
VOL_DAYS = 60
# REL input order is part of the fitted model definition (frozen in the Track B protocol).
REL_FEATURES = ("eth_minus_btc_log_return_7d", "eth_minus_btc_log_return_28d",
                "eth_minus_btc_log_return_90d", "log_eth_btc_ratio_vs_sma200",
                "eth_btc_volatility_ratio_60d", "breadth_above_sma_50d", "btc_above_sma_200d")
F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Views:
    """Per-decision-day tables for BTC and ETH, indexed by the UTC day number."""

    days: npt.NDArray[np.int64]
    btc: pd.DataFrame   # NAMES + lab_reason, lab_censor, lab_class, lab_quality
    eth: pd.DataFrame   # rel_target, lab_reason, lab_censor, lab_quality + REL_FEATURES
    checks: dict[str, Any]


def _load_reference(layout: Layout, symbol: str, d0: int, d1: int) -> panel.Reference:
    series = panel.load_series(layout, symbol, before_open_time_ms=HOLDOUT_START * panel.DAY_MS)
    if series is None:
        raise RuntimeError(f"{symbol} candles are unavailable")
    return panel.reference(series, d0, d1)


def ratio_vs_sma(ratio: F64, width: int = RATIO_SMA_DAYS) -> F64:
    """log(ratio / mean of the last ``width`` contiguous daily ratios, current day included)."""
    mean = _rolling_mean(ratio, width)
    return np.asarray(_ratio_log(ratio, mean), dtype=np.float64)


def price_based_rel_inputs(btc_price: F64, eth_price: F64) -> tuple[F64, F64]:
    """(log(ETH/BTC ratio / its 200-day mean), ETH/BTC 60-day volatility ratio) per reference day.

    Both come from the as-of daily reference; a missing price, a window shorter than its full
    contiguous length or a non-positive BTC volatility leaves NaN (no imputation)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where((btc_price > 0) & (eth_price > 0), eth_price / btc_price, np.nan)
    vol_btc = panel.rolling_sigma(btc_price, VOL_DAYS)
    vol_eth = panel.rolling_sigma(eth_price, VOL_DAYS)
    with np.errstate(invalid="ignore", divide="ignore"):
        vol_ratio = np.where(vol_btc > 0, vol_eth / vol_btc, np.nan)
    vol_ratio = np.asarray(vol_ratio, dtype=np.float64)
    vol_ratio[~np.isfinite(vol_ratio)] = np.nan
    return ratio_vs_sma(np.asarray(ratio, dtype=np.float64)), vol_ratio


def build_views(layout: Layout | None = None) -> Views:
    layout = layout or Layout(DATA_ROOT)
    feat = pq.read_table(FEATURES_PATH, filters=[("symbol", "in", [BTC, ETH])]).to_pandas()
    lab = pq.read_table(
        LABELS_PATH,
        columns=["day", "symbol", "horizon", "reason", "censor", "class_primary", "r", "quality",
                 "rel_outcome", "ref_price", "end_price"],
        filters=[("symbol", "in", [BTC, ETH]), ("horizon", "==", HORIZON)]).to_pandas()
    days = np.sort(feat.loc[feat.symbol == BTC, "day"].to_numpy(np.int64))
    H.assert_development_only(days)
    H.assert_development_only(lab["day"].to_numpy(np.int64))
    if len(days) != int(days[-1] - days[0] + 1):
        raise RuntimeError("BTC feature days are not contiguous")
    fb = feat[feat.symbol == BTC].set_index("day").sort_index()
    fe = feat[feat.symbol == ETH].set_index("day").sort_index()
    lb = lab[lab.symbol == BTC].set_index("day").sort_index()
    le = lab[lab.symbol == ETH].set_index("day").sort_index()
    for frame in (fb, fe, lb, le):
        if not frame.index.equals(pd.Index(days)):
            raise RuntimeError("BTC/ETH feature or label rows do not share the same day axis")

    d0, d1 = int(days[0]) - 250, int(days[-1])
    ref_btc, ref_eth = _load_reference(layout, BTC, d0, d1), _load_reference(layout, ETH, d0, d1)
    pos = days - d0
    ratio_sma, vol_ratio = price_based_rel_inputs(ref_btc.price, ref_eth.price)
    rel = pd.DataFrame(index=days)
    # ETH-minus-BTC log returns come straight from features_v1 (ETH row relative strength).
    rel[REL_FEATURES[0]] = fe["relative_strength_btc_7d"].to_numpy(np.float64)
    rel[REL_FEATURES[1]] = fe["relative_strength_btc_28d"].to_numpy(np.float64)
    rel[REL_FEATURES[2]] = fe["relative_strength_btc_90d"].to_numpy(np.float64)
    rel[REL_FEATURES[3]] = ratio_sma[pos]
    rel[REL_FEATURES[4]] = vol_ratio[pos]
    rel[REL_FEATURES[5]] = fe["eligible_coin_breadth_above_sma_50d"].to_numpy(np.float64)
    rel[REL_FEATURES[6]] = fe["btc_above_sma_200d"].to_numpy(np.float64)

    btc = pd.DataFrame(fb.loc[days, list(NAMES)].to_numpy(np.float64), index=days, columns=list(NAMES))
    btc["lab_reason"] = lb["reason"].to_numpy(np.int8)
    btc["lab_censor"] = lb["censor"].to_numpy(np.int8)
    btc["lab_class"] = lb["class_primary"].to_numpy(np.int8)
    btc["lab_quality"] = lb["quality"].to_numpy(np.int8)
    btc["lab_r"] = lb["r"].to_numpy(np.float64)
    eth = rel.copy()
    eth["rel_target"] = le["rel_outcome"].to_numpy(np.float64)
    eth["lab_reason"] = le["reason"].to_numpy(np.int8)
    eth["lab_censor"] = le["censor"].to_numpy(np.int8)
    eth["lab_quality"] = le["quality"].to_numpy(np.int8)
    eth["lab_r"] = le["r"].to_numpy(np.float64)

    checks = verify_rel_target(lb, le, ref_btc, ref_eth, d0, fb, fe)
    return Views(days, btc, eth, checks)


def verify_rel_target(lb: pd.DataFrame, le: pd.DataFrame, ref_btc: panel.Reference,
                      ref_eth: panel.Reference, d0: int, fb: pd.DataFrame, fe: pd.DataFrame
                      ) -> dict[str, Any]:
    """B6: the stored P4a relative outcome equals log(ETH_{D+28}/ETH_D) - log(BTC_{D+28}/BTC_D)."""
    days = lb.index.to_numpy(np.int64)
    manual = (np.log(le["end_price"].to_numpy(np.float64) / le["ref_price"].to_numpy(np.float64))
              - np.log(lb["end_price"].to_numpy(np.float64) / lb["ref_price"].to_numpy(np.float64)))
    stored = le["rel_outcome"].to_numpy(np.float64)
    both = np.isfinite(manual) & np.isfinite(stored)
    max_diff = float(np.max(np.abs(manual[both] - stored[both]))) if both.any() else float("nan")
    if not both.any() or max_diff > 1e-12:
        raise RuntimeError(f"stored REL target differs from the as-of log ratio: {max_diff}")
    if int((np.isfinite(manual) != np.isfinite(stored)).sum()):
        raise RuntimeError("stored REL target availability differs from the as-of log-ratio target")
    # Reference prices recomputed from candles must equal the prices stored with the labels.
    pos = days - d0
    ref_diff = {}
    for name, ref, frame in (("BTC", ref_btc, lb), ("ETH", ref_eth, le)):
        mine = ref.price[pos]
        theirs = frame["ref_price"].to_numpy(np.float64)
        ok = np.isfinite(mine) & np.isfinite(theirs)
        ref_diff[name] = float(np.max(np.abs(mine[ok] - theirs[ok]) / theirs[ok])) if ok.any() else float("nan")
        if ref_diff[name] > 1e-12 or int((np.isfinite(mine) != np.isfinite(theirs)).sum()):
            raise RuntimeError(f"{name} as-of reference differs from labels_v1 ref_price")
    # Endpoint equals the reference of day D+28 whenever that exact bar exists.
    end_checked = 0
    end_diff = 0.0
    for ref, frame in ((ref_btc, lb), (ref_eth, le)):
        end_pos = pos + HORIZON
        valid = (end_pos < len(ref.price)) & (frame["censor"].to_numpy() == 0)
        valid &= ref.exact[np.minimum(end_pos, len(ref.price) - 1)]
        mine = ref.price[end_pos[valid]]
        theirs = frame["end_price"].to_numpy(np.float64)[valid]
        end_checked += int(valid.sum())
        end_diff = max(end_diff, float(np.max(np.abs(mine - theirs) / theirs)) if valid.any() else 0.0)
    if end_diff > 1e-12:
        raise RuntimeError("label endpoint differs from the as-of reference at D+28")
    # Features computed here agree with features_v1 where both are defined.
    vol_eth = panel.rolling_sigma(ref_eth.price, VOL_DAYS)[pos]
    vol_diff = float(np.nanmax(np.abs(vol_eth - fe["realised_volatility_60d_contiguous"]
                                      .to_numpy(np.float64))))
    if vol_diff > 1e-12:
        raise RuntimeError("ETH 60-day volatility differs from features_v1")
    return {"rel_target_vs_asof_log_ratio_max_abs_diff": max_diff, "rel_target_rows_compared": int(both.sum()),
            "tolerance_atol": 1e-12, "reference_price_max_rel_diff": ref_diff,
            "endpoint_rows_checked": end_checked, "endpoint_max_rel_diff": end_diff,
            "eth_vol60_vs_features_v1_max_abs_diff": vol_diff,
            "btc_vol60_vs_features_v1_max_abs_diff": float(np.nanmax(np.abs(
                panel.rolling_sigma(ref_btc.price, VOL_DAYS)[pos]
                - fb["realised_volatility_60d_contiguous"].to_numpy(np.float64))))}


def labelled_mask(btc: pd.DataFrame) -> npt.NDArray[np.bool_]:
    """BTC rows with a mature, uncensored class label (rows_for conditions plus quality OK)."""
    mask = ((btc["lab_reason"] == 0) & (btc["lab_censor"] == 0) & btc["lab_r"].notna()
            & (btc["lab_class"] >= 0) & (btc["lab_quality"] == 0))
    return np.asarray(mask.to_numpy(), dtype=bool)


def down_target(btc: pd.DataFrame) -> npt.NDArray[np.int64]:
    """B3: y = 1 when the stored h=28 class is DOWN, else 0 (only meaningful on labelled rows)."""
    return np.asarray((btc["lab_class"].to_numpy() == DOWN_CLASS).astype(np.int64))


def rel_labelled_mask(eth: pd.DataFrame, btc: pd.DataFrame) -> npt.NDArray[np.bool_]:
    mask = ((eth["lab_reason"] == 0) & (eth["lab_censor"] == 0) & (eth["lab_quality"] == 0)
            & eth["rel_target"].notna() & (btc["lab_censor"] == 0))
    return np.asarray(mask.to_numpy(), dtype=bool)
