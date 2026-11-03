"""label_spec_v1: endpoint, continuous outcome, censoring and the volatility-scaled class.

The endpoint follows the P4 data contract: the close of the last canonical bar known at t+h
(``availability_v1``: slot ``24*(d+h) - 1``). It is retrospective, so it never feeds eligibility
or model inputs. ``CENSORED_BY_GAP`` means the latest canonical bar at t+h is more than G missing
hour slots old; a series that has no bar at or after t+h is ``CENSORED_END_OF_SERIES``; a t+h
after the last complete data is ``IMMATURE``. Censored rows keep their code and never reach metrics.

Differences from ``valuation.label_endpoint`` (documented, tested): the decision instant is
D 00:15, so the bar opening at D+h 00:00 is still in progress and never the endpoint; staleness is
counted in whole hour slots from that point.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..history.store import Layout, canonical_json, write_atomic
from ..history.valuation import CENSOR_CODES_V2, endpoint_slots_v2
from .panel import (
    DAY_MS,
    BtcRegime,
    Series,
    SymbolFeatures,
    btc_regime,
    load_series,
    path_extremes,
    read_membership,
    reference,
    symbol_features,
)

HORIZONS = (7, 14, 28)
GAP_HOURS = 24  # G
DELTA = 0.02
K_PRIMARY = 0.5
K_SECONDARY = 0.25

CLASS_NAMES = ("DOWN", "SIDEWAYS", "UP")
NO_CLASS = -1
CENSOR_CODES = CENSOR_CODES_V2
REASON_CODES = ("ELIGIBLE", "STALE_INPUT", "INSUFFICIENT_HISTORY")
QUALITY_CODES = ("OK", "REFERENCE_PRICE_DISPUTED", "ENDPOINT_PRICE_DISPUTED")

HOLDOUT_START = "2026-03-01"
HOLDOUT_END = "2026-09-30"

LABEL_COLUMNS = (
    "day", "symbol", "horizon", "in_top_50", "qv30", "reason", "ref_price", "ref_hour",
    "sigma_past", "r28", "r90", "z28", "btc_available", "btc_above_ma200", "btc_vol30",
    "end_price", "end_hour", "censor", "r", "theta_primary", "class_primary",
    "theta_secondary", "class_secondary", "sign_r", "rel_outcome", "xs_rank", "mae", "mfe",
    "quality",
)


def label_spec() -> dict[str, Any]:
    return {
        "spec": "label_spec_v1", "horizons_days": list(HORIZONS), "gap_threshold_hours": GAP_HOURS,
        "decision_clock": "decision_clock_v1: one decision per UTC day D at t = D 00:15 UTC",
        "reference_price": "close of the last canonical 1h bar known at t (open D-1 23:00); the "
                           "bar before it may stand in; older is STALE_INPUT",
        "endpoint": "close of the last canonical bar known at t+h (slot 24*(d+h)-1)",
        "outcome": "r = log(C(t+h) / C(t))",
        "class": "UP if r > theta; DOWN if r < -theta; else SIDEWAYS; theta = max(delta, k * "
                 "sigma_past * sqrt(h))",
        "sigma_past": "sample std of 60 contiguous daily log returns of reference prices (61 "
                      "contiguous prices); gap returns are never bridged",
        "primary": {"delta": DELTA, "k": K_PRIMARY}, "secondary": {"delta": DELTA, "k": K_SECONDARY,
                    "note": "reported, never used to choose a winner"},
        "history_lookback_days": 90, "btc_ma_days": 200, "btc_vol_days": 30,
        "censor_codes": list(CENSOR_CODES), "reason_codes": list(REASON_CODES),
        "evaluation_quality_codes": list(QUALITY_CODES),
        "class_names": list(CLASS_NAMES),
        "diagnostics": ["sign_r", "rel_outcome (r_i - r_BTC)", "xs_rank (pct among eligible, "
                        "observed rows of the date)", "mae", "mfe (log, canonical bars only)"],
        "inputs": ["candles_1h_v4", "gap_ledger_v4", "candles_1h_partial_observations (never bars)",
                   "price_disputed_days", "universe_membership_v2 (top 100; flag in_top_50)",
                   "availability_v1"],
        "holdout": {"start": HOLDOUT_START, "end": HOLDOUT_END, "status": "HOLDOUT_LOCKED"},
    }


def spec_hash() -> str:
    return hashlib.sha256(canonical_json(label_spec())).hexdigest()


@dataclass(frozen=True)
class HorizonArrays:
    end_price: Any
    end_hour: Any
    censor: Any
    r: Any
    mae: Any
    mfe: Any


def endpoint_arrays(
    series: Series, feats: SymbolFeatures, h: int, last_global_hour: int, lo: Any, hi: Any,
    gap_hours: int = GAP_HOURS,
) -> HorizonArrays:
    ref = feats.ref
    n = ref.n
    days = np.arange(ref.d0, ref.d0 + n, dtype=np.int64)
    slot = (days + h) * 24 - 1  # hour slot of the latest bar known at t+h
    end_hour, end_price, censor = endpoint_slots_v2(series.hours, series.close, slot,
                                                    last_global_hour, gap_hours)
    observed = censor == 0
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(observed & ~np.isnan(feats.ref.price), np.log(end_price / feats.ref.price), np.nan)
    # path extremes over the days d .. d+h-1 (bars opening after the reference, up to the endpoint)
    mae = np.full(n, np.nan)
    mfe = np.full(n, np.nan)
    if n >= h:
        wlo = np.lib.stride_tricks.sliding_window_view(np.nan_to_num(lo, nan=np.inf), h).min(axis=1)
        whi = np.lib.stride_tricks.sliding_window_view(np.nan_to_num(hi, nan=-np.inf), h).max(axis=1)
        # window starting at d covers days d..d+h-1; day index = d - d0
        m = len(wlo)
        wlo = np.where(np.isinf(wlo), np.nan, wlo)
        whi = np.where(np.isinf(whi), np.nan, whi)
        with np.errstate(invalid="ignore", divide="ignore"):
            mae[:m] = np.log(wlo / feats.ref.price[:m])
            mfe[:m] = np.log(whi / feats.ref.price[:m])
        mae[~observed] = np.nan
        mfe[~observed] = np.nan
    return HorizonArrays(end_price, end_hour, censor, r, mae, mfe)


def classify(r: Any, sigma: Any, h: int, k: float, delta: float = DELTA) -> tuple[Any, Any]:
    """(theta, class) with theta = max(delta, k * sigma_past * sqrt(h)); NaN theta -> no class."""
    with np.errstate(invalid="ignore"):
        theta = np.maximum(delta, k * sigma * np.sqrt(h))
    cls = np.full(len(r), NO_CLASS, dtype=np.int8)
    ok = ~np.isnan(r) & ~np.isnan(theta)
    cls[ok & (r > theta)] = 2
    cls[ok & (r < -theta)] = 0
    cls[ok & (r <= theta) & (r >= -theta)] = 1
    return theta, cls


def _disputed_days(layout: Layout) -> dict[str, set[int]]:
    root = layout.dataset_dir("price_disputed_days")
    out: dict[str, set[int]] = {}
    for path in sorted(root.glob("symbol=*/year=*/month=*/part.parquet")):
        for row in pq.read_table(path, columns=["exchange_symbol", "open_time_utc"]).to_pylist():
            out.setdefault(row["exchange_symbol"], set()).add(int(row["open_time_utc"]) // DAY_MS)
    return out


def table_hash(columns: dict[str, np.ndarray[Any, Any]]) -> str:
    """Deterministic content hash over the column values (never over Parquet bytes)."""
    digest = hashlib.sha256()
    for name in sorted(columns):
        arr = columns[name]
        digest.update(name.encode())
        if arr.dtype.kind in "OU":
            digest.update("\x1f".join(str(x) for x in arr).encode())
        else:
            digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


def _month_labels(d0: int, d1: int) -> list[str]:
    days = np.arange(d0, d1 + 1).astype("datetime64[D]")
    return [str(x) for x in days.astype("datetime64[M]")]


def build_labels(
    layout: Layout, universe_path: Path, out_dir: Path, *, symbols_limit: int | None = None
) -> dict[str, Any]:
    """Write labels_v1 (development) and the separate locked holdout file."""
    membership = read_membership(universe_path)
    symbols = sorted({s for m in membership.values() for s in m} | {"BTCUSDT"})
    if symbols_limit:
        symbols = sorted(set(symbols[:symbols_limit]) | {"BTCUSDT"})
    series_map: dict[str, Series] = {}
    for s in symbols:
        loaded = load_series(layout, s)
        if loaded is not None:
            series_map[s] = loaded
    d0 = int(min(s.hours[0] for s in series_map.values())) // 24 + 1
    last_global_hour = int(max(s.last_hour for s in series_map.values()))
    d1 = last_global_hour // 24 + 1
    months = _month_labels(d0, d1)
    disputed = _disputed_days(layout)
    btc_ref = reference(series_map["BTCUSDT"], d0, d1)
    regime: BtcRegime = btc_regime(btc_ref)
    btc_feats = symbol_features(btc_ref)
    lo_b, hi_b = path_extremes(series_map["BTCUSDT"], d0, d1)
    btc_h = {h: endpoint_arrays(series_map["BTCUSDT"], btc_feats, h, last_global_hour, lo_b, hi_b)
             for h in HORIZONS}
    chunks: dict[str, list[np.ndarray[Any, Any]]] = {c: [] for c in LABEL_COLUMNS}
    for symbol in sorted(series_map):
        series = series_map[symbol]
        member_info = [membership.get(m, {}).get(symbol) for m in months]
        member = np.array([x is not None for x in member_info])
        if not member.any():
            continue
        top50 = np.array([bool(x[0]) if x else False for x in member_info])
        qv30 = np.array([x[1] if x else np.nan for x in member_info])
        ref = reference(series, d0, d1)
        feats = symbol_features(ref)
        lo, hi = path_extremes(series, d0, d1)
        disp = np.zeros(ref.n, dtype=bool)
        for day in disputed.get(symbol, ()):
            if d0 <= day <= d1:
                disp[day - d0] = True
        idx = np.nonzero(member)[0]
        for h in HORIZONS:
            ha = endpoint_arrays(series, feats, h, last_global_hour, lo, hi)
            th_p, cl_p = classify(ha.r, feats.sigma, h, K_PRIMARY)
            th_s, cl_s = classify(ha.r, feats.sigma, h, K_SECONDARY)
            reason = np.zeros(ref.n, dtype=np.int8)
            reason[~(feats.history_ok & regime.available)] = 2
            reason[~ref.fresh] = 1
            ref_disp = np.where(ref.hour >= 0, disp[np.clip(ref.hour // 24 - d0, 0, ref.n - 1)], False)
            end_disp = np.where(ha.end_hour >= 0, disp[np.clip(ha.end_hour // 24 - d0, 0, ref.n - 1)], False)
            quality = np.where(ref_disp, 1, np.where(end_disp, 2, 0)).astype(np.int8)
            rel = ha.r - btc_h[h].r
            cols: dict[str, np.ndarray[Any, Any]] = {
                "day": (idx + d0).astype(np.int64), "symbol": np.array([symbol] * len(idx)),
                "horizon": np.full(len(idx), h, dtype=np.int16), "in_top_50": top50[idx],
                "qv30": qv30[idx], "reason": reason[idx], "ref_price": ref.price[idx],
                "ref_hour": ref.hour[idx], "sigma_past": feats.sigma[idx], "r28": feats.r28[idx],
                "r90": feats.r90[idx], "z28": feats.z28[idx],
                "btc_available": regime.available[idx], "btc_above_ma200": regime.above_ma200[idx],
                "btc_vol30": regime.vol30[idx], "end_price": ha.end_price[idx],
                "end_hour": ha.end_hour[idx], "censor": ha.censor[idx], "r": ha.r[idx],
                "theta_primary": th_p[idx], "class_primary": cl_p[idx], "theta_secondary": th_s[idx],
                "class_secondary": cl_s[idx], "sign_r": np.sign(ha.r[idx]),
                "rel_outcome": rel[idx], "xs_rank": np.full(len(idx), np.nan), "mae": ha.mae[idx],
                "mfe": ha.mfe[idx], "quality": quality[idx],
            }
            for c in LABEL_COLUMNS:
                chunks[c].append(cols[c])
    data = {c: np.concatenate(v) for c, v in chunks.items()}
    order = np.lexsort((data["horizon"], data["symbol"], data["day"]))
    data = {c: v[order] for c, v in data.items()}
    _cross_sectional_rank(data)
    holdout_start_day = int(np.datetime64(HOLDOUT_START, "D").astype(np.int64))
    is_hold = data["day"] >= holdout_start_day
    dev = {c: v[~is_hold] for c, v in data.items()}
    hold = {c: v[is_hold] for c, v in data.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(dev), out_dir / "labels_v1.parquet")
    pq.write_table(pa.table(hold), out_dir / "labels_v1_holdout_locked.parquet")
    summary = _summary(dev)
    summary.update({"labels_v1_sha256": table_hash(dev), "labels_v1_rows": int(len(dev["day"])),
                    "label_spec_sha256": spec_hash(), "symbols": len(series_map),
                    "first_day": int(dev["day"].min()), "last_day": int(dev["day"].max()),
                    "holdout_rows_locked": int(len(hold["day"])),
                    "holdout_file_sha256": table_hash(hold)})
    return summary


def _cross_sectional_rank(data: dict[str, np.ndarray[Any, Any]]) -> None:
    usable = (data["reason"] == 0) & (data["censor"] == 0) & ~np.isnan(data["r"])
    idx = np.nonzero(usable)[0]
    order = idx[np.lexsort((data["r"][idx], data["horizon"][idx], data["day"][idx]))]
    key = data["day"][order] * 100 + data["horizon"][order]
    starts = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1])
    ends = np.concatenate([starts[1:], [len(order)]])
    rank = np.full(len(data["r"]), np.nan)
    for a, b in zip(starts, ends, strict=True):
        rank[order[a:b]] = (np.arange(1, b - a + 1)) / (b - a)
    data["xs_rank"] = rank


def _summary(d: dict[str, np.ndarray[Any, Any]]) -> dict[str, Any]:
    reason = {n: int(np.sum(d["reason"] == i)) for i, n in enumerate(REASON_CODES)}
    out: dict[str, Any] = {"asof_ineligible_by_reason": reason, "censoring_by_code": {},
                           "evaluation_quality_by_code": {}}
    elig = d["reason"] == 0
    for h in HORIZONS:
        sel = elig & (d["horizon"] == h)
        out["censoring_by_code"][str(h)] = {
            (n or "OBSERVED"): int(np.sum(sel & (d["censor"] == i))) for i, n in enumerate(CENSOR_CODES)}
        scored = sel & (d["censor"] == 0)
        out["evaluation_quality_by_code"][str(h)] = {
            n: int(np.sum(scored & (d["quality"] == i))) for i, n in enumerate(QUALITY_CODES)}
    out["rows_by_horizon"] = {str(h): int(np.sum(d["horizon"] == h)) for h in HORIZONS}
    return out


def write_label_spec(path: Path) -> str:
    write_atomic(path, canonical_json({**label_spec(), "label_spec_sha256": spec_hash()}))
    return spec_hash()


def load_labels(path: Path) -> dict[str, np.ndarray[Any, Any]]:
    table = pq.read_table(path)
    return {c: table.column(c).to_numpy(zero_copy_only=False) for c in table.column_names}

