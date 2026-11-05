"""Daily decision panel built from ``candles_1h_v4`` (decision_clock_v1).

One decision per UTC day D at t = D 00:15. Under availability_v1 a bar is known at its close
+ 15 min, so the latest usable bar is the 1h bar that opens at D-1 23:00 (hour slot ``24*d - 1``).
The reference price is the close of the last canonical bar known at t. If that exact bar is
missing, the bar before it (open D-1 22:00) may stand in; anything older is STALE. Nothing is
filled, interpolated or stitched: a missing bar stays missing.

Everything here is a function of data at or before t, except the explicitly retrospective
endpoint arrays in ``labels.py``.
"""
from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..history.store import Layout

HOUR_MS = 3_600_000
DAY_MS = 86_400_000
AVAILABILITY_LAG_MS = 15 * 60_000
HISTORY_DAYS = 90  # 91 contiguous daily reference prices: covers sigma_past (60) and B3 (90)
SIGMA_DAYS = 60
BTC_MA_DAYS = 200
BTC_VOL_DAYS = 30

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
BOOL = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Series:
    """Canonical hourly bars of one symbol as sorted arrays (hour index = open_ms // 1h)."""

    symbol: str
    hours: I64
    open: F64
    high: F64
    low: F64
    close: F64

    @property
    def last_hour(self) -> int:
        return int(self.hours[-1]) if len(self.hours) else -1


def load_series(layout: Layout, symbol: str, dataset: str = "candles_1h_v4", *,
                before_open_time_ms: int | None = None) -> Series | None:
    root = layout.dataset_dir(dataset) / f"symbol={symbol}"
    paths = sorted(glob.glob(str(root / "year=*" / "month=*" / "part.parquet")))
    if not paths:
        return None
    filters = None if before_open_time_ms is None else [("open_time_utc", "<", before_open_time_ms)]
    tables = [pq.read_table(p, columns=["open_time_utc", "open", "high", "low", "close"],
                            filters=filters) for p in paths]
    tables = [t for t in tables if t.num_rows]
    if not tables:
        return None
    cols: dict[str, Any] = {k: np.concatenate([t.column(k).to_numpy() for t in tables])
                            for k in ("open_time_utc", "open", "high", "low", "close")}
    order = np.argsort(cols["open_time_utc"], kind="stable")
    open_ms = cols["open_time_utc"][order].astype(np.int64)
    if np.any(np.diff(open_ms) <= 0):
        raise ValueError(f"{symbol}: duplicate or non-monotonic bars in {dataset}")
    return Series(symbol, open_ms // HOUR_MS, cols["open"][order].astype(np.float64),
                  cols["high"][order].astype(np.float64), cols["low"][order].astype(np.float64),
                  cols["close"][order].astype(np.float64))


@dataclass(frozen=True)
class Reference:
    """As-of reference arrays over days ``d0 .. d0+n-1`` (index = day - d0)."""

    d0: int
    price: F64          # close of the last canonical bar known at t (NaN if STALE)
    hour: I64           # hour slot of that bar, -1 if STALE
    exact: BOOL         # the expected latest bar is present
    fresh: BOOL         # exact, or the bar before it stands in

    @property
    def n(self) -> int:
        return len(self.price)


def reference(series: Series, d0: int, d1: int) -> Reference:
    """Reference price per decision day D=d: bar opening at slot 24d-1, else slot 24d-2."""
    days = np.arange(d0, d1 + 1, dtype=np.int64)
    slot = days * 24 - 1
    pos = np.searchsorted(series.hours, slot)
    pos_c = np.minimum(pos, max(len(series.hours) - 1, 0))
    exact = (pos < len(series.hours)) & (series.hours[pos_c] == slot) if len(series.hours) else \
        np.zeros(len(days), dtype=bool)
    pos2 = np.searchsorted(series.hours, slot - 1)
    pos2_c = np.minimum(pos2, max(len(series.hours) - 1, 0))
    standin = (pos2 < len(series.hours)) & (series.hours[pos2_c] == slot - 1) if len(series.hours) else \
        np.zeros(len(days), dtype=bool)
    standin &= ~exact
    price = np.full(len(days), np.nan)
    hour = np.full(len(days), -1, dtype=np.int64)
    price[exact] = series.close[pos_c[exact]]
    hour[exact] = slot[exact]
    price[standin] = series.close[pos2_c[standin]]
    hour[standin] = slot[standin] - 1
    return Reference(d0, price, hour, exact, exact | standin)


def _window_all(valid: BOOL, width: int) -> BOOL:
    """True at i when ``valid[i-width+1 .. i]`` are all True (never shortened)."""
    out = np.zeros(len(valid), dtype=bool)
    if len(valid) < width:
        return out
    csum = np.concatenate([[0], np.cumsum(valid.astype(np.int64))])
    out[width - 1:] = (csum[width:] - csum[:-width]) == width
    return out


def rolling_sigma(price: F64, days: int) -> F64:
    """Sample std (ddof=1) of ``days`` consecutive daily log returns ending at i; NaN unless the
    ``days+1`` reference prices are all present (contiguous; gap returns are never bridged)."""
    out = np.full(len(price), np.nan)
    if len(price) < days + 1:
        return out
    logp = np.log(price)
    ret = np.diff(logp)  # ret[j] = logp[j+1]-logp[j]
    windows = np.lib.stride_tricks.sliding_window_view(ret, days)
    with np.errstate(invalid="ignore"):
        sd = np.std(windows, axis=1, ddof=1)
    sd[np.isnan(windows).any(axis=1)] = np.nan
    out[days:] = sd
    return out


def lagged_log_return(price: F64, days: int) -> F64:
    out = np.full(len(price), np.nan)
    if len(price) > days:
        with np.errstate(invalid="ignore", divide="ignore"):
            out[days:] = np.log(price[days:] / price[:-days])
    return out


@dataclass(frozen=True)
class SymbolFeatures:
    ref: Reference
    history_ok: BOOL    # 91 contiguous daily reference prices
    sigma: F64          # sigma_past over the previous 60 contiguous daily returns
    r28: F64
    r90: F64
    z28: F64            # 28-day return divided by sigma_past


def symbol_features(ref: Reference) -> SymbolFeatures:
    valid = ~np.isnan(ref.price)
    sigma = rolling_sigma(ref.price, SIGMA_DAYS)
    r28 = lagged_log_return(ref.price, 28)
    r90 = lagged_log_return(ref.price, 90)
    with np.errstate(invalid="ignore", divide="ignore"):
        z28 = r28 / sigma
    return SymbolFeatures(ref, _window_all(valid, HISTORY_DAYS + 1), sigma, r28, r90, z28)


@dataclass(frozen=True)
class BtcRegime:
    """As-of BTC state per decision day (NaN / False where the full lookback is missing)."""

    d0: int
    available: BOOL
    above_ma200: BOOL
    vol30: F64


def btc_regime(ref: Reference) -> BtcRegime:
    price = ref.price
    valid = ~np.isnan(price)
    ma_ok = _window_all(valid, BTC_MA_DAYS)
    csum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(price))])
    ma = np.full(len(price), np.nan)
    if len(price) >= BTC_MA_DAYS:
        ma[BTC_MA_DAYS - 1:] = (csum[BTC_MA_DAYS:] - csum[:-BTC_MA_DAYS]) / BTC_MA_DAYS
    vol = rolling_sigma(price, BTC_VOL_DAYS)
    available = ma_ok & ~np.isnan(vol)
    with np.errstate(invalid="ignore"):
        above = price > ma
    return BtcRegime(ref.d0, available, above & available, np.where(available, vol, np.nan))


def day_start_ms(day: int) -> int:
    return day * DAY_MS


def decision_time_ms(day: int) -> int:
    return day * DAY_MS + AVAILABILITY_LAG_MS


def path_extremes(series: Series, d0: int, d1: int) -> tuple[F64, F64]:
    """Per-day minimum low and maximum high over the bars opening on that UTC day (NaN if none)."""
    n = d1 - d0 + 1
    lo = np.full(n, np.inf)
    hi = np.full(n, -np.inf)
    day = series.hours // 24 - d0
    ok = (day >= 0) & (day < n)
    np.minimum.at(lo, day[ok], series.low[ok])
    np.maximum.at(hi, day[ok], series.high[ok])
    lo[np.isinf(lo)] = np.nan
    hi[np.isinf(hi)] = np.nan
    return lo, hi


def read_membership(path: Path) -> dict[str, dict[str, tuple[bool, float]]]:
    """{decision_month: {symbol: (in_top_50, median_quote_volume_30d)}} for top-100 eligible rows."""
    table = pq.read_table(path, columns=["decision_month", "symbol", "eligible", "in_top_50",
                                         "in_top_100", "median_quote_volume_30d"]).to_pylist()
    out: dict[str, dict[str, tuple[bool, float]]] = {}
    for r in table:
        if r["eligible"] and r["in_top_100"]:
            out.setdefault(r["decision_month"], {})[r["symbol"]] = (
                bool(r["in_top_50"]), float(r["median_quote_volume_30d"] or 0.0))
    return out
