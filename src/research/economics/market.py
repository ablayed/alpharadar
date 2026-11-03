"""Hourly market data for the simulator, clipped to the development window.

Only months up to the window end are opened and bars after the window end are dropped, so the
holdout period is never read. The same canonical bars (``candles_1h_v4``) as the labels are used;
a missing hour slot is a gap and nothing is filled or interpolated.
"""
from __future__ import annotations

import glob
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..history.store import Layout
from ..targets.panel import HOUR_MS, Series

I64 = npt.NDArray[np.int64]
F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class MarketSeries:
    symbol: str
    hours: I64
    open: F64
    close: F64
    qv: F64  # quote volume of the bar


def month_paths(paths: list[str], last_slot: int, first_slot: int | None = None) -> list[str]:
    """Keep only partition files whose (year, month) lies within the months of the two slots."""
    hi = _ym(last_slot // 24)
    lo = _ym(first_slot // 24) if first_slot is not None else (0, 0)
    keep = []
    for p in paths:
        match = re.search(r"year=(\d+).month=(\d+)", p.replace("\\", "/"))
        if match and lo <= (int(match.group(1)), int(match.group(2))) <= hi:
            keep.append(p)
    return keep


def _ym(day: int) -> tuple[int, int]:
    from datetime import date, timedelta

    dd = date(1970, 1, 1) + timedelta(days=day)
    return dd.year, dd.month


def load_market_series(layout: Layout, symbol: str, last_slot: int, first_slot: int = 0,
                       dataset: str = "candles_1h_v4") -> MarketSeries | None:
    root = layout.dataset_dir(dataset) / f"symbol={symbol}"
    paths = month_paths(sorted(glob.glob(str(root / "year=*" / "month=*" / "part.parquet"))),
                       last_slot, first_slot)
    if not paths:
        return None
    cols = ("open_time_utc", "open", "close", "quote_volume")
    tables = [pq.read_table(p, columns=list(cols)) for p in paths]
    data: dict[str, Any] = {k: np.concatenate([t.column(k).to_numpy() for t in tables]) for k in cols}
    order = np.argsort(data["open_time_utc"], kind="stable")
    hours = (data["open_time_utc"][order].astype(np.int64)) // HOUR_MS
    keep = (hours <= last_slot) & (hours >= first_slot)
    return MarketSeries(symbol, hours[keep], data["open"][order].astype(np.float64)[keep],
                        data["close"][order].astype(np.float64)[keep],
                        data["quote_volume"][order].astype(np.float64)[keep])


def from_series(series: Series, qv: F64 | None = None) -> MarketSeries:
    return MarketSeries(series.symbol, series.hours, series.open, series.close,
                        np.zeros(len(series.hours)) if qv is None else qv)


class Market:
    """As-of marks, next-bar lookups and the causal liquidity statistic."""

    def __init__(self, series: dict[str, MarketSeries], first_day: int, last_day: int,
                 stale_gap_hours: int = 24, liq_lookback_days: int = 7, liq_min_bars: int = 48) -> None:
        self.series = series
        self.first_day, self.last_day = first_day, last_day
        self.g = stale_gap_hours
        self.lookback = liq_lookback_days * 24
        self.min_bars = liq_min_bars
        days = np.arange(first_day, last_day + 1, dtype=np.int64)
        self._idx: dict[str, I64] = {}
        for sym, s in series.items():
            self._idx[sym] = np.searchsorted(s.hours, days * 24 - 1, side="right").astype(np.int64) - 1
        self._liq_cache: dict[tuple[str, int], float | None] = {}

    def has(self, symbol: str) -> bool:
        return symbol in self.series

    def asof(self, symbol: str, day: int) -> tuple[float, int, bool] | None:
        """(last close known at D 00:15, age in hour slots, stranded) or None before the first bar.

        Age is 0 when the bar that opened at D-1 23:00 exists; > 0 means the mark is STALE.
        ``stranded`` is a retrospective valuation flag (never a decision input): the series has no
        later bar inside the window and the last bar is older than G hours."""
        s = self.series[symbol]
        i = int(self._idx[symbol][day - self.first_day])
        if i < 0:
            return None
        age = day * 24 - 1 - int(s.hours[i])
        return float(s.close[i]), age, bool(i == len(s.hours) - 1 and age > self.g)

    def first_bar(self, symbol: str, slot: int) -> int | None:
        s = self.series[symbol]
        i = int(np.searchsorted(s.hours, slot, side="left"))
        return i if i < len(s.hours) else None

    def median_qv(self, symbol: str, day: int) -> float | None:
        """Median hourly quote volume over the previous 7 days of bars completed and known at
        D 00:15 (slots up to 24D-1). Future volume never enters. None if fewer than min_bars."""
        key = (symbol, day)
        if key in self._liq_cache:
            return self._liq_cache[key]
        s = self.series[symbol]
        hi = int(np.searchsorted(s.hours, day * 24 - 1, side="right"))
        lo = int(np.searchsorted(s.hours, day * 24 - 1 - self.lookback + 1, side="left"))
        vals = s.qv[lo:hi]
        out = float(np.median(vals)) if len(vals) >= self.min_bars else None
        self._liq_cache[key] = out
        return out

    def gap_slots_between(self, symbol: str, slot_a: int, slot_b: int) -> int:
        """Missing hour slots in [slot_a, slot_b] (retrospective, reporting only)."""
        s = self.series[symbol]
        lo = int(np.searchsorted(s.hours, slot_a, side="left"))
        hi = int(np.searchsorted(s.hours, slot_b, side="right"))
        return max(0, (slot_b - slot_a + 1) - (hi - lo))


def btc_moving_averages(market: Market, first_day: int, last_day: int) -> dict[str, Any]:
    """As-of BTC daily reference prices and the 50 / 200 day means (full windows only)."""
    from ..targets.panel import Series, reference

    s = market.series["BTCUSDT"]
    full = Series("BTCUSDT", s.hours, s.open, s.close, s.close, s.close)
    d0 = first_day - 260
    ref = reference(full, d0, last_day)
    price = ref.price
    valid = ~np.isnan(price)
    out: dict[str, Any] = {"d0": d0}
    for w in (50, 200):
        ok = np.zeros(len(price), dtype=bool)
        ma = np.full(len(price), np.nan)
        csum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(price))])
        vsum = np.concatenate([[0], np.cumsum(valid.astype(np.int64))])
        if len(price) >= w:
            ok[w - 1:] = (vsum[w:] - vsum[:-w]) == w
            ma[w - 1:] = (csum[w:] - csum[:-w]) / w
        ma[~ok] = np.nan
        out[f"ma{w}"] = ma
    out["price"] = price
    return out


def datafile_root(layout: Layout, dataset: str = "candles_1h_v4") -> Path:
    return layout.dataset_dir(dataset)
