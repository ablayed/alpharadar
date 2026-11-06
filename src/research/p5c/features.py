"""Parameterised ``features_v1`` builder for the holdout (formulas imported from the frozen module).

The frozen ``features_v1.build`` hard-codes a cap at 2026-03-01 and always opens every symbol
partition (including protected months). This builder uses exactly the same helpers and feature
definitions but (a) reads only the partitions below an explicit exclusive bar-open cap, (b) goes
through ``DataAccess`` and (c) returns arrays instead of writing a file. Its equality with the stored
``features_v1.parquet`` on development observations is tested (atol 1e-12, exact NaN masks).
"""
from __future__ import annotations

import glob
import re
from typing import Any

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..features import features_v1 as FV
from ..targets import panel
from . import constants as K
from .access import DataAccess

DAY_MS = 86_400_000
NAMES = tuple(FV.NAMES)


def _ym(day: int) -> tuple[int, int]:
    d = K.EPOCH.fromordinal(K.EPOCH.toordinal() + day)
    return d.year, d.month


def _partition_paths(access: DataAccess, symbol: str, lo_ym: tuple[int, int], hi_ym: tuple[int, int]
                     ) -> list[str]:
    root = access.layout.dataset_dir("candles_1h_v4") / f"symbol={symbol}"
    out = []
    for p in sorted(glob.glob(str(root / "year=*" / "month=*" / "part.parquet"))):
        m = re.search(r"year=(\d+).month=(\d+)", p.replace("\\", "/"))
        if m and lo_ym <= (int(m.group(1)), int(m.group(2))) <= hi_ym:
            out.append(p)
    return out


def _symbol_data(access: DataAccess, role: str, symbol: str, history_start: int, d1: int,
                 cap_day: int) -> tuple[panel.Series | None, np.ndarray[Any, Any], np.ndarray[Any, Any], int]:
    """Hourly series (bars with open < cap_day), daily quote volume / trade counts, first bar hour."""
    cap_ms = cap_day * DAY_MS
    hi = _ym(cap_day - 1)
    all_paths = _partition_paths(access, symbol, (0, 0), hi)
    if not all_paths:
        return None, np.full(d1 - history_start + 1, np.nan), np.full(d1 - history_start + 1, np.nan), -1
    # first bar of the whole symbol history (listing age) from the earliest partition only
    first_tbl = pq.read_table(all_paths[0], columns=["open_time_utc"],
                              filters=[("open_time_utc", "<", cap_ms)])
    first_hour = int(first_tbl.column("open_time_utc").to_numpy().min()) // panel.HOUR_MS
    lo = _ym(history_start - 30)
    paths = [p for p in all_paths
             if lo <= tuple(int(x) for x in re.search(r"year=(\d+).month=(\d+)", p.replace("\\", "/")).groups())]  # type: ignore[union-attr]
    for p in paths:
        access.check_path(p, role)
    access.log.add(kind="hourly", role=role, symbol=symbol, path=str(paths[0]) if paths else "",
                   n_partitions=len(paths), cap_open_ms=cap_ms, mode=access.mode.value,
                   classification=("DEVELOPMENT" if cap_day <= K.PROTECTED_FIRST_DAY else "PROTECTED"))
    cols = ("open_time_utc", "open", "high", "low", "close", "quote_volume", "trade_count")
    tables = [pq.read_table(p, columns=list(cols), filters=[("open_time_utc", "<", cap_ms)]) for p in paths]
    tables = [t for t in tables if t.num_rows]
    n = d1 - history_start + 1
    if not tables:
        return None, np.full(n, np.nan), np.full(n, np.nan), first_hour
    data = {k: np.concatenate([t.column(k).to_numpy() for t in tables]) for k in cols}
    order = np.argsort(data["open_time_utc"], kind="stable")
    open_ms = data["open_time_utc"][order].astype(np.int64)
    if np.any(np.diff(open_ms) <= 0):
        raise ValueError(f"{symbol}: duplicate or non-monotonic bars")
    hours_all = open_ms // panel.HOUR_MS
    series = panel.Series(symbol, hours_all, data["open"][order].astype(np.float64),
                          data["high"][order].astype(np.float64), data["low"][order].astype(np.float64),
                          data["close"][order].astype(np.float64))
    qvs = data["quote_volume"][order].astype(np.float64)
    tcs = data["trade_count"][order].astype(np.float64)
    day_ids = hours_all // 24
    unique_days, starts = np.unique(day_ids, return_index=True)
    ends = np.r_[starts[1:], len(day_ids)]
    qv = np.full(n, np.nan)
    trades = np.full(n, np.nan)
    for day, start, end in zip(unique_days, starts, ends, strict=True):
        if day < history_start or day > d1 or day >= cap_day:
            continue
        idx = slice(int(start), int(end))
        if end - start == 24 and np.array_equal(hours_all[idx] % 24, np.arange(24)) \
                and np.isfinite(qvs[idx]).all() and np.isfinite(tcs[idx]).all():
            qv[day - history_start] = float(qvs[idx].sum())
            trades[day - history_start] = float(tcs[idx].sum())
    return series, qv, trades, first_hour


def build_features(access: DataAccess, role: str, row_days: np.ndarray[Any, Any],
                   row_symbols: np.ndarray[Any, Any], row_eligible: np.ndarray[Any, Any],
                   cap_day: int) -> dict[str, np.ndarray[Any, Any]]:
    """Feature arrays aligned to the supplied (day, symbol) population; mirrors ``features_v1.build``."""
    row_days = np.asarray(row_days, dtype=np.int64)
    symbols = sorted({str(s) for s in row_symbols})
    days = np.unique(row_days)
    d0, d1 = int(days.min()), int(days.max())
    if d1 >= cap_day:
        raise ValueError("a requested decision day lies at or beyond the feature cap")
    history_start = d0 - 250
    n_days = d1 - history_start + 1
    day_rows: dict[str, dict[int, dict[str, float]]] = {}
    btc_data: dict[str, Any] | None = None
    day_set = [int(d) for d in days]
    for symbol in symbols:
        series, qv, trades, first_hour = _symbol_data(access, role, symbol, history_start, d1, cap_day)
        if series is None:
            continue
        qv_asof = np.r_[np.nan, qv[:-1]]
        trades_asof = np.r_[np.nan, trades[:-1]]
        ref = panel.reference(series, history_start, d1)
        sf = panel.symbol_features(ref)
        price = ref.price
        ret = np.full(n_days, np.nan)
        if n_days > 1:
            with np.errstate(invalid="ignore", divide="ignore"):
                ret[1:] = np.log(price[1:] / price[:-1])
        feat: dict[str, np.ndarray[Any, Any]] = {}
        for width in (7, 14, 28, 56, 90):
            feat[f"ret{width}"] = panel.lagged_log_return(price, width)
        feat["z28"] = sf.z28.copy()
        feat["distance90"] = FV._distance_from_rolling_high(price)
        for width in (20, 50, 200):
            ratio = np.full(n_days, np.nan)
            mean = FV._rolling_mean(price, width)
            ok = np.isfinite(price) & np.isfinite(mean) & (mean > 0)
            ratio[ok] = price[ok] / mean[ok]
            feat[f"sma{width}"] = ratio
        feat["vol14"] = panel.rolling_sigma(price, 14)
        feat["vol60"] = panel.rolling_sigma(price, 60)
        downvol = np.full(n_days, np.nan)
        for end in range(60, n_days):
            window = ret[end - 59:end + 1]
            if np.isfinite(window).all():
                downvol[end] = float(np.sqrt(np.mean(np.minimum(window, 0.0) ** 2)))
        feat["downvol60"] = downvol
        feat["mdd90"] = FV._rolling_drawdown(price)
        qv7, qv28, qv90 = (FV._rolling_mean(qv_asof, n) for n in (7, 28, 90))
        feat["qv7"] = FV._ratio_log(qv7, qv90)
        feat["qv28"] = FV._ratio_log(qv28, qv90)
        feat["qv30"] = FV._rolling_mean(qv_asof, 30)
        recent28 = np.full(n_days, np.nan)
        if n_days >= 28:
            for i in range(27, n_days):
                w = trades_asof[i - 27:i + 1]
                if np.isfinite(w).all():
                    recent28[i] = np.sum(w)
        prev_trade28 = np.full(n_days, np.nan)
        for i in range(55, n_days):
            w = trades_asof[i - 55:i - 27]
            if np.isfinite(w).all():
                prev_trade28[i] = np.sum(w)
        feat["trade28"] = FV._ratio_log(recent28, prev_trade28)
        feat["listing_age"] = (np.arange(history_start, d1 + 1, dtype=np.int64) - (first_hour // 24)).astype(np.float64)
        for values in feat.values():
            values[~np.isfinite(values)] = np.nan
        day_rows[symbol] = {d: {key: float(value[d - history_start]) for key, value in feat.items()}
                            for d in day_set}
        if symbol == "BTCUSDT":
            regime = panel.btc_regime(ref)
            btc_data = {"ret7": feat["ret7"], "ret28": sf.r28, "ret90": feat["ret90"],
                        "above200": regime.above_ma200, "available": regime.available,
                        "vol30": regime.vol30, "sma50": feat["sma50"]}
    if btc_data is None:
        raise RuntimeError("BTC feature reference is unavailable")

    n = len(row_days)
    data: dict[str, np.ndarray[Any, Any]] = {name: np.full(n, np.nan) for name in NAMES}
    qv30_cross: dict[int, list[float]] = {}
    for i, (day, symbol) in enumerate(zip(row_days, row_symbols, strict=True)):
        fs = day_rows.get(str(symbol), {}).get(int(day))
        if fs is None:
            continue
        for name, key in ((NAMES[0], "ret7"), (NAMES[1], "ret14"), (NAMES[2], "ret28"),
                          (NAMES[3], "ret56"), (NAMES[4], "ret90"), (NAMES[5], "z28"),
                          (NAMES[6], "distance90"), (NAMES[7], "sma20"), (NAMES[8], "sma50"),
                          (NAMES[9], "sma200"), (NAMES[10], "vol14"), (NAMES[11], "vol60"),
                          (NAMES[12], "downvol60"), (NAMES[13], "mdd90"), (NAMES[14], "qv7"),
                          (NAMES[15], "qv28"), (NAMES[17], "ret7"), (NAMES[18], "ret28"),
                          (NAMES[19], "ret90"), (NAMES[29], "trade28"), (NAMES[28], "listing_age")):
            data[name][i] = fs.get(key, np.nan)
        pos = int(day) - history_start
        data[NAMES[17]][i] -= float(btc_data["ret7"][pos])
        data[NAMES[18]][i] -= float(btc_data["ret28"][pos])
        data[NAMES[19]][i] -= float(btc_data["ret90"][pos])
        data[NAMES[23]][i] = float(btc_data["ret28"][pos])
        data[NAMES[24]][i] = float(bool(btc_data["above200"][pos])) if bool(btc_data["available"][pos]) else np.nan
        data[NAMES[25]][i] = float(btc_data["vol30"][pos])
        if row_eligible[i]:
            qv30_cross.setdefault(int(day), []).append(float(fs.get("qv30", np.nan)))
    for i, (day, symbol) in enumerate(zip(row_days, row_symbols, strict=True)):
        fs = day_rows.get(str(symbol), {}).get(int(day))
        if fs is None or not row_eligible[i]:
            continue
        vols = np.asarray(qv30_cross.get(int(day), []), dtype=np.float64)
        vols = vols[np.isfinite(vols) & (vols > 0)]
        median = float(np.median(vols)) if len(vols) else np.nan
        data[NAMES[16]][i] = FV._ratio_log(np.asarray([fs.get("qv30", np.nan)]), np.asarray([median]))[0]
    for day in days:
        idx = np.flatnonzero(row_days == day)
        for source_name, dest_name in ((NAMES[2], NAMES[20]), (NAMES[5], NAMES[21]), (NAMES[16], NAMES[22])):
            data[dest_name][idx] = FV._eligible_percentile_rank(data[source_name][idx], row_eligible[idx])
        sma = data[NAMES[8]][idx]
        valid_sma = row_eligible[idx] & np.isfinite(sma)
        data[NAMES[26]][idx] = float(np.mean(sma[valid_sma] > 1.0)) if valid_sma.any() else np.nan
        r28 = data[NAMES[2]][idx]
        finite = r28[row_eligible[idx] & np.isfinite(r28)]
        data[NAMES[27]][idx] = float(np.std(finite, ddof=1)) if len(finite) > 1 else np.nan
    return data
