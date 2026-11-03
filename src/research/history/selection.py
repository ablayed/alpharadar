"""Selection diagnostic: were the months that file-level quarantine dropped stress periods?

Informational only. Recovered symbol-months are compared with the other spell months in the same
calendar month across assets; nothing here feeds back into any dataset or membership.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean, median
from typing import Any

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from .hourly_build import crash_window
from .store import Layout

HOUR_MS = 3_600_000
BUCKETS = ((1, 1, "1h"), (2, 3, "2-3h"), (4, 6, "4-6h"), (7, 24, "7-24h"), (25, 72, "25-72h"),
           (73, 10**9, ">72h"))
METRICS = ("rms_contiguous_return", "n_gap_returns", "gap_abs_mean", "gap_abs_max",
           "abs_month_return", "coverage", "max_drawdown")


def _bucket(missing: int) -> str:
    for lo, hi, name in BUCKETS:
        if lo <= missing <= hi:
            return name
    return ">72h"


def _load(layout: Layout, dataset: str, symbol: str) -> tuple[np.ndarray, np.ndarray]:
    files = sorted((layout.dataset_dir(dataset) / f"symbol={symbol}").glob(
        "year=*/month=*/part.parquet"))
    opens, closes = [], []
    for path in files:
        table = pq.ParquetFile(path).read(columns=["open_time_utc", "close"])
        opens.append(table.column("open_time_utc").to_numpy())
        closes.append(table.column("close").to_numpy())
    if not opens:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    o, c = np.concatenate(opens), np.concatenate(closes)
    order = np.argsort(o, kind="stable")
    return o[order], c[order]


def _month_ids(opens: np.ndarray) -> np.ndarray:
    return opens.astype("datetime64[ms]").astype("datetime64[M]").astype(np.int64)


def _label(month_id: int) -> str:
    return f"{1970 + month_id // 12}-{month_id % 12 + 1:02d}"


def _hours_in(month_id: int) -> int:
    start = np.datetime64(month_id, "M")
    return int((start + 1).astype("datetime64[h]").astype(np.int64)
               - start.astype("datetime64[h]").astype(np.int64))


def symbol_records(
    symbol: str, opens: np.ndarray, closes: np.ndarray, recovered: set[str], hist: Counter[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if len(opens) == 0:
        return out
    ids = _month_ids(opens)
    step = np.diff(opens)
    logret = np.log(closes[1:] / closes[:-1])
    for i in np.nonzero(step > HOUR_MS)[0]:
        kind = "within_month" if ids[i] == ids[i + 1] else "across_months"
        hist[f"{kind}:{_bucket(int(step[i] // HOUR_MS - 1))}"] += 1
        if _label(int(ids[i])) in recovered:
            hist[f"recovered_month:{_bucket(int(step[i] // HOUR_MS - 1))}"] += 1
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    bounds = np.r_[starts, len(ids)]
    for a, b in zip(bounds[:-1], bounds[1:], strict=False):
        month = _label(int(ids[a]))
        c = closes[a:b]
        pair_step = step[a:b - 1] if b - a > 1 else np.array([], dtype=np.int64)
        pair_ret = logret[a:b - 1] if b - a > 1 else np.array([], dtype=np.float64)
        contiguous = pair_ret[pair_step == HOUR_MS]
        gaps = np.abs(pair_ret[pair_step > HOUR_MS])
        peak = np.maximum.accumulate(c)
        out.append({
            "symbol": symbol, "month": month, "recovered": month in recovered,
            "rms_contiguous_return": float(np.sqrt(np.mean(contiguous ** 2)))
            if len(contiguous) else None,
            "n_gap_returns": int(len(gaps)),
            "gap_abs_mean": float(gaps.mean()) if len(gaps) else None,
            "gap_abs_max": float(gaps.max()) if len(gaps) else None,
            "abs_month_return": float(abs(np.log(c[-1] / c[0]))) if len(c) > 1 else None,
            "coverage": float((b - a) / _hours_in(int(ids[a]))),
            "max_drawdown": float(np.max((peak - c) / peak)),
        })
    return out


def _summ(values: list[float]) -> dict[str, Any]:
    return {"n": len(values), "mean": mean(values) if values else None,
            "median": median(values) if values else None}


def compare(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_calendar: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_calendar[r["month"]].append(r)
    matched = {m: rs for m, rs in by_calendar.items()
               if any(r["recovered"] for r in rs) and any(not r["recovered"] for r in rs)}
    result: dict[str, Any] = {"recovered_symbol_months": sum(r["recovered"] for r in records),
                              "other_symbol_months": sum(not r["recovered"] for r in records),
                              "calendar_months_matched": len(matched), "metrics": {}}
    for metric in METRICS:
        rec = [r[metric] for r in records if r["recovered"] and r[metric] is not None]
        oth = [r[metric] for r in records if not r["recovered"] and r[metric] is not None]
        diffs = []
        for rs in matched.values():
            a = [r[metric] for r in rs if r["recovered"] and r[metric] is not None]
            b = [r[metric] for r in rs if not r["recovered"] and r[metric] is not None]
            if a and b:
                diffs.append(mean(a) - mean(b))
        result["metrics"][metric] = {
            "recovered": _summ(rec), "other": _summ(oth),
            "same_calendar_month_mean_difference": mean(diffs) if diffs else None,
            "calendar_months_compared": len(diffs)}
    flagged_rec = flagged_oth = n_rec = n_oth = 0
    for rs in matched.values():
        drawdowns = np.array([r["max_drawdown"] for r in rs])
        threshold = float(np.quantile(drawdowns, 0.9, method="higher"))
        for r in rs:
            hit = r["max_drawdown"] >= threshold
            if r["recovered"]:
                n_rec += 1
                flagged_rec += int(hit)
            else:
                n_oth += 1
                flagged_oth += int(hit)
    result["top_decile_drawdown_share"] = {
        "basis": "per calendar month, threshold = 90th percentile of max drawdown across all "
                 "spell symbol-months of that month",
        "recovered": flagged_rec / n_rec if n_rec else None,
        "other": flagged_oth / n_oth if n_oth else None, "recovered_n": n_rec, "other_n": n_oth}
    return result


def diagnose(layout: Layout, recovered_pairs: set[tuple[str, str]]) -> dict[str, Any]:
    by_symbol: dict[str, set[str]] = defaultdict(set)
    for symbol, month in recovered_pairs:
        by_symbol[symbol].add(month)
    root = layout.dataset_dir("candles_1h_v3")
    records: list[dict[str, Any]] = []
    hist: Counter[str] = Counter()
    present_special: dict[str, set[int]] = {}
    for sym_dir in sorted(root.glob("symbol=*")):
        symbol = sym_dir.name.split("=", 1)[1]
        opens, closes = _load(layout, "candles_1h_v3", symbol)
        records.extend(symbol_records(symbol, opens, closes, by_symbol.get(symbol, set()), hist))
        if symbol in ("LUNAUSDT", "FTTUSDT"):
            present_special[symbol] = {int(x) for x in opens}
    btc_after = btc_before = 0
    months = ("2017-12", "2018-01", "2018-02")
    for dataset, key in (("candles_1h_v2", "before"), ("candles_1h_v3", "after")):
        opens, _ = _load(layout, dataset, "BTCUSDT")
        ids = _month_ids(opens) if len(opens) else np.array([], dtype=np.int64)
        count = int(sum(1 for i in ids if _label(int(i)) in months))
        if key == "before":
            btc_before = count
        else:
            btc_after = count
    expected = sum(_hours_in(int(np.datetime64(m, "M").astype(np.int64))) for m in months)
    return {
        "comparison": compare(records),
        "gap_histogram": dict(sorted(hist.items())),
        "gap_buckets": [b[2] for b in BUCKETS],
        "btc_2017_12_to_2018_02": {"hours_expected": expected, "hours_before": btc_before,
                                   "hours_after": btc_after,
                                   "coverage_before": btc_before / expected,
                                   "coverage_after": btc_after / expected},
        "continuity": [crash_window("LUNAUSDT", "2022-05", present_special.get("LUNAUSDT", set())),
                       crash_window("FTTUSDT", "2022-11", present_special.get("FTTUSDT", set()))],
        "symbol_months_total": len(records),
    }
