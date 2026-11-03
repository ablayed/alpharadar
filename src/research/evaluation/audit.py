"""Hand-audit sample for label_spec_v1: 25 seeded random eligible rows plus four special traces.

Every trace is recomputed with plain Python loops straight from the stored bars (independent of
the vectorised label code) and compared with ``labels_v1``.
"""
from __future__ import annotations

import argparse
import csv
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..history.store import Layout
from ..targets import labels as L
from ..targets.panel import Series, load_series
from . import run as RUN

HOUR_MS = 3_600_000
DAY_MS = 86_400_000
COLUMNS = (
    "trace_id", "kind", "symbol", "decision_date", "decision_time_utc", "horizon_days",
    "asof_reason", "ref_bar_open_utc", "ref_price", "ref_is_exact_bar", "sigma_past_daily",
    "sigma_window_first_price_day", "sigma_window_last_price_day", "contiguous_daily_prices",
    "theta_primary", "theta_secondary", "end_bar_open_utc", "end_price", "missing_hour_slots_at_end",
    "censor_code", "r_log", "class_primary", "class_secondary", "evaluation_quality", "xs_rank",
    "mae", "mfe", "recomputed_matches_labels_v1", "note",
)


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _bar_at(series: Series, slot: int) -> tuple[float, int] | None:
    i = int(np.searchsorted(series.hours, slot))
    if i < len(series.hours) and int(series.hours[i]) == slot:
        return float(series.close[i]), slot
    return None


def _ref(series: Series, day: int) -> tuple[float, int, bool] | None:
    got = _bar_at(series, day * 24 - 1)
    if got:
        return got[0], got[1], True
    got = _bar_at(series, day * 24 - 2)
    return (got[0], got[1], False) if got else None


def trace(series: Series, day: int, h: int, last_global_hour: int) -> dict[str, Any]:
    """Slow, explicit recomputation of one label row."""
    out: dict[str, Any] = {}
    ref = _ref(series, day)
    if ref is None:
        return {"asof_reason": "STALE_INPUT"}
    price, hour, exact = ref
    out.update(ref_price=price, ref_bar_open_utc=_iso(hour * HOUR_MS), ref_is_exact_bar=exact)
    prices = [_ref(series, day - k) for k in range(60, -1, -1)]
    contiguous = sum(1 for x in prices[::-1] if x is not None)
    sigma = math.nan
    if all(x is not None for x in prices):
        logs = [math.log(x[0]) for x in prices if x is not None]
        rets = [b - a for a, b in zip(logs, logs[1:], strict=False)]
        mean = sum(rets) / len(rets)
        sigma = math.sqrt(sum((r - mean) ** 2 for r in rets) / (len(rets) - 1))
    out.update(sigma_past_daily=sigma, contiguous_daily_prices=contiguous,
               sigma_window_first_price_day=_iso((day - 60) * DAY_MS)[:10],
               sigma_window_last_price_day=_iso(day * DAY_MS)[:10])
    slot = (day + h) * 24 - 1
    i = int(np.searchsorted(series.hours, slot, side="right")) - 1
    censor = ""
    end_price = math.nan
    missing = None
    if i < 0:
        censor = "NO_DATA"
    else:
        end_hour = int(series.hours[i])
        missing = slot - end_hour
        if slot > last_global_hour:
            censor = "IMMATURE"
        elif series.last_hour < slot:
            censor = "CENSORED_END_OF_SERIES"
        elif missing > L.GAP_HOURS:
            censor = "CENSORED_BY_GAP"
        else:
            end_price = float(series.close[i])
            out["end_bar_open_utc"] = _iso(end_hour * HOUR_MS)
    out.update(end_price=end_price, missing_hour_slots_at_end=missing, censor_code=censor)
    r = math.log(end_price / price) if not math.isnan(end_price) else math.nan
    out["r_log"] = r
    for name, k in (("primary", L.K_PRIMARY), ("secondary", L.K_SECONDARY)):
        theta = max(L.DELTA, k * sigma * math.sqrt(h)) if not math.isnan(sigma) else math.nan
        out[f"theta_{name}"] = theta
        if math.isnan(r) or math.isnan(theta):
            out[f"class_{name}"] = ""
        else:
            out[f"class_{name}"] = "UP" if r > theta else "DOWN" if r < -theta else "SIDEWAYS"
    return out


def _row_index(d: dict[str, Any], symbol: str, day: int, h: int) -> int | None:
    m = (d["symbol"] == symbol) & (d["day"] == day) & (d["horizon"] == h)
    idx = np.nonzero(m)[0]
    return int(idx[0]) if len(idx) else None


def cmd_audit(args: argparse.Namespace) -> int:
    layout = Layout(Path("data/research"))
    d = RUN.development_labels()
    last_global = max(s.last_hour for s in (load_series(layout, "BTCUSDT"),) if s)
    cache: dict[str, Series] = {}

    def series_of(sym: str) -> Series:
        if sym not in cache:
            loaded = load_series(layout, sym)
            assert loaded is not None
            cache[sym] = loaded
        return cache[sym]

    rng = np.random.default_rng(RUN.SEEDS["audit"])
    eligible = np.nonzero((d["reason"] == 0) & (d["censor"] == 0))[0]
    picks = sorted(rng.choice(eligible, size=25, replace=False).tolist())
    cases: list[tuple[str, str, int, int, str]] = [
        ("RANDOM", str(d["symbol"][i]), int(d["day"][i]), int(d["horizon"][i]), "") for i in picks]

    def day_of(iso: str) -> int:
        return int(np.datetime64(iso, "D").astype(np.int64))

    cases.append(("LUNA_MAY_2022_GAP", "LUNAUSDT", day_of("2022-05-10"), 14,
                  "LUNA halt: endpoint falls in the 437-hour gap"))
    cases.append(("FTT_NOV_2022", "FTTUSDT", day_of("2022-11-05"), 14,
                  "FTT: archives absent 2022-12..2023-08; later bars exist, so a gap, not an end"))
    end_rows = np.nonzero((d["censor"] == L.CENSOR_CODES.index("CENSORED_END_OF_SERIES"))
                          & (d["horizon"] == 28) & (d["reason"] == 0))[0]
    last = end_rows[np.argmax(d["day"][end_rows])]
    cases.append(("DELISTED_FINAL_MONTH", str(d["symbol"][last]), int(d["day"][last]), 28,
                  "series ends before t+h"))
    disputed = np.nonzero((d["quality"] != 0) & (d["censor"] == 0) & (d["reason"] == 0))[0]
    first_disp = disputed[0]
    cases.append(("PRICE_DISPUTED_DAY", str(d["symbol"][first_disp]), int(d["day"][first_disp]),
                  int(d["horizon"][first_disp]), "evaluation_quality only; eligibility unchanged"))
    rows = []
    for n, (kind, symbol, day, h, note) in enumerate(cases, start=1):
        series = series_of(symbol)
        t = trace(series, day, h, last_global)
        idx = _row_index(d, symbol, day, h)
        row: dict[str, Any] = {
            "trace_id": n, "kind": kind, "symbol": symbol, "decision_date": _iso(day * DAY_MS)[:10],
            "decision_time_utc": _iso(day * DAY_MS + 15 * 60_000), "horizon_days": h, "note": note,
            "asof_reason": t.get("asof_reason", ""), **{k: v for k, v in t.items() if k in COLUMNS}}
        if idx is None:
            row["recomputed_matches_labels_v1"] = "NOT_IN_LABELS_V1 (symbol outside that month's universe)"
        else:
            row["asof_reason"] = L.REASON_CODES[int(d["reason"][idx])]
            row["evaluation_quality"] = L.QUALITY_CODES[int(d["quality"][idx])]
            row["xs_rank"] = d["xs_rank"][idx]
            row["mae"], row["mfe"] = d["mae"][idx], d["mfe"][idx]
            same = True
            if t.get("censor_code", "") != L.CENSOR_CODES[int(d["censor"][idx])]:
                same = False
            if not math.isnan(t.get("r_log", math.nan)):
                same &= bool(abs(t["r_log"] - float(d["r"][idx])) < 1e-12)
                same &= t["class_primary"] == (L.CLASS_NAMES[int(d["class_primary"][idx])]
                                                if d["class_primary"][idx] >= 0 else "")
                same &= t["class_secondary"] == (L.CLASS_NAMES[int(d["class_secondary"][idx])]
                                                  if d["class_secondary"][idx] >= 0 else "")
            row["recomputed_matches_labels_v1"] = same
        rows.append(row)
    path = RUN.ARTIFACTS / "label_audit_sample.csv"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    bad = [r["trace_id"] for r in rows if r["recomputed_matches_labels_v1"] is False]
    print(f"audit rows={len(rows)} mismatches={bad}")
    return 0
