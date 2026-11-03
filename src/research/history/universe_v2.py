"""universe_membership_v2: v1 rules plus the months recovered under partial_session_policy_v1.

v1 is never modified. Recovered months only add *complete* days (a shortened candle is excluded
from completeness and ranking); whether an interruption later proved temporary or terminal is a
retrospective label and never an input.
"""
from __future__ import annotations

import csv
import io
from collections import defaultdict
from typing import Any

from .hourly_plan import spell_files
from .p3b1 import read_daily_bars
from .plans import object_bytes
from .store import Layout
from .universe import DailyBar, next_month

DIFF_COLUMNS = ("decision_month", "symbol", "change", "v1_value", "v2_value", "cause")
UNIVERSE_V2_PARQUET = "universe_membership_v2.parquet"


def bars_v2(layout: Layout) -> dict[str, list[DailyBar]]:
    bars = read_daily_bars(layout, "candles_1d_archive")
    for symbol, extra in read_daily_bars(layout, "candles_1d_recovered").items():
        bars.setdefault(symbol, []).extend(extra)
    return bars


def recovered_months(layout: Layout) -> dict[str, set[str]]:
    """symbol -> months (YYYY-MM) with recovered 1d rows, from the recovered dataset layout."""
    out: dict[str, set[str]] = defaultdict(set)
    root = layout.dataset_dir("candles_1d_recovered")
    if root.exists():
        for path in root.glob("symbol=*/year=*/month=*/part.parquet"):
            parts = {p.split("=")[0]: p.split("=")[1] for p in path.parent.parts[-3:]}
            out[parts["symbol"]].add(f"{parts['year']}-{int(parts['month']):02d}")
    return dict(out)


def _previous_months(month: str, count: int) -> set[str]:
    year, mon = (int(x) for x in month.split("-"))
    out = set()
    for k in range(1, count + 1):
        index = year * 12 + mon - 1 - k
        out.add(f"{index // 12}-{index % 12 + 1:02d}")
    return out


def universe_diff(
    v1: list[dict[str, Any]], v2: list[dict[str, Any]], recovered: dict[str, set[str]],
    ns: tuple[int, ...],
) -> list[dict[str, Any]]:
    """Every (month, symbol) whose eligibility, reason or top-N membership differs, with cause."""
    old = {(r["decision_month"], r["symbol"]): r for r in v1}
    new = {(r["decision_month"], r["symbol"]): r for r in v2}
    affected_months = {m for m in {r["decision_month"] for r in v2}}
    direct: set[tuple[str, str]] = set()
    for symbol, months in recovered.items():
        for month in affected_months:
            if months & _previous_months(month, 2):
                direct.add((month, symbol))
    changed: list[dict[str, Any]] = []
    for key in sorted(set(old) | set(new)):
        a, b = old.get(key), new.get(key)
        month, symbol = key
        if a is None or b is None:
            changed.append({"decision_month": month, "symbol": symbol, "change": "ROW_ADDED"
                            if a is None else "ROW_REMOVED", "v1_value": "" if a is None else "row",
                            "v2_value": "" if b is None else "row", "cause": "OTHER"})
            continue
        diffs: list[tuple[str, Any, Any]] = []
        if a["eligible"] != b["eligible"]:
            diffs.append(("ELIGIBILITY_GAINED" if b["eligible"] else "ELIGIBILITY_LOST",
                          a["eligible"], b["eligible"]))
        elif a["reason"] != b["reason"]:
            diffs.append(("REASON_CHANGED", a["reason"], b["reason"]))
        for n in ns:
            if a[f"in_top_{n}"] != b[f"in_top_{n}"]:
                diffs.append((f"TOP_{n}_ENTERED" if b[f"in_top_{n}"] else f"TOP_{n}_LEFT",
                              a[f"in_top_{n}"], b[f"in_top_{n}"]))
        for change, before, after in diffs:
            cause = ("RECOVERED_MONTH_IN_TRAILING_WINDOW" if key in direct
                     else "DISPLACED_BY_RECOVERED_SYMBOL" if any(
                         m == month for m, _ in direct) else "OTHER")
            changed.append({"decision_month": month, "symbol": symbol, "change": change,
                            "v1_value": before, "v2_value": after, "cause": cause})
    return changed


def diff_csv(rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=DIFF_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def extra_spells(
    v2: list[dict[str, Any]], covered: dict[str, list[str]], inventory_rows: list[dict[str, Any]],
    ns: tuple[int, ...],
) -> dict[str, Any]:
    """1h files that v2 membership would need beyond the files already planned (N=100, v1).
    Listed with exact bytes for a later decision; nothing is downloaded."""
    have = {(s, m) for s, months in covered.items() for m in months}
    by_key = {(r["symbol"], r["interval"], r["month"]): r for r in inventory_rows}
    result: dict[str, Any] = {"downloaded": False, "by_n": {}}
    for n in ns:
        files = spell_files(v2, inventory_rows, n)
        extra = sorted((s, m) for s, months in files.items() for m in months if (s, m) not in have)
        result["by_n"][str(n)] = {
            "extra_files": len(extra),
            "extra_bytes_exact": sum(object_bytes(by_key[(s, "1h", m)]) for s, m in extra),
            "extra_symbols": sorted({s for s, _ in extra}),
            "files": [f"{s}-1h-{m}.zip" for s, m in extra],
        }
    result["basis"] = "compared with the N=100 v1 spell files already planned/downloaded"
    return result


__all__ = ["bars_v2", "diff_csv", "extra_spells", "next_month", "recovered_months", "universe_diff"]
