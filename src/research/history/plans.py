"""Download plans computed from the exact archive inventory (P3b-1): daily plan, pre-flight
budget gate, staged fallback plan and per-spell 1h windows for P3b-2. Nothing here downloads."""
from __future__ import annotations

import json
import math
from calendar import monthrange
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .archive import REQUEST_OVERHEAD_BYTES, ArchiveFile
from .inventory import LATEST_COMPLETE_MONTH
from .pipeline import PlanItem
from .universe import next_month

MIN_INTERVAL_SECONDS = 0.2  # 5 requests per second
MAX_LABEL_HORIZON_DAYS = 28
DEFAULT_MAX_LOOKBACK_DAYS = 210
DEFAULT_AVAILABILITY_BUFFER_DAYS = 30
TRAILING_PAD_DAYS = 31
RECOMMENDED_CAP_FACTOR = 1.25


def object_bytes(row: dict[str, Any]) -> int:
    """Exact budget charge for one object: ZIP + checksum bodies and two request overheads."""
    return int(row["size_bytes"]) + int(row["checksum_size_bytes"]) + 2 * REQUEST_OVERHEAD_BYTES


def daily_plan(
    rows: list[dict[str, Any]], eligible: set[str], latest: str = LATEST_COMPLETE_MONTH
) -> tuple[list[PlanItem], dict[str, dict[str, Any]], list[str]]:
    """(a) every 1d month of each eligible symbol up to ``latest``; (b) the 1h month matching the
    symbol's final 1d month when that is earlier than ``latest`` (its last row may be partial)."""
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {
        (r["symbol"], r["interval"], r["month"]): r for r in rows}
    daily: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r["interval"] == "1d" and r["symbol"] in eligible and r["month"] <= latest:
            daily[r["symbol"]].append(r["month"])
    items: list[PlanItem] = []
    meta: dict[str, dict[str, Any]] = {}
    missing_terminal: list[str] = []
    for symbol in sorted(daily):
        months = sorted(daily[symbol])
        for month in months:
            file = ArchiveFile(symbol, "1d", month)
            items.append(PlanItem(file, "GET", "p3b1 daily history"))
            meta[file.filename] = by_key[(symbol, "1d", month)]
        last = months[-1]
        if last < latest:
            row = by_key.get((symbol, "1h", last))
            if row is None:
                missing_terminal.append(f"{symbol}-1h-{last}")
                continue
            file = ArchiveFile(symbol, "1h", last)
            items.append(PlanItem(file, "GET", "p3b1 terminal reconciliation"))
            meta[file.filename] = row
    return items, meta, missing_terminal


def preflight(
    items: list[PlanItem], meta: dict[str, dict[str, Any]], *, listing_bytes_spent: int,
    cap_bytes: int, missing_terminal: list[str],
) -> dict[str, Any]:
    a = [meta[i.file.filename] for i in items if i.file.interval == "1d"]
    b = [meta[i.file.filename] for i in items if i.file.interval == "1h"]
    bytes_a, bytes_b = sum(map(object_bytes, a)), sum(map(object_bytes, b))
    total = bytes_a + bytes_b + listing_bytes_spent
    requests = 2 * (len(a) + len(b))
    return {
        "cap_bytes": cap_bytes,
        "listing_bytes_already_spent": listing_bytes_spent,
        "a_daily_files": len(a), "a_daily_bytes_exact": bytes_a,
        "b_terminal_1h_files": len(b), "b_terminal_1h_bytes_exact": bytes_b,
        "terminal_1h_missing_in_inventory": sorted(missing_terminal),
        "total_bytes_exact": total,
        "headroom_bytes": cap_bytes - total,
        "fits_cap": total <= cap_bytes,
        "bytes_basis": "ZIP + checksum object sizes from the inventory plus 512 B per request "
                       "(the charge the budget client applies)",
        "requests_for_downloads": requests,
        "minimum_duration_seconds_at_5_rps": math.ceil(requests * MIN_INTERVAL_SECONDS),
        "minimum_duration_hours_at_5_rps": round(requests * MIN_INTERVAL_SECONDS / 3600, 2),
    }


def staged_plan(
    items: list[PlanItem], meta: dict[str, dict[str, Any]], cap_bytes: int, spent: int
) -> dict[str, Any]:
    """Deterministic acquisition stages (one per calendar year of 1d months, then terminal 1h)."""
    stages: dict[str, list[PlanItem]] = defaultdict(list)
    for item in items:
        key = "terminal_1h" if item.file.interval == "1h" else f"1d_{item.file.period[:4]}"
        stages[key].append(item)
    out = []
    running = spent
    for name in sorted(stages, key=lambda k: (k == "terminal_1h", k)):
        size = sum(object_bytes(meta[i.file.filename]) for i in stages[name])
        running += size
        out.append({"stage": name, "files": len(stages[name]), "bytes_exact": size,
                    "cumulative_bytes_with_listing": running,
                    "fits_cap_if_run_in_order": running <= cap_bytes})
    return {"cap_bytes": cap_bytes, "listing_bytes_already_spent": spent, "stages": out,
            "note": "the cap is never raised automatically; run stages in order within the cap"}


# ---------------------------------------------------------------------------------------------
# P3b-2: per-spell 1h windows
# ---------------------------------------------------------------------------------------------

def _month_index(month: str) -> int:
    year, mon = (int(x) for x in month.split("-"))
    return year * 12 + mon - 1


def _month_from_index(index: int) -> str:
    return f"{index // 12}-{index % 12 + 1:02d}"


def spells(months: list[str]) -> list[tuple[str, str]]:
    """Runs of consecutive months. A coin that leaves and re-enters has several spells."""
    ordered = sorted(set(months), key=_month_index)
    out: list[tuple[str, str]] = []
    for month in ordered:
        if out and _month_index(month) == _month_index(out[-1][1]) + 1:
            out[-1] = (out[-1][0], month)
        else:
            out.append((month, month))
    return out


def spell_window(
    spell: tuple[str, str], *, max_lookback_days: int, availability_buffer_days: int
) -> tuple[str, str]:
    """1h month window: [spell start - lookback - buffer, spell end + 28 d + 31 d]."""
    year, mon = (int(x) for x in spell[0].split("-"))
    start = date(year, mon, 1) - timedelta(days=max_lookback_days + availability_buffer_days)
    year, mon = (int(x) for x in spell[1].split("-"))
    end = date(year, mon, monthrange(year, mon)[1]) + timedelta(
        days=MAX_LABEL_HORIZON_DAYS + TRAILING_PAD_DAYS)
    return f"{start.year}-{start.month:02d}", f"{end.year}-{end.month:02d}"


def merge_windows(windows: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Merge only windows that overlap or touch; never span the gap between separate ones."""
    out: list[tuple[str, str]] = []
    for first, last in sorted(windows, key=lambda w: (_month_index(w[0]), _month_index(w[1]))):
        if out and _month_index(first) <= _month_index(out[-1][1]) + 1:
            if _month_index(last) > _month_index(out[-1][1]):
                out[-1] = (out[-1][0], last)
        else:
            out.append((first, last))
    return out


def clip_window(window: tuple[str, str], available: list[str]) -> tuple[str, str] | None:
    inside = [m for m in available if _month_index(window[0]) <= _month_index(m) <= _month_index(window[1])]
    return (min(inside), max(inside)) if inside else None


def p3b2_plan(
    membership: list[dict[str, Any]], inventory_rows: list[dict[str, Any]], ns: tuple[int, ...],
    *, max_lookback_days: int = DEFAULT_MAX_LOOKBACK_DAYS,
    availability_buffer_days: int = DEFAULT_AVAILABILITY_BUFFER_DAYS,
) -> dict[str, Any]:
    """Exact 1h files/bytes per N from per-spell windows. Downloads nothing."""
    h1: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in inventory_rows:
        if r["interval"] == "1h" and r["month"] <= LATEST_COMPLETE_MONTH:
            h1[r["symbol"]][r["month"]] = r
    result: dict[str, Any] = {}
    for n in ns:
        by_symbol: dict[str, list[str]] = defaultdict(list)
        for row in membership:
            if row[f"in_top_{n}"]:
                by_symbol[row["symbol"]].append(row["decision_month"])
        files = bytes_total = spell_count = window_count = 0
        windows_out: list[dict[str, Any]] = []
        for symbol in sorted(by_symbol):
            available = sorted(h1.get(symbol, {}))
            raw_spells = spells(by_symbol[symbol])
            spell_count += len(raw_spells)
            clipped = []
            for sp in raw_spells:
                window = clip_window(spell_window(sp, max_lookback_days=max_lookback_days,
                                                  availability_buffer_days=availability_buffer_days),
                                     available)
                if window:
                    clipped.append(window)
            merged = merge_windows(clipped)
            window_count += len(merged)
            wanted: set[str] = set()
            for first, last in merged:
                months = [m for m in available if _month_index(first) <= _month_index(m) <= _month_index(last)]
                wanted.update(months)
                windows_out.append({"symbol": symbol, "first_month": first, "last_month": last,
                                    "files": len(months)})
            files += len(wanted)
            bytes_total += sum(object_bytes(h1[symbol][m]) for m in wanted)
        result[str(n)] = {
            "symbols_ever_in_top_n": len(by_symbol), "spells": spell_count, "windows": window_count,
            "files_1h": files, "bytes_exact": bytes_total,
            "recommended_cap_bytes": math.ceil(bytes_total * RECOMMENDED_CAP_FACTOR),
            "window_list": windows_out,
        }
    return {
        "downloaded": False,
        "parameters": {"max_lookback_days": max_lookback_days,
                       "availability_buffer_days": availability_buffer_days,
                       "label_horizon_days": MAX_LABEL_HORIZON_DAYS,
                       "trailing_pad_days": TRAILING_PAD_DAYS,
                       "recommended_cap_factor": RECOMMENDED_CAP_FACTOR},
        "bytes_basis": "1h ZIP + checksum sizes from the inventory plus 512 B per request",
        "latest_month": LATEST_COMPLETE_MONTH,
        "by_n": result,
    }


def next_decision_month(month: str) -> str:
    return next_month(month)


def terminal_followups(
    quarantine_dir: Path, rows: list[dict[str, Any]], existing: set[str],
    state_file: Path | None = None,
) -> tuple[list[PlanItem], dict[str, dict[str, Any]]]:
    """1h months needed to reconcile partial terminal candles that the static plan could not
    foresee (a series whose last row is partial although its last month is the latest month).

    Discovered from files quarantined as PARTIAL_TERMINAL_UNVERIFIABLE and then persisted in
    ``state_file``, so the plan stays stable after those files are reconciled and restored."""
    by_key = {(r["symbol"], r["interval"], r["month"]): r for r in rows}
    names: set[str] = set()
    if state_file is not None and state_file.exists():
        names.update(json.loads(state_file.read_text("utf-8")))
    if quarantine_dir.exists():
        for folder in sorted(quarantine_dir.iterdir()):
            reason_file = folder / "reason.json"
            if reason_file.exists() and json.loads(reason_file.read_text("utf-8"))[
                    "reason"] == "PARTIAL_TERMINAL_UNVERIFIABLE":
                symbol, _, period = folder.name[:-4].split("-")[0], "", folder.name[:-4][-7:]
                names.add(f"{symbol}-1h-{period}.zip")
    if state_file is not None and names:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        with state_file.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(sorted(names), indent=2) + "\n")
    items: list[PlanItem] = []
    meta: dict[str, dict[str, Any]] = {}
    for name in sorted(names):
        symbol, interval, period = name[:-4].split("-")[0], "1h", name[:-4][-7:]
        row = by_key.get((symbol, interval, period))
        file = ArchiveFile(symbol, interval, period)
        if row is not None and file.filename not in existing:
            items.append(PlanItem(file, "GET", "p3b1 terminal reconciliation (follow-up)"))
            meta[file.filename] = row
    return items, meta
