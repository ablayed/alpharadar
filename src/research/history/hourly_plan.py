"""P3b-2 plan: reproduce the committed N=100 spell plan, add reconciliation months, pre-flight."""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from .archive import REQUEST_OVERHEAD_BYTES, ArchiveFile
from .inventory import LATEST_COMPLETE_MONTH
from .partial import Finding
from .pipeline import PlanItem
from .plans import (
    DEFAULT_AVAILABILITY_BUFFER_DAYS,
    DEFAULT_MAX_LOOKBACK_DAYS,
    clip_window,
    merge_windows,
    object_bytes,
    p3b2_plan,
    spell_window,
    spells,
)
from .store import canonical_json

PREFLIGHT_LIMIT_BYTES = 600 * 1024 * 1024  # leaves ~50 MB of the 650 MB cap for retries
UPPER_BOUND_1M_ZIP_BYTES = 8 * 1024 * 1024  # 1m months are not in the inventory
CHECKSUM_BYTES = 128
MIN_INTERVAL_SECONDS = 0.2


def section_hash(section: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(section)).hexdigest()


def reproduce_plan(
    membership: list[dict[str, Any]], inventory_rows: list[dict[str, Any]], committed_path: Path,
    *, n: int = 100,
) -> dict[str, Any]:
    """Recompute the N spell plan and compare it with the committed section (SHA-256)."""
    recomputed = p3b2_plan(membership, inventory_rows, (n,))["by_n"][str(n)]
    committed = json.loads(committed_path.read_text("utf-8"))["by_n"][str(n)]
    a, b = section_hash(recomputed), section_hash(committed)
    return {"n": n, "recomputed_sha256": a, "committed_sha256": b, "match": a == b,
            "committed_file": str(committed_path)}


def spell_files(
    membership: list[dict[str, Any]], inventory_rows: list[dict[str, Any]], n: int,
    *, max_lookback_days: int = DEFAULT_MAX_LOOKBACK_DAYS,
    availability_buffer_days: int = DEFAULT_AVAILABILITY_BUFFER_DAYS,
) -> dict[str, list[str]]:
    """symbol -> 1h months to download for the per-spell windows of top-N (same rules as plans)."""
    h1: dict[str, list[str]] = defaultdict(list)
    for r in inventory_rows:
        if r["interval"] == "1h" and r["month"] <= LATEST_COMPLETE_MONTH:
            h1[r["symbol"]].append(r["month"])
    by_symbol: dict[str, list[str]] = defaultdict(list)
    for row in membership:
        if row[f"in_top_{n}"]:
            by_symbol[row["symbol"]].append(row["decision_month"])
    out: dict[str, list[str]] = {}
    for symbol in sorted(by_symbol):
        available = sorted(h1.get(symbol, []))
        clipped = []
        for sp in spells(by_symbol[symbol]):
            window = clip_window(spell_window(
                sp, max_lookback_days=max_lookback_days,
                availability_buffer_days=availability_buffer_days), available)
            if window:
                clipped.append(window)
        wanted: set[str] = set()
        for first, last in merge_windows(clipped):
            wanted.update(m for m in available if first <= m <= last)
        out[symbol] = sorted(wanted)
    return out


def hourly_items(
    files: dict[str, list[str]], inventory_rows: list[dict[str, Any]]
) -> tuple[list[PlanItem], dict[str, dict[str, Any]]]:
    by_key = {(r["symbol"], r["interval"], r["month"]): r for r in inventory_rows}
    items: list[PlanItem] = []
    meta: dict[str, dict[str, Any]] = {}
    for symbol, months in sorted(files.items()):
        for month in months:
            file = ArchiveFile(symbol, "1h", month)
            items.append(PlanItem(file, "GET", "p3b2 N=100 spell window"))
            meta[file.filename] = by_key[(symbol, "1h", month)]
    return items, meta


def reconciliation_items(
    findings: list[Finding], inventory_rows: list[dict[str, Any]], existing: set[str]
) -> tuple[list[PlanItem], dict[str, dict[str, Any]], list[PlanItem], list[dict[str, str]]]:
    """(b) same-month 1h files, (c) 1m files for reconcilable findings; quarantined 1d files are
    re-examined too. Negative-volume files get no fetch."""
    by_key = {(r["symbol"], r["interval"], r["month"]): r for r in inventory_rows}
    h1_items: list[PlanItem] = []
    h1_meta: dict[str, dict[str, Any]] = {}
    m1_items: list[PlanItem] = []
    fetches: list[dict[str, str]] = []
    for f in findings:
        if f.category == "NEGATIVE_VOLUME_DEFECT" or not f.reconcilable:
            continue
        needs = set(f.needs_finer.split("+")) if f.needs_finer else set()
        if "1h" in needs:
            file = ArchiveFile(f.symbol, "1h", f.period)
            row = by_key.get((f.symbol, "1h", f.period))
            if row is not None and file.filename not in existing and file.filename not in h1_meta:
                h1_items.append(PlanItem(file, "GET", f"reconcile {f.file} against 1h"))
                h1_meta[file.filename] = row
        if "1m" in needs:
            file = ArchiveFile(f.symbol, "1m", f.period)
            if not any(i.file.filename == file.filename for i in m1_items):
                m1_items.append(PlanItem(file, "GET", f"reconcile {f.file} against 1m"))
                fetches.append({"file": file.filename, "for": f.file,
                                "reason": f.fetch_reason or f"{f.interval} candle needs 1m"})
    return h1_items, h1_meta, m1_items, fetches


def preflight(
    a_items: list[PlanItem], b_items: list[PlanItem], c_items: list[PlanItem],
    meta: dict[str, dict[str, Any]], *, spent: int, cap_bytes: int,
) -> dict[str, Any]:
    a = sum(object_bytes(meta[i.file.filename]) for i in a_items)
    b = sum(object_bytes(meta[i.file.filename]) for i in b_items)
    c = len(c_items) * (UPPER_BOUND_1M_ZIP_BYTES + CHECKSUM_BYTES + 2 * REQUEST_OVERHEAD_BYTES)
    total = a + b + c + spent
    requests = 2 * (len(a_items) + len(b_items) + len(c_items))
    return {
        "cap_bytes": cap_bytes, "preflight_limit_bytes": PREFLIGHT_LIMIT_BYTES,
        "bytes_already_spent_in_block": spent,
        "a_spell_files": len(a_items), "a_spell_bytes_exact": a,
        "b_reconciliation_1h_files": len(b_items), "b_reconciliation_1h_bytes_exact": b,
        "c_reconciliation_1m_files": len(c_items), "c_reconciliation_1m_bytes_upper_bound": c,
        "total_bytes": total,
        "headroom_to_preflight_limit": PREFLIGHT_LIMIT_BYTES - total,
        "fits": total <= PREFLIGHT_LIMIT_BYTES and total <= cap_bytes,
        "bytes_basis": "(a),(b): inventory ZIP + checksum sizes + 512 B/request; (c): 8 MiB upper "
                       "bound per 1m month because 1m is not in the inventory",
        "requests": requests,
        "minimum_duration_hours_at_5_rps": round(requests * MIN_INTERVAL_SECONDS / 3600, 2),
    }


def staged_plan(
    a_items: list[PlanItem], b_items: list[PlanItem], c_items: list[PlanItem],
    meta: dict[str, dict[str, Any]], *, spent: int, limit: int,
) -> dict[str, Any]:
    stages: dict[str, int] = defaultdict(int)
    counts: dict[str, int] = defaultdict(int)
    for item in a_items:
        key = f"a_1h_{item.file.period[:4]}"
        stages[key] += object_bytes(meta[item.file.filename])
        counts[key] += 1
    for name, items in (("b_reconciliation_1h", b_items), ("c_reconciliation_1m", c_items)):
        for item in items:
            size = (object_bytes(meta[item.file.filename]) if item.file.filename in meta
                    else UPPER_BOUND_1M_ZIP_BYTES + CHECKSUM_BYTES + 2 * REQUEST_OVERHEAD_BYTES)
            stages[name] += size
            counts[name] += 1
    out, running = [], spent
    for name in sorted(stages, key=lambda k: (k.startswith(("b_", "c_")), k)):
        running += stages[name]
        out.append({"stage": name, "files": counts[name], "bytes": stages[name],
                    "cumulative_bytes": running, "within_limit_if_run_in_order": running <= limit})
    return {"limit_bytes": limit, "stages": out,
            "note": "the cap is never raised automatically; run stages in order within the limit"}


def requests_minutes(requests: int, rate: float = 5.0) -> int:
    return math.ceil(requests / rate / 60)
