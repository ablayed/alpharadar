"""Archive inventory (P3b-1): listing-only metadata for every USDT symbol's 1d and 1h months.

No ZIP is read here. Per-symbol part files make the listing resumable; the parquet is assembled
from them. Statuses (eligible / excluded / unresolved) are recorded, never used to skip a listing.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from .archive import KLINES_PREFIX
from .catalogue import Catalogue, ExclusionRegistry, Lister, detect_candidates_v2
from .store import Layout, RunLog, canonical_json, write_atomic

LATEST_COMPLETE_MONTH = "2026-10"
INVENTORY_INTERVALS = ("1d", "1h")
REVISION_GRACE_DAYS = 14
_ZIP_RE = re.compile(r"^(?P<symbol>[A-Z0-9]+)-(?P<interval>[0-9a-z]+)-(?P<month>\d{4}-\d{2})\.zip$")

INVENTORY_COLUMNS = (
    "symbol", "interval", "month", "key", "size_bytes", "etag", "last_modified", "has_checksum",
    "checksum_size_bytes", "inventory_run_id",
)
_SCHEMA = pa.schema([
    ("symbol", pa.string()), ("interval", pa.string()), ("month", pa.string()),
    ("key", pa.string()), ("size_bytes", pa.int64()), ("etag", pa.string()),
    ("last_modified", pa.string()), ("has_checksum", pa.bool_()),
    ("checksum_size_bytes", pa.int64()), ("inventory_run_id", pa.string()),
])


def inventory_dir(layout: Layout) -> Path:
    return layout.root / "inventory"


def inventory_file(layout: Layout) -> Path:
    return inventory_dir(layout) / "archive_inventory.parquet"


def symbol_status(symbol: str, registry: ExclusionRegistry, flagged: set[str]) -> tuple[str, str]:
    """('eligible'|'excluded'|'unresolved', category). Fail closed on unresolved."""
    hit = registry.classify_for_universe(symbol, flagged)
    if hit is None:
        return "eligible", ""
    return ("unresolved" if hit.category == "UNRESOLVED_CLASSIFICATION" else "excluded"), hit.category


def classify_symbols(
    catalogue: Catalogue, registry: ExclusionRegistry
) -> dict[str, tuple[str, str]]:
    flagged = {f["symbol"] for f in detect_candidates_v2(catalogue.symbols, registry)}
    return {s: symbol_status(s, registry, flagged) for s in catalogue.usdt_symbols}


def _list_interval(lister: Lister, symbol: str, interval: str) -> list[dict[str, Any]]:
    prefix = f"{KLINES_PREFIX}{symbol}/{interval}/"
    listing = lister.list(prefix)
    sizes = dict(listing.objects)
    out: list[dict[str, Any]] = []
    for key, size in listing.objects:
        match = _ZIP_RE.match(key.rsplit("/", 1)[-1])
        if not match:
            continue
        etag, modified = listing.meta.get(key, ("", ""))
        checksum_key = key + ".CHECKSUM"
        out.append({
            "month": match["month"], "key": key, "size_bytes": size, "etag": etag,
            "last_modified": modified, "has_checksum": checksum_key in sizes,
            "checksum_size_bytes": sizes.get(checksum_key, 0),
        })
    return sorted(out, key=lambda r: r["month"])


def run_inventory(
    layout: Layout, lister: Lister, symbols: list[str], log: RunLog, *, progress_every: int = 50
) -> dict[str, int]:
    """List 1d and 1h for each symbol; one part file each, so an interrupted run resumes."""
    parts = inventory_dir(layout) / "parts"
    done = skipped = 0
    for symbol in sorted(symbols):
        part = parts / f"{symbol}.json"
        if part.exists():
            skipped += 1
            continue
        before = lister.pages
        payload: dict[str, Any] = {"symbol": symbol, "inventory_run_id": log.run_id, "intervals": {}}
        for interval in INVENTORY_INTERVALS:
            payload["intervals"][interval] = _list_interval(lister, symbol, interval)
        payload["pages"] = lister.pages - before
        write_atomic(part, canonical_json(payload))
        done += 1
        if done % progress_every == 0:
            print(f"  inventory: {done + skipped}/{len(symbols)} symbols, {lister.pages} pages",
                  flush=True)
    log.log("inventory_done", listed=done, resumed=skipped, pages=lister.pages)
    return {"listed": done, "resumed": skipped, "pages": lister.pages}


def assemble_inventory(layout: Layout) -> list[dict[str, Any]]:
    """Build the parquet from the part files (sorted, deterministic)."""
    rows: list[dict[str, Any]] = []
    for part in sorted((inventory_dir(layout) / "parts").glob("*.json")):
        data = json.loads(part.read_text("utf-8"))
        for interval, items in data["intervals"].items():
            for item in items:
                rows.append({"symbol": data["symbol"], "interval": interval,
                             "inventory_run_id": data["inventory_run_id"], **item})
    rows.sort(key=lambda r: (r["symbol"], r["interval"], r["month"]))
    table = pa.Table.from_pylist([{c: r[c] for c in INVENTORY_COLUMNS} for r in rows],
                                 schema=_SCHEMA)
    inventory_file(layout).parent.mkdir(parents=True, exist_ok=True)
    tmp = inventory_file(layout).with_name("archive_inventory.parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(inventory_file(layout))
    return rows


def read_inventory(layout: Layout) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = pq.ParquetFile(inventory_file(layout)).read().to_pylist()
    return rows


def inventory_pages(layout: Layout) -> int:
    return sum(json.loads(p.read_text("utf-8")).get("pages", 0)
               for p in (inventory_dir(layout) / "parts").glob("*.json"))


def first_monday_of_next_month(month: str) -> date:
    year, mon = (int(x) for x in month.split("-"))
    day = date(year + (mon == 12), mon % 12 + 1, 1)
    return day + timedelta(days=(7 - day.weekday()) % 7)


def possibly_revised(month: str, last_modified: str) -> bool:
    """Informational: LastModified more than 14 days after the first Monday of the next month.
    Never repairs or excludes an object."""
    if not last_modified:
        return False
    modified = datetime.fromisoformat(last_modified.replace("Z", "+00:00")).astimezone(UTC)
    limit = datetime.combine(first_monday_of_next_month(month), datetime.min.time(), tzinfo=UTC)
    return modified > limit + timedelta(days=REVISION_GRACE_DAYS)


def inventory_last_months(rows: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    last: dict[str, dict[str, str]] = {}
    for r in rows:
        slot = last.setdefault(r["symbol"], {})
        slot[r["interval"]] = max(slot.get(r["interval"], ""), r["month"])
    return last


def inventory_summary(
    rows: list[dict[str, Any]], statuses: dict[str, tuple[str, str]], pages: int
) -> dict[str, Any]:
    by_interval: dict[str, dict[str, Any]] = {}
    for interval in INVENTORY_INTERVALS:
        sel = [r for r in rows if r["interval"] == interval]
        months = [r["month"] for r in sel]
        by_interval[interval] = {
            "files": len(sel),
            "zip_bytes": sum(r["size_bytes"] for r in sel),
            "checksum_bytes": sum(r["checksum_size_bytes"] for r in sel),
            "earliest_month": min(months) if months else None,
            "latest_month": max(months) if months else None,
            "possibly_revised": sum(1 for r in sel if possibly_revised(r["month"], r["last_modified"])),
            "missing_checksum": sum(1 for r in sel if not r["has_checksum"]),
        }
    counts = Counter(status for status, _ in statuses.values())
    return {
        "symbols_in_catalogue_usdt": len(statuses),
        "symbols_by_status": {k: counts.get(k, 0) for k in ("eligible", "excluded", "unresolved")},
        "excluded_by_category": dict(sorted(Counter(
            cat for st, cat in statuses.values() if st == "excluded").items())),
        "symbols_listed": len({r["symbol"] for r in rows}),
        "by_interval": by_interval,
        "pages_used": pages,
    }
