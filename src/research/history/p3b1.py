"""P3b-1: streaming daily build, point-in-time universe (N=50/100/150) and survivorship reports.

Reuses the P3a loader (checksums, crash-safe quarantine, terminal_candle_policy_v1) symbol by
symbol, so memory stays bounded for ~700 symbols / ~30k files.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.dataset as pds  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from .archive import GapEntry
from .catalogue import Catalogue, ExclusionRegistry
from .inventory import LATEST_COMPLETE_MONTH, symbol_status
from .lifecycle import SEED_EVENTS
from .pipeline import PlanItem, ValidationReport, gap_ledger_csv, load_all
from .store import (
    ARCHIVE_1D_SOURCE,
    Layout,
    partition_path,
    write_content_manifest,
    write_partitions,
)
from .timestamps import INTERVAL_MS
from .universe import (
    DailyBar,
    SymbolInfo,
    compute_membership,
    decision_months,
    month_start_ms,
    next_month,
)

AVAILABILITY_VERSION = "availability_v1"
AVAILABILITY_LAG_MS = 15 * 60 * 1000
CLASSIFICATION_ASSUMPTION = (
    "exclusions_v2 categories describe product type (leveraged token, stablecoin, wrapped "
    "duplicate), which does not change over an instrument's life; applying them across all history "
    "is a recorded assumption, not outcome leakage. Shariah screening is not applied backwards; "
    "every row is UNSCREENED."
)
AVAILABILITY_ASSUMPTION = (
    "availability_v1: a market observation is known at close_time + 15 minutes, what a live "
    "system polling the public API would have seen. The archive's later publication date does not "
    "delay availability. market_observation_time = close_time; source_publication_time = the "
    "archive object's LastModified (an upper bound); research_retrieval_time lives in run logs only."
)
FIRST_DECISION_MONTH = "2018-01"
LAST_DECISION_MONTH = "2026-11"
DAY_MS = INTERVAL_MS["1d"]
DEFAULT_NS = (50, 100, 150)


# ---------------------------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------------------------

@dataclass
class DailyBuild:
    report: ValidationReport = field(default_factory=ValidationReport)
    ledger: list[GapEntry] = field(default_factory=list)
    manifests: int = 0
    symbol_hashes: dict[str, str] = field(default_factory=dict)
    rows: int = 0
    dataset_hash: str = ""
    quarantine_reasons: dict[str, int] = field(default_factory=dict)


def with_inventory(catalogue: Catalogue, rows: list[dict[str, Any]]) -> Catalogue:
    """The catalogue extended by the inventory: last archive month per symbol and interval."""
    from .inventory import inventory_last_months

    catalogue.inventory_last = inventory_last_months(rows)
    return catalogue


def _by_symbol(items: list[PlanItem]) -> dict[str, list[PlanItem]]:
    grouped: dict[str, list[PlanItem]] = defaultdict(list)
    for item in items:
        grouped[item.file.symbol].append(item)
    return dict(sorted(grouped.items()))


def _missing_month_gaps(
    inventory_rows: list[dict[str, Any]], symbols: set[str]
) -> list[GapEntry]:
    months: dict[str, list[str]] = defaultdict(list)
    for r in inventory_rows:
        if r["interval"] == "1d" and r["symbol"] in symbols and r["month"] <= LATEST_COMPLETE_MONTH:
            months[r["symbol"]].append(r["month"])
    out: list[GapEntry] = []
    for symbol, listed in sorted(months.items()):
        listed.sort()
        have = set(listed)
        month = listed[0]
        while month < listed[-1]:
            if month not in have:
                out.append(GapEntry("MISSING_ARCHIVE_MONTH", symbol, "1d", month_start_ms(month), 1,
                                    "monthly 1d archive absent between the first and last month",
                                    ""))
            month = next_month(month)
    return out


def run_build_daily(
    layout: Layout, items: list[PlanItem], meta: dict[str, dict[str, Any]],
    catalogue: Catalogue, inventory_rows: list[dict[str, Any]], *, write: bool = True,
) -> DailyBuild:
    """Validate (and, with ``write``, build) candles_1d_archive symbol by symbol."""
    result = DailyBuild()
    produced: set[Path] = set()
    for symbol, sub in _by_symbol(items).items():
        loaded, report = load_all(layout, sub, catalogue)
        result.report.verified += report.verified
        result.report.quarantined += report.quarantined
        result.report.missing += report.missing
        result.report.restored += report.restored
        result.report.terminal += report.terminal
        for name in report.quarantined:
            reason_file = layout.quarantine / name / "reason.json"
            reason = json.loads(reason_file.read_text("utf-8"))["reason"] if reason_file.exists() \
                else "UNKNOWN"
            result.quarantine_reasons[reason] = result.quarantine_reasons.get(reason, 0) + 1
            result.ledger.append(GapEntry("QUARANTINED_FILE", symbol, name.split("-")[1], 0, 1,
                                          reason, name))
        rows: list[dict[str, Any]] = []
        for lf in loaded:
            result.ledger.extend(lf.ledger)
            if lf.item.file.interval != "1d":
                continue  # 1h months are used only to reconcile terminal candles
            published = str(meta.get(lf.item.file.filename, {}).get("last_modified", ""))
            for row in lf.rows:
                row.update(source=ARCHIVE_1D_SOURCE, market_observation_time=row["close_time_utc"],
                           source_publication_time=published,
                           available_at_utc=row["close_time_utc"] + AVAILABILITY_LAG_MS)
            rows.extend(lf.rows)
            if write:
                write_content_manifest(layout, f"p3b1_file_{lf.item.file.filename}", {
                    **lf.manifest, "source": ARCHIVE_1D_SOURCE,
                    "source_publication_time": published,
                    "source_publication_time_basis": "UPPER_BOUND_LISTING_LASTMODIFIED",
                    "availability_version": AVAILABILITY_VERSION})
                result.manifests += 1
        if write and rows:
            summary = write_partitions(layout, "candles_1d_archive", rows, prune=False)
            result.symbol_hashes[symbol] = summary["dataset_hash"]
            result.rows += summary["row_count"]
            produced.update(partition_path(layout, "candles_1d_archive", p["symbol"], p["year"],
                                           p["month"]) for p in summary["partitions"])
    result.ledger.extend(_missing_month_gaps(inventory_rows, {i.file.symbol for i in items}))
    result.ledger.sort(key=lambda g: g.sort_key())
    if write:
        root = layout.dataset_dir("candles_1d_archive")
        if root.exists():
            for stale in root.glob("symbol=*/year=*/month=*/part.parquet"):
                if stale not in produced:
                    stale.unlink()
        digest = hashlib.sha256("\n".join(
            f"{s}:{h}" for s, h in sorted(result.symbol_hashes.items())).encode()).hexdigest()
        result.dataset_hash = digest
        write_content_manifest(layout, "dataset_candles_1d_archive", {
            "dataset": "candles_1d_archive", "dataset_hash": digest, "row_count": result.rows,
            "schema_version": "candles-v2", "source": ARCHIVE_1D_SOURCE,
            "symbol_hashes": dict(sorted(result.symbol_hashes.items()))})
    return result


def daily_gap_csv(ledger: list[GapEntry]) -> bytes:
    return gap_ledger_csv(ledger)


# ---------------------------------------------------------------------------------------------
# universe
# ---------------------------------------------------------------------------------------------

def infos_from_inventory(
    inventory_rows: list[dict[str, Any]], statuses: dict[str, tuple[str, str]]
) -> list[SymbolInfo]:
    """Symbol facts for the universe. Only the *earliest* archive month is used; later inventory
    entries, last-archive months and LastModified values never reach eligibility."""
    earliest: dict[str, str] = {}
    for r in inventory_rows:
        if r["interval"] == "1d":
            earliest[r["symbol"]] = min(earliest.get(r["symbol"], r["month"]), r["month"])
    infos = []
    for symbol, month in sorted(earliest.items()):
        status, category = statuses.get(symbol, ("eligible", ""))
        reason = None if status == "eligible" else (
            "UNRESOLVED_CLASSIFICATION" if status == "unresolved" else category)
        infos.append(SymbolInfo(symbol, month, reason))
    return infos


PARTIAL_FLAGS = ("PARTIAL_TERMINAL_CANDLE", "PARTIAL_SESSION_CANDLE")


def read_daily_bars(
    layout: Layout, dataset: str = "candles_1d_archive"
) -> dict[str, list[DailyBar]]:
    root = layout.dataset_dir(dataset)
    bars: dict[str, list[DailyBar]] = defaultdict(list)
    if not root.exists():
        return {}
    table = pds.dataset(root, format="parquet", partitioning="hive").to_table(
        columns=["exchange_symbol", "open_time_utc", "close_time_utc", "quote_volume",
                 "quality_flags"])
    data = table.to_pydict()
    for sym, o, c, v, q in zip(data["exchange_symbol"], data["open_time_utc"],
                               data["close_time_utc"], data["quote_volume"],
                               data["quality_flags"], strict=True):
        bars[sym].append(DailyBar(o, c, v, partial=any(f in q.split(";") for f in PARTIAL_FLAGS)))
    return dict(bars)


def membership(
    infos: list[SymbolInfo], bars: dict[str, list[DailyBar]], registry_version: str,
    ns: tuple[int, ...] = DEFAULT_NS, first: str = FIRST_DECISION_MONTH,
    last: str = LAST_DECISION_MONTH, scope: str = "P3B1_POINT_IN_TIME",
) -> list[dict[str, Any]]:
    """Typed membership rows with in_top_N flags (top-50 is nested in top-100 and top-150)."""
    raw = compute_membership(
        infos, bars, decision_months(first, last), top_n=max(ns), scope=scope,
        registry_version=registry_version, availability_lag_ms=AVAILABILITY_LAG_MS,
        skip_unlisted=True)
    typed: list[dict[str, Any]] = []
    for r in raw:
        rank = int(r["rank"]) if r["rank"] != "" else None
        row: dict[str, Any] = {
            "decision_month": r["decision_month"], "symbol": r["symbol"],
            "eligible": r["eligible"] == "true", "reason": r["reason"], "rank": rank,
            "listing_age_ms": int(r["listing_age_ms"]) if r["listing_age_ms"] != "" else None,
            "listing_age_exact": r["listing_age_exact"],
            "listing_age_days_display": (int(r["listing_age_days_display"])
                                         if r["listing_age_days_display"] != "" else None),
            "age_basis": r["age_basis"], "completeness_30d": float(r["completeness_30d"]),
            "median_quote_volume_30d": (float(r["median_quote_volume_30d"])
                                        if r["median_quote_volume_30d"] != "" else None),
            "rules_version": r["rules_version"], "registry_version": r["registry_version"],
            "availability_version": AVAILABILITY_VERSION, "screening": r["screening"],
            "universe_scope": r["universe_scope"],
        }
        for n in ns:
            row[f"in_top_{n}"] = rank is not None and rank <= n
        typed.append(row)
    return typed


def membership_parquet(
    layout: Layout, rows: list[dict[str, Any]], ns: tuple[int, ...],
    name: str = "universe_membership_v1.parquet",
) -> Path:
    fields = [
        ("decision_month", pa.string()), ("symbol", pa.string()), ("eligible", pa.bool_()),
        ("reason", pa.string()), ("rank", pa.int64()),
        *[(f"in_top_{n}", pa.bool_()) for n in ns],
        ("listing_age_ms", pa.int64()), ("listing_age_exact", pa.string()),
        ("listing_age_days_display", pa.int64()), ("age_basis", pa.string()),
        ("completeness_30d", pa.float64()), ("median_quote_volume_30d", pa.float64()),
        ("rules_version", pa.string()), ("registry_version", pa.string()),
        ("availability_version", pa.string()), ("screening", pa.string()),
        ("universe_scope", pa.string()),
    ]
    path = layout.root / "universe" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=pa.schema(fields))
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)
    return path


def read_membership(
    layout: Layout, name: str = "universe_membership_v1.parquet"
) -> list[dict[str, Any]]:
    path = layout.root / "universe" / name
    rows: list[dict[str, Any]] = pq.ParquetFile(path).read().to_pylist()
    return rows


# ---------------------------------------------------------------------------------------------
# survivorship / leakage diagnostics (computed after membership, never fed back)
# ---------------------------------------------------------------------------------------------

def end_class(symbol: str) -> str:
    """How a series that ends is explained: from the lifecycle table only."""
    for event in SEED_EVENTS:
        if event.symbol == symbol:
            if event.event_type == "FULL_SPOT_DELISTING":
                return "VERIFIED_BY_ANNOUNCEMENT"
            if event.event_type == "MIGRATION_PREDECESSOR":
                return "MIGRATION_KNOWN"
    return "UNVERIFIED_TERMINAL"


def _last_months(inventory_rows: list[dict[str, Any]]) -> dict[str, str]:
    last: dict[str, str] = {}
    for r in inventory_rows:
        if r["interval"] == "1d" and r["month"] <= LATEST_COMPLETE_MONTH:
            last[r["symbol"]] = max(last.get(r["symbol"], ""), r["month"])
    return last


def survivorship(
    rows: list[dict[str, Any]], inventory_rows: list[dict[str, Any]],
    infos: list[SymbolInfo], bars: dict[str, list[DailyBar]], registry_version: str,
    ns: tuple[int, ...] = DEFAULT_NS,
) -> tuple[bytes, dict[str, Any]]:
    last = _last_months(inventory_rows)
    ended = {s for s, m in last.items() if m < LATEST_COMPLETE_MONTH}
    present = {s for s, m in last.items() if m >= LATEST_COMPLETE_MONTH}
    months = sorted({r["decision_month"] for r in rows})

    # alternative A: unresolved symbols treated as eligible (selection effect of fail-closed)
    open_infos = [SymbolInfo(i.symbol, i.earliest_archive_month,
                             None if i.excluded_reason == "UNRESOLVED_CLASSIFICATION"
                             else i.excluded_reason, i.first_candle_ms) for i in infos]
    unresolved = {i.symbol for i in infos if i.excluded_reason == "UNRESOLVED_CLASSIFICATION"}
    alt = membership(open_infos, bars, registry_version, ns)
    # alternative B: survivor-only (deliberately biased; diagnostic)
    surv = membership([i for i in infos if i.symbol in present], bars, registry_version, ns)

    by_month: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_month[r["decision_month"]].append(r)
    alt_by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in alt:
        alt_by[r["decision_month"]].append(r)
    surv_by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in surv:
        surv_by[r["decision_month"]].append(r)

    header = ["decision_month", "eligible_count", "excluded_listed", "unresolved_listed"]
    for n in ns:
        header += [f"top{n}_members", f"top{n}_later_end_unverified_terminal",
                   f"top{n}_later_end_verified_by_announcement", f"top{n}_later_end_migration_known",
                   f"top{n}_unresolved_would_rank", f"top{n}_survivor_only_members_replaced"]
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    ever_eligible: set[str] = set()
    ever_top: dict[int, set[str]] = {n: set() for n in ns}
    for month in months:
        month_rows = by_month[month]
        line: list[Any] = [
            month, sum(1 for r in month_rows if r["eligible"]),
            sum(1 for r in month_rows if r["reason"].startswith("EXCLUDED_")),
            sum(1 for r in month_rows if r["reason"] == "UNRESOLVED_CLASSIFICATION")]
        ever_eligible.update(r["symbol"] for r in month_rows if r["eligible"])
        for n in ns:
            members = {r["symbol"] for r in month_rows if r[f"in_top_{n}"]}
            ever_top[n].update(members)
            classes = Counter(end_class(s) for s in members if s in ended)
            alt_members = {r["symbol"] for r in alt_by[month] if r[f"in_top_{n}"]}
            surv_members = {r["symbol"] for r in surv_by[month] if r[f"in_top_{n}"]}
            line += [len(members), classes.get("UNVERIFIED_TERMINAL", 0),
                     classes.get("VERIFIED_BY_ANNOUNCEMENT", 0), classes.get("MIGRATION_KNOWN", 0),
                     len(alt_members & unresolved), len(members - surv_members)]
        writer.writerow(line)
    summary = {
        "catalogue_symbols_with_1d_history": len(last),
        "series_ended_before_latest_month": len(ended),
        "ended_ever_eligible": len(ended & ever_eligible),
        "ended_ever_in_top_n": {str(n): len(ended & ever_top[n]) for n in ns},
        "ended_by_class": dict(sorted(Counter(end_class(s) for s in ended).items())),
        "latest_month": LATEST_COMPLETE_MONTH,
        "survivor_only_comparison": "rebuilt using only symbols present in the latest month "
                                    "(deliberately biased; diagnostic only, never used downstream)",
        "unresolved_symbols": sorted(unresolved),
        "note": "computed after membership; never feeds back into it. Migration-known is limited "
                "to lifecycle entries (P2 cases); other ended series are UNVERIFIED_TERMINAL.",
    }
    return buffer.getvalue().encode("utf-8"), summary


def eligible_symbols_by_year(rows: list[dict[str, Any]]) -> dict[str, int]:
    years: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["eligible"]:
            years[r["decision_month"][:4]].add(r["symbol"])
    return {y: len(s) for y, s in sorted(years.items())}


def statuses_for(
    symbols: list[str], registry: ExclusionRegistry, flagged: set[str]
) -> dict[str, tuple[str, str]]:
    return {s: symbol_status(s, registry, flagged) for s in symbols}
