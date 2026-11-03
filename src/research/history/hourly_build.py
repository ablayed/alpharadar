"""P3b-2 build: canonical 1h (price source for P4 labels), recovered 1d months, coverage,
integrity cross-check and quarantine resolution. Streams one symbol at a time.

Missing hours (halts) are gaps. They are never filled, clamped or interpolated.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .archive import GapEntry
from .catalogue import Catalogue
from .pipeline import SESSION_POLICY_ID, PlanItem, ValidationReport, load_all
from .resample import crosscheck, resample_1h
from .store import (
    ARCHIVE_1D_SOURCE,
    Layout,
    partition_path,
    read_parquet,
    write_content_manifest,
    write_partitions,
)
from .timestamps import INTERVAL_MS
from .universe import month_start_ms, next_month

HOUR_MS = INTERVAL_MS["1h"]
AVAILABILITY_LAG_MS = 15 * 60 * 1000
CROSSCHECK_EXAMPLES = 50
CRASH_TARGETS = (("LUNAUSDT", "2022-05"), ("FTTUSDT", "2022-11"))


def read_symbol_rows(layout: Layout, dataset: str, symbol: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    root = layout.dataset_dir(dataset) / f"symbol={symbol}"
    for path in sorted(root.glob("year=*/month=*/part.parquet")):
        rows.extend(read_parquet(path))
    return rows


def _runs(present_sorted: list[int]) -> list[dict[str, int]]:
    """Missing-hour runs strictly between consecutive present hours."""
    out = []
    for a, b in zip(present_sorted, present_sorted[1:], strict=False):
        if b - a > HOUR_MS:
            out.append({"first_missing_open": a + HOUR_MS, "last_missing_open": b - HOUR_MS,
                        "hours": (b - a) // HOUR_MS - 1, "last_candle_before_open": a,
                        "first_candle_after_open": b})
    return out


def window_coverage(
    symbol: str, first_month: str, last_month: str, present: set[int]
) -> tuple[dict[str, Any], list[dict[str, int]]]:
    start, end = month_start_ms(first_month), month_start_ms(next_month(last_month))
    inside = sorted(t for t in present if start <= t < end)
    if not inside:
        expected = (end - start) // HOUR_MS
        return ({"symbol": symbol, "first_month": first_month, "last_month": last_month,
                 "hours_expected": expected, "hours_present": 0, "hours_missing": expected,
                 "hours_before_first_candle": 0, "hours_after_last_candle": 0}, [])
    lo, hi = inside[0], inside[-1]
    expected = (hi - lo) // HOUR_MS + 1
    return ({"symbol": symbol, "first_month": first_month, "last_month": last_month,
             "hours_expected": expected, "hours_present": len(inside),
             "hours_missing": expected - len(inside),
             "hours_before_first_candle": (lo - start) // HOUR_MS,
             "hours_after_last_candle": (end - HOUR_MS - hi) // HOUR_MS}, _runs(inside))


def crash_window(symbol: str, month: str, present: set[int]) -> dict[str, Any]:
    start, end = month_start_ms(month), month_start_ms(next_month(month))
    inside = sorted(t for t in present if start <= t < end)
    if not inside:
        return {"symbol": symbol, "month": month, "status": "NO_1H_DATA_IN_STORE"}
    runs = _runs(inside)
    return {
        "symbol": symbol, "month": month, "status": "PRESENT",
        "hours_present": len(inside), "first_candle_open": inside[0], "last_candle_open": inside[-1],
        "hours_missing_inside": sum(r["hours"] for r in runs), "gap_runs": runs,
        "note": "missing hours are halted or absent in the official archive; none were filled",
    }


@dataclass
class HourlyBuild:
    report: ValidationReport = field(default_factory=ValidationReport)
    ledger: list[GapEntry] = field(default_factory=list)
    symbol_hashes_1h: dict[str, str] = field(default_factory=dict)
    recovered_hash: dict[str, str] = field(default_factory=dict)
    rows_1h: int = 0
    rows_recovered: int = 0
    manifests: int = 0
    windows: list[dict[str, Any]] = field(default_factory=list)
    gap_runs: list[dict[str, Any]] = field(default_factory=list)
    crash: list[dict[str, Any]] = field(default_factory=list)
    cross_compared: int = 0
    cross_fields: dict[str, int] = field(default_factory=dict)
    cross_mismatch_days: int = 0
    cross_examples: list[dict[str, Any]] = field(default_factory=list)
    cross_missing_official: int = 0
    dataset_hash_1h: str = ""
    dataset_hash_recovered: str = ""
    resolution: list[dict[str, Any]] = field(default_factory=list)


def _by_symbol(items: list[PlanItem]) -> dict[str, list[PlanItem]]:
    grouped: dict[str, list[PlanItem]] = defaultdict(list)
    for item in items:
        grouped[item.file.symbol].append(item)
    return dict(sorted(grouped.items()))


def _digest(hashes: dict[str, str]) -> str:
    return hashlib.sha256("\n".join(f"{s}:{h}" for s, h in sorted(hashes.items())).encode()).hexdigest()


def run_build_hourly(
    layout: Layout, items: list[PlanItem], meta: dict[str, dict[str, Any]], catalogue: Catalogue,
    windows: dict[str, list[tuple[str, str]]], frozen_quarantined: list[str],
    *, write: bool = True,
) -> HourlyBuild:
    """Validate and build candles_1h_v2 / candles_1d_recovered under partial_session_policy_v1."""
    result = HourlyBuild()
    recovery = set(frozen_quarantined)
    produced_1h: set[Path] = set()
    produced_rec: set[Path] = set()
    for symbol, sub in _by_symbol(items).items():
        loaded, report = load_all(layout, sub, catalogue, policy=SESSION_POLICY_ID)
        result.report.verified += report.verified
        result.report.quarantined += report.quarantined
        result.report.missing += report.missing
        result.report.restored += report.restored
        result.report.terminal += report.terminal
        rows_1h: list[dict[str, Any]] = []
        rows_rec: list[dict[str, Any]] = []
        for lf in loaded:
            result.ledger.extend(lf.ledger)
            name, interval = lf.item.file.filename, lf.item.file.interval
            published = str(meta.get(name, {}).get("last_modified", ""))
            if interval == "1h":
                rows_1h.extend(lf.rows)
            elif interval == "1d" and name in recovery:
                for row in lf.rows:
                    row.update(source=ARCHIVE_1D_SOURCE,
                               market_observation_time=row["close_time_utc"],
                               source_publication_time=published,
                               available_at_utc=row["close_time_utc"] + AVAILABILITY_LAG_MS)
                rows_rec.extend(lf.rows)
            if write:
                write_content_manifest(layout, f"p3b2_file_{name}", {
                    **lf.manifest, "source_publication_time": published,
                    "source_publication_time_basis": "UPPER_BOUND_LISTING_LASTMODIFIED",
                    "availability_version": "availability_v1"})
                result.manifests += 1
        rows_1h.sort(key=lambda r: r["open_time_utc"])
        present = {r["open_time_utc"] for r in rows_1h}
        present_sorted = sorted(present)
        if write and rows_1h:
            summary = write_partitions(layout, "candles_1h_v2", rows_1h, prune=False)
            result.symbol_hashes_1h[symbol] = summary["dataset_hash"]
            result.rows_1h += summary["row_count"]
            produced_1h.update(partition_path(layout, "candles_1h_v2", p["symbol"], p["year"],
                                              p["month"]) for p in summary["partitions"])
        if write and rows_rec:
            summary = write_partitions(layout, "candles_1d_recovered", rows_rec, prune=False)
            result.recovered_hash[symbol] = summary["dataset_hash"]
            result.rows_recovered += summary["row_count"]
            produced_rec.update(partition_path(layout, "candles_1d_recovered", p["symbol"],
                                               p["year"], p["month"]) for p in summary["partitions"])
        for first, last in windows.get(symbol, []):
            cov, runs = window_coverage(symbol, first, last, present)
            result.windows.append(cov)
            result.gap_runs.extend({"symbol": symbol, **r} for r in runs)
        for target, month in CRASH_TARGETS:
            if symbol == target:
                result.crash.append(crash_window(symbol, month, present))
        if rows_1h and len(present_sorted) > 23:
            resampled, _ = resample_1h(rows_1h, "1d")
            official = [r for r in read_symbol_rows(layout, "candles_1d_archive", symbol)
                        if "PARTIAL" not in r["quality_flags"]]
            official += [r for r in rows_rec if "PARTIAL" not in r["quality_flags"]]
            check = crosscheck(resampled, official)
            result.cross_compared += check["bars_compared"]
            result.cross_missing_official += len(check["resampled_without_official"])
            days = {(d["symbol"], d["open_time_utc"]) for d in check["differences"]}
            result.cross_mismatch_days += len(days)
            for diff in check["differences"]:
                result.cross_fields[diff["field"]] = result.cross_fields.get(diff["field"], 0) + 1
                if len(result.cross_examples) < CROSSCHECK_EXAMPLES:
                    result.cross_examples.append(diff)
    for target, month in CRASH_TARGETS:
        if not any(c["symbol"] == target for c in result.crash):
            result.crash.append({"symbol": target, "month": month, "status": "NOT_IN_PLAN"})
    result.ledger.sort(key=lambda g: g.sort_key())
    if write:
        for dataset, produced in (("candles_1h_v2", produced_1h), ("candles_1d_recovered", produced_rec)):
            root = layout.dataset_dir(dataset)
            if root.exists():
                for stale in root.glob("symbol=*/year=*/month=*/part.parquet"):
                    if stale not in produced:
                        stale.unlink()
        result.dataset_hash_1h = _digest(result.symbol_hashes_1h)
        result.dataset_hash_recovered = _digest(result.recovered_hash)
        write_content_manifest(layout, "dataset_candles_1h_v2", {
            "dataset": "candles_1h_v2", "dataset_hash": result.dataset_hash_1h,
            "row_count": result.rows_1h, "schema_version": "candles-v2",
            "symbol_hashes": dict(sorted(result.symbol_hashes_1h.items()))})
        write_content_manifest(layout, "dataset_candles_1d_recovered", {
            "dataset": "candles_1d_recovered", "dataset_hash": result.dataset_hash_recovered,
            "row_count": result.rows_recovered, "schema_version": "candles-v2",
            "symbol_hashes": dict(sorted(result.recovered_hash.items()))})
    return result


def resolution_rows(
    layout: Layout, frozen: list[str], build: HourlyBuild, last_months: dict[tuple[str, str], str]
) -> list[dict[str, Any]]:
    """RECOVERED / STILL_QUARANTINED / PARTIAL_UNVERIFIABLE for every previously quarantined file."""
    verified = set(build.report.verified)
    evidence_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in build.report.terminal:
        evidence_by_file[entry["file"]].append(entry)
    rows: list[dict[str, Any]] = []
    for name in sorted(frozen):
        stem = name[:-4]
        symbol, interval, period = stem.split("-")[0], stem.split("-")[1], stem[-7:]
        later = last_months.get((symbol, interval), "") > period
        label = "TEMPORARY_HALT_SERIES_CONTINUES" if later else "FINAL_ARCHIVE_MONTH"
        if name in verified:
            ev = evidence_by_file.get(name, [])
            detail = "; ".join(
                f"{e.get('kind', '')} candle reconciled against {e.get('reconciled_against', '')}: "
                f"{e['hours_available']}/{e['hours_expected']} bars, OHLC and trades exact"
                for e in ev) or "verified without shortened rows"
            rows.append({"file": name, "outcome": "RECOVERED", "evidence": detail,
                         "reconciled_against": "+".join(sorted({e.get("reconciled_against", "")
                                                               for e in ev})),
                         "retrospective_label": label})
            continue
        reason_file = layout.quarantine / name / "reason.json"
        if reason_file.exists():
            info = json.loads(reason_file.read_text("utf-8"))
            reason = info["reason"]
            outcome = ("PARTIAL_UNVERIFIABLE" if reason.endswith("UNVERIFIABLE")
                       else "STILL_QUARANTINED")
            rows.append({"file": name, "outcome": outcome,
                         "evidence": f"{reason}: {info['detail']}", "reconciled_against": "",
                         "retrospective_label": label})
        else:
            rows.append({"file": name, "outcome": "STILL_QUARANTINED",
                         "evidence": "no verified rows and no quarantine record", "reconciled_against": "",
                         "retrospective_label": label})
    return rows
