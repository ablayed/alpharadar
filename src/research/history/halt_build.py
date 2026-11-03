"""P3b-3: re-evaluate the quarantined hourly files row by row and build candles_1h_v3.

Reads only bytes already stored locally (quarantine). ``candles_1h_v2``, both universes and every
committed artifact are frozen: v3 is v2 plus the recovered rows, written under a new name.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .archive import GapEntry, canonical_rows, parse_kline_rows, read_zip_csv, verify_checksum
from .hourly_build import read_symbol_rows
from .lifecycle import iso_ms
from .partial import parse_name
from .resample import crosscheck, resample_1h
from .rowpolicy import (
    DEFAULT_K,
    RECOVERED,
    SYSTEMIC,
    SYSTEMIC_EVIDENCE,
    RowOutcome,
    SystemicContext,
    evaluate_hourly_file,
    parse_hourly_file,
    row_defects,
    scan_signatures,
    signature_id,
)
from .store import (
    DATASET_COLUMNS,
    Layout,
    content_hash,
    partition_path,
    sha256_hex,
    write_content_manifest,
    write_partitions,
)
from .timestamps import INTERVAL_MS, ArchiveError

RESOLUTION_COLUMNS = (
    "file", "symbol", "interval", "period", "outcome", "reason", "marker_count", "rows_kept",
    "accepted_partial_session", "retrospective_label", "detail",
)
DAILY_COLUMNS = ("file", "symbol", "period", "status", "reason", "detail", "p3b2_category")
CONTINUES = "SERIES_CONTINUES_AFTER_EVENT"
FINAL = "FINAL_ARCHIVE_MONTH"


def _quarantined(layout: Layout) -> list[str]:
    if not layout.quarantine.exists():
        return []
    return sorted(p.name for p in layout.quarantine.iterdir() if (p / "reason.json").exists())


def select_targets(
    layout: Layout, hourly_plan_names: set[str], frozen_names: set[str]
) -> tuple[list[str], list[str]]:
    """(hourly files to re-evaluate, daily files left untouched). The hourly policy is never
    applied to daily archives."""
    hourly, daily = [], []
    for name in _quarantined(layout):
        _, interval, _ = parse_name(name)
        if interval == "1h" and (name in hourly_plan_names or name in frozen_names):
            hourly.append(name)
        elif interval == "1d" and name in frozen_names:
            daily.append(name)
    return hourly, daily


def load_quarantined(layout: Layout, name: str) -> tuple[bytes, str | None]:
    folder = layout.quarantine / name
    checksum = folder / (name + ".CHECKSUM")
    return (folder / name).read_bytes(), (checksum.read_text("utf-8") if checksum.exists() else None)


def local_m1_rows(layout: Layout, symbol: str, period: str) -> dict[int, dict[str, Any]] | None:
    """1m rows of a month already on disk (never downloaded here), for partial_session reconciliation."""
    zip_path = (layout.root / "raw" / "binance" / "spot" / "monthly" / "klines" / symbol / "1m"
                / f"{symbol}-1m-{period}.zip")
    sum_path = zip_path.with_name(zip_path.name + ".CHECKSUM")
    if not (zip_path.exists() and sum_path.exists()):
        return None
    payload = zip_path.read_bytes()
    try:
        if not verify_checksum(payload, sum_path.read_text("utf-8")):
            return None
        _, csv_bytes = read_zip_csv(payload)
        rows = parse_kline_rows(csv_bytes, interval="1m")
    except ArchiveError:
        return None
    canon = canonical_rows(rows, symbol=symbol, source_file=zip_path.name,
                           source_sha256=sha256_hex(payload))
    return {r["open_time_utc"]: r for r in canon}


def evaluate_all(layout: Layout, names: list[str]) -> list[RowOutcome]:
    outcomes = []
    for name in names:
        symbol, _, period = parse_name(name)
        payload, checksum = load_quarantined(layout, name)
        outcomes.append(evaluate_hourly_file(payload, checksum, name, symbol,
                                             m1_rows=local_m1_rows(layout, symbol, period)))
    return outcomes


def retrospective_label(name: str, last_months: dict[tuple[str, str], str]) -> str:
    """A dataset label only; it never feeds eligibility or features."""
    symbol, interval, period = parse_name(name)
    return CONTINUES if last_months.get((symbol, interval), "") > period else FINAL


def resolution_csv(outcomes: list[RowOutcome], last_months: dict[tuple[str, str], str]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=RESOLUTION_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for o in outcomes:
        symbol, interval, period = parse_name(o.file)
        writer.writerow({
            "file": o.file, "symbol": symbol, "interval": interval, "period": period,
            "outcome": o.outcome, "reason": o.reason, "marker_count": o.markers,
            "rows_kept": len(o.kept_rows), "accepted_partial_session": o.accepted_partial_session,
            "retrospective_label": retrospective_label(o.file, last_months), "detail": o.detail})
    return buffer.getvalue().encode("utf-8")


def daily_defects_csv(layout: Layout, daily: list[str], categories: dict[str, str]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=DAILY_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for name in daily:
        info = json.loads((layout.quarantine / name / "reason.json").read_text("utf-8"))
        symbol, _, period = parse_name(name)
        writer.writerow({"file": name, "symbol": symbol, "period": period,
                         "status": "STILL_QUARANTINED_UNCHANGED", "reason": info["reason"],
                         "detail": info["detail"], "p3b2_category": categories.get(name, "")})
    return buffer.getvalue().encode("utf-8")


def _digest(hashes: dict[str, str]) -> str:
    return hashlib.sha256("\n".join(f"{s}:{h}" for s, h in sorted(hashes.items())).encode()).hexdigest()


@dataclass
class V3Build:
    symbol_hashes: dict[str, str] = field(default_factory=dict)
    obs_hashes: dict[str, str] = field(default_factory=dict)
    rows_v2: int = 0
    rows_recovered: int = 0
    observations: int = 0
    dataset_hash_v3: str = ""
    dataset_hash_obs: str = ""
    ledger: list[GapEntry] = field(default_factory=list)
    cross_compared: int = 0
    cross_mismatch_days: int = 0
    cross_fields: dict[str, int] = field(default_factory=dict)
    cross_examples: list[dict[str, Any]] = field(default_factory=list)
    recovered_months: list[tuple[str, str]] = field(default_factory=list)
    copied_partitions: int = 0
    manifests: int = 0


def _copy_if_changed(src: Path, dst: Path) -> bool:
    if dst.exists() and dst.read_bytes() == src.read_bytes():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)
    return True


def build_v3(layout: Layout, outcomes: list[RowOutcome]) -> V3Build:
    """candles_1h_v3 = candles_1h_v2 + recovered rows; observations preserved separately."""
    result = V3Build()
    v2_manifest = json.loads((layout.content_manifests / "dataset_candles_1h_v2.json").read_text("utf-8"))
    v2_hashes: dict[str, str] = v2_manifest["symbol_hashes"]
    recovered: dict[str, list[dict[str, Any]]] = defaultdict(list)
    observed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in sorted(outcomes, key=lambda x: x.file):
        if o.outcome != RECOVERED:
            continue
        symbol, _, period = parse_name(o.file)
        recovered[symbol].extend(o.kept_rows)
        observed[symbol].extend(o.observations)
        result.ledger.extend(o.ledger)
        result.recovered_months.append((symbol, period))
        result.rows_recovered += len(o.kept_rows)
        result.observations += len(o.observations)
        symbol_rows = o.kept_rows
        write_content_manifest(layout, f"p3b3_file_{o.file}", {
            "file": o.file, "outcome": o.outcome, "policy": "row_quarantine_policy_v1",
            "rows_kept": len(symbol_rows), "marker_count": o.markers,
            "accepted_partial_session": o.accepted_partial_session,
            "kept_rows_content_hash": content_hash(symbol_rows, DATASET_COLUMNS["candles_1h_v3"]),
            "observations_content_hash": content_hash(
                o.observations, DATASET_COLUMNS["candles_1h_partial_observations"]),
            "checksum_provenance": "OFFICIAL_FETCH"})
        result.manifests += 1
    produced: set[Path] = set()
    v2_root = layout.dataset_dir("candles_1h_v2")
    for symbol in sorted(set(v2_hashes) | set(recovered)):
        if symbol not in recovered:
            for src in sorted((v2_root / f"symbol={symbol}").glob("year=*/month=*/part.parquet")):
                dst = layout.dataset_dir("candles_1h_v3") / src.relative_to(v2_root)
                result.copied_partitions += int(_copy_if_changed(src, dst))
                produced.add(dst)
            result.symbol_hashes[symbol] = v2_hashes[symbol]
            continue
        base = read_symbol_rows(layout, "candles_1h_v2", symbol)
        merged = base + recovered[symbol]
        opens = [r["open_time_utc"] for r in merged]
        if len(opens) != len(set(opens)):
            raise ArchiveError(f"{symbol}: recovered rows overlap candles_1h_v2 rows")
        summary = write_partitions(layout, "candles_1h_v3", merged, prune=False)
        result.symbol_hashes[symbol] = summary["dataset_hash"]
        produced.update(partition_path(layout, "candles_1h_v3", p["symbol"], p["year"], p["month"])
                        for p in summary["partitions"])
        check_recovered_days(layout, symbol, recovered[symbol], result)
    for symbol in sorted(observed):
        if not observed[symbol]:
            continue
        summary = write_partitions(layout, "candles_1h_partial_observations", observed[symbol],
                                   prune=False)
        result.obs_hashes[symbol] = summary["dataset_hash"]
    root = layout.dataset_dir("candles_1h_v3")
    for stale in root.glob("symbol=*/year=*/month=*/part.parquet"):
        if stale not in produced:
            stale.unlink()
    result.rows_v2 = int(v2_manifest["row_count"])
    result.dataset_hash_v3 = _digest(result.symbol_hashes)
    result.dataset_hash_obs = _digest(result.obs_hashes)
    write_content_manifest(layout, "dataset_candles_1h_v3", {
        "dataset": "candles_1h_v3", "dataset_hash": result.dataset_hash_v3,
        "row_count": result.rows_v2 + result.rows_recovered, "rows_from_v2": result.rows_v2,
        "rows_recovered": result.rows_recovered, "schema_version": "candles-v2",
        "base_dataset": "candles_1h_v2", "base_dataset_hash": v2_manifest["dataset_hash"],
        "symbol_hashes": dict(sorted(result.symbol_hashes.items()))})
    write_content_manifest(layout, "dataset_candles_1h_partial_observations", {
        "dataset": "candles_1h_partial_observations", "dataset_hash": result.dataset_hash_obs,
        "row_count": result.observations, "flag": "PARTIAL_UNRECONCILED",
        "symbol_hashes": dict(sorted(result.obs_hashes.items()))})
    result.ledger.sort(key=lambda g: g.sort_key())
    return result


def check_recovered_days(
    layout: Layout, symbol: str, rows: list[dict[str, Any]], result: V3Build
) -> None:
    """Complete UTC days of the recovered months vs the official 1d rows (reported, not fixed)."""
    resampled, _ = resample_1h(rows, "1d")
    if not resampled:
        return
    official: list[dict[str, Any]] = []
    for dataset in ("candles_1d_archive", "candles_1d_recovered"):
        official += [r for r in read_symbol_rows(layout, dataset, symbol)
                     if "PARTIAL" not in r["quality_flags"]]
    check = crosscheck(resampled, official)
    result.cross_compared += check["bars_compared"]
    days = {(d["symbol"], d["open_time_utc"]) for d in check["differences"]}
    result.cross_mismatch_days += len(days)
    for diff in check["differences"]:
        result.cross_fields[diff["field"]] = result.cross_fields.get(diff["field"], 0) + 1
        if len(result.cross_examples) < 50:
            result.cross_examples.append(diff)


# ---------------------------------------------------------------------------------------------
# P3b-4: systemic_row_defect_policy_v1, candles_1h_v4, mismatch breakdown
# ---------------------------------------------------------------------------------------------

SYSTEMIC_RESOLUTION_COLUMNS = (
    "file", "symbol", "period", "year", "outcome", "reason", "signature_ids", "rows_kept",
    "rows_rejected", "uncertain_hours", "detail",
)
HOUR = INTERVAL_MS["1h"]
DAY = INTERVAL_MS["1d"]
PRICE_FIELDS = ("open", "high", "low", "close")
VOLUME_FIELDS = ("volume", "quote_volume", "trade_count", "taker_buy_base", "taker_buy_quote")
REL_TOL = 1e-9


def residual_files(p3b3_resolution: Path) -> list[str]:
    """Files P3b-3 left quarantined (read from its frozen resolution table)."""
    with p3b3_resolution.open(encoding="utf-8", newline="") as handle:
        return sorted(r["file"] for r in csv.DictReader(handle) if r["outcome"] != RECOVERED)


def scan_context(layout: Layout, names: list[str], k: int = DEFAULT_K) -> SystemicContext:
    """Exchange-wide signatures computed from the stored files themselves."""
    defects: dict[str, tuple[str, dict[int, list[str]]]] = {}
    for name in names:
        symbol, _, _ = parse_name(name)
        payload, checksum = load_quarantined(layout, name)
        unique, _, fault = parse_hourly_file(payload, checksum, name)
        if fault is None:
            defects[name] = (symbol, row_defects(unique, HOUR))
    return scan_signatures(defects, k)


def evaluate_systemic(layout: Layout, names: list[str], context: SystemicContext) -> list[RowOutcome]:
    outcomes = []
    for name in names:
        symbol, _, period = parse_name(name)
        payload, checksum = load_quarantined(layout, name)
        outcomes.append(evaluate_hourly_file(payload, checksum, name, symbol,
                                             m1_rows=local_m1_rows(layout, symbol, period),
                                             systemic=context))
    return outcomes


def signatures_report(context: SystemicContext) -> list[dict[str, Any]]:
    """Every signature found (also those below K): timestamp, defect type, symbols."""
    return [{"signature_id": signature_id(open_ms, kind), "open_time_utc_ms": open_ms,
             "open_time_utc": iso_ms(open_ms), "defect_type": kind, "symbol_count": len(symbols),
             "qualifies": len(symbols) >= context.k, "k": context.k,
             "evidence_status": SYSTEMIC_EVIDENCE if len(symbols) >= context.k else "IDIOSYNCRATIC",
             "symbols": sorted(symbols)}
            for (open_ms, kind), symbols in sorted(context.signatures.items())]


def systemic_resolution_csv(outcomes: list[RowOutcome]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=SYSTEMIC_RESOLUTION_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for o in outcomes:
        symbol, _, period = parse_name(o.file)
        writer.writerow({
            "file": o.file, "symbol": symbol, "period": period, "year": period[:4],
            "outcome": o.outcome, "reason": o.reason, "signature_ids": ";".join(o.signature_ids),
            "rows_kept": len(o.kept_rows), "rows_rejected": len(o.rejected),
            "uncertain_hours": sum(r["uncertain_hours"] for r in o.rejected), "detail": o.detail})
    return buffer.getvalue().encode("utf-8")


def systemic_breakdown(outcomes: list[RowOutcome]) -> dict[str, Any]:
    by_year: dict[str, dict[str, int]] = defaultdict(lambda: {
        "recovered_files": 0, "still_quarantined_files": 0, "hours_recovered": 0,
        "rows_rejected": 0, "uncertain_hours": 0})
    by_signature: dict[str, dict[str, int]] = defaultdict(lambda: {"recovered_files": 0,
                                                                   "still_quarantined_files": 0})
    for o in outcomes:
        year = parse_name(o.file)[2][:4]
        if o.outcome == SYSTEMIC:
            by_year[year]["recovered_files"] += 1
            by_year[year]["hours_recovered"] += len(o.kept_rows)
            by_year[year]["rows_rejected"] += len(o.rejected)
            by_year[year]["uncertain_hours"] += sum(r["uncertain_hours"] for r in o.rejected)
            for sig in o.signature_ids:
                by_signature[sig]["recovered_files"] += 1
        else:
            by_year[year]["still_quarantined_files"] += 1
            by_signature[o.reason]["still_quarantined_files"] += 1
    return {"by_year": dict(sorted(by_year.items())), "by_signature_or_reason": dict(sorted(by_signature.items()))}


@dataclass
class V4Build:
    symbol_hashes: dict[str, str] = field(default_factory=dict)
    rows_v3: int = 0
    rows_recovered: int = 0
    rows_rejected: int = 0
    dataset_hash_v4: str = ""
    dataset_hash_rejected: str = ""
    ledger: list[GapEntry] = field(default_factory=list)
    recovered_months: list[tuple[str, str]] = field(default_factory=list)
    copied_partitions: int = 0
    manifests: int = 0


def build_v4(layout: Layout, outcomes: list[RowOutcome]) -> V4Build:
    """candles_1h_v4 = candles_1h_v3 + rows recovered by systemic_row_defect_policy_v1. The
    excluded rows go, unaltered, to candles_1h_rejected_rows. candles_1h_v3 is never touched."""
    result = V4Build()
    v3_manifest = json.loads((layout.content_manifests / "dataset_candles_1h_v3.json").read_text("utf-8"))
    v3_hashes: dict[str, str] = v3_manifest["symbol_hashes"]
    recovered: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejected: list[dict[str, Any]] = []
    for o in sorted(outcomes, key=lambda x: x.file):
        if o.outcome != SYSTEMIC:
            continue
        symbol, _, period = parse_name(o.file)
        recovered[symbol].extend(o.kept_rows)
        rejected.extend(o.rejected)
        result.ledger.extend(o.ledger)
        result.recovered_months.append((symbol, period))
        result.rows_recovered += len(o.kept_rows)
        write_content_manifest(layout, f"p3b4_file_{o.file}", {
            "file": o.file, "outcome": o.outcome, "policy": "systemic_row_defect_policy_v1",
            "rows_kept": len(o.kept_rows), "signature_ids": o.signature_ids,
            "kept_rows_content_hash": content_hash(o.kept_rows, DATASET_COLUMNS["candles_1h_v4"]),
            "rejected_rows_content_hash": content_hash(
                o.rejected, DATASET_COLUMNS["candles_1h_rejected_rows"]),
            "checksum_provenance": "OFFICIAL_FETCH"})
        result.manifests += 1
    produced: set[Path] = set()
    v3_root = layout.dataset_dir("candles_1h_v3")
    for symbol in sorted(set(v3_hashes) | set(recovered)):
        if symbol not in recovered:
            for src in sorted((v3_root / f"symbol={symbol}").glob("year=*/month=*/part.parquet")):
                dst = layout.dataset_dir("candles_1h_v4") / src.relative_to(v3_root)
                result.copied_partitions += int(_copy_if_changed(src, dst))
                produced.add(dst)
            result.symbol_hashes[symbol] = v3_hashes[symbol]
            continue
        merged = read_symbol_rows(layout, "candles_1h_v3", symbol) + recovered[symbol]
        opens = [r["open_time_utc"] for r in merged]
        if len(opens) != len(set(opens)):
            raise ArchiveError(f"{symbol}: recovered rows overlap candles_1h_v3 rows")
        summary = write_partitions(layout, "candles_1h_v4", merged, prune=False)
        result.symbol_hashes[symbol] = summary["dataset_hash"]
        produced.update(partition_path(layout, "candles_1h_v4", p["symbol"], p["year"], p["month"])
                        for p in summary["partitions"])
    rejected.sort(key=lambda r: (r["exchange_symbol"], r["open_time_utc"]))
    rej_summary = write_partitions(layout, "candles_1h_rejected_rows", rejected, prune=True)
    result.rows_rejected = len(rejected)
    result.dataset_hash_rejected = rej_summary["dataset_hash"]
    for stale in layout.dataset_dir("candles_1h_v4").glob("symbol=*/year=*/month=*/part.parquet"):
        if stale not in produced:
            stale.unlink()
    result.rows_v3 = int(v3_manifest["row_count"])
    result.dataset_hash_v4 = _digest(result.symbol_hashes)
    write_content_manifest(layout, "dataset_candles_1h_v4", {
        "dataset": "candles_1h_v4", "dataset_hash": result.dataset_hash_v4,
        "row_count": result.rows_v3 + result.rows_recovered, "rows_from_v3": result.rows_v3,
        "rows_recovered": result.rows_recovered, "schema_version": "candles-v2",
        "base_dataset": "candles_1h_v3", "base_dataset_hash": v3_manifest["dataset_hash"],
        "symbol_hashes": dict(sorted(result.symbol_hashes.items()))})
    write_content_manifest(layout, "dataset_candles_1h_rejected_rows", {
        "dataset": "candles_1h_rejected_rows", "dataset_hash": result.dataset_hash_rejected,
        "row_count": result.rows_rejected, "evidence_status": SYSTEMIC_EVIDENCE})
    result.ledger.sort(key=lambda g: g.sort_key())
    return result


# ----- mismatch breakdown (diagnostic only; nothing is fixed) -----------------------------------


def _official_by_day(layout: Layout, symbol: str) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for dataset in ("candles_1d_archive", "candles_1d_recovered"):
        for r in read_symbol_rows(layout, dataset, symbol):
            if "PARTIAL" not in r["quality_flags"]:
                out[r["open_time_utc"]] = r
    return out


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-300) if a != b else 0.0


def _derive_day(bars: list[dict[str, Any]]) -> dict[str, float]:
    ordered = sorted(bars, key=lambda r: r["open_time_utc"])
    return {"open": ordered[0]["open"], "high": max(b["high"] for b in ordered),
            "low": min(b["low"] for b in ordered), "close": ordered[-1]["close"],
            **{f: sum(b[f] for b in ordered) for f in VOLUME_FIELDS}}


def _field_diffs(derived: dict[str, float], official: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Fields that differ: price and trade count exactly, volumes beyond the relative tolerance."""
    out: dict[str, tuple[float, float]] = {}
    for f in (*PRICE_FIELDS, "trade_count"):
        if derived[f] != official[f]:
            out[f] = (derived[f], official[f])
    for f in ("volume", "quote_volume", "taker_buy_base", "taker_buy_quote"):
        if _rel(derived[f], official[f]) > REL_TOL:
            out[f] = (derived[f], official[f])
    return out


def _extra_bar(row: dict[str, Any]) -> dict[str, Any]:
    """An observation or rejected row as a bar-like record (rejected rows from their raw fields)."""
    if "raw_open" in row:
        return {"open_time_utc": row["open_time_utc"], "open": float(row["raw_open"]),
                "high": float(row["raw_high"]), "low": float(row["raw_low"]),
                "close": float(row["raw_close"]), "volume": float(row["raw_volume"]),
                "quote_volume": float(row["raw_quote_volume"]),
                "trade_count": int(row["raw_trade_count"]),
                "taker_buy_base": float(row["raw_taker_buy_base"]),
                "taker_buy_quote": float(row["raw_taker_buy_quote"])}
    return row


def classify_day(
    day: int, present: set[int], first_open: int, last_open: int,
    extras_days: set[int], partial_session_days: set[int],
) -> str:
    """(a) same UTC day as a partial observation or rejected row; (b) adjacent to a gap, meaning a
    missing hour in the previous or next UTC day while the series is live; (c) neither."""
    if day in extras_days:
        return "a"
    for hour in (*range(day - DAY, day, HOUR), *range(day + DAY, day + 2 * DAY, HOUR)):
        if first_open <= hour <= last_open and hour not in present:
            return "b"
    return "c"


def analyse_symbol(
    layout: Layout, symbol: str, cohorts: dict[str, set[str]],
    observations: list[dict[str, Any]], rejected: list[dict[str, Any]],
) -> dict[str, Any]:
    """Cross-check one symbol's recovered months against the official 1d rows, classify every
    mismatching day, and test the accounting of observation/rejected-row days."""
    rows = read_symbol_rows(layout, "candles_1h_v4", symbol)
    official = _official_by_day(layout, symbol)
    by_open = {r["open_time_utc"]: r for r in rows}
    present = set(by_open)
    first_open, last_open = (min(present), max(present)) if present else (0, -1)
    extras: list[tuple[str, dict[str, Any]]] = (
        [("OBSERVATION", o) for o in observations] + [("REJECTED", r) for r in rejected])
    extras_days: set[int] = set()
    for _, e in extras:
        start = e.get("uncertain_start_ms", e["open_time_utc"])
        end = e.get("uncertain_end_ms", e["open_time_utc"])
        extras_days.update(range(start - start % DAY, end - end % DAY + 1, DAY))
    partial_days = {r["open_time_utc"] - r["open_time_utc"] % DAY for r in rows
                    if r["quality_flags"] == "PARTIAL_SESSION_CANDLE"}
    out: dict[str, Any] = {"compared": {}, "mismatch_days": [], "accounting": []}
    for cohort, periods in cohorts.items():
        subset = [r for r in rows if _period(r["open_time_utc"]) in periods]
        resampled, _ = resample_1h(subset, "1d")
        compared = 0
        for bar in resampled:
            ref = official.get(bar["open_time_utc"])
            if ref is None:
                continue
            compared += 1
            diffs = _field_diffs(bar, ref)
            if diffs:
                day = bar["open_time_utc"]
                category = classify_day(day, present, first_open, last_open, extras_days,
                                        partial_days)
                entry: dict[str, Any] = {
                    "cohort": cohort, "symbol": symbol, "day": day, "diffs": diffs,
                    "category": category, "contains_partial_session_candle": day in partial_days,
                    "explained_exactly": None, "unexplained": diffs}
                if category == "a":
                    inside = [_extra_bar(e) for _, e in extras if day in _days_of(e)]
                    day_bars = [by_open[h] for h in range(day, day + DAY, HOUR) if h in by_open]
                    unexplained = _field_diffs(_derive_day([*day_bars, *inside]), ref)
                    entry["explained_exactly"] = not unexplained
                    entry["unexplained"] = unexplained
                out["mismatch_days"].append(entry)
        out["compared"][cohort] = out["compared"].get(cohort, 0) + compared
    for kind, e in extras:
        cohort = ("P3B3_OBSERVATION_DAY" if kind == "OBSERVATION" else "P3B4_REJECTED_DAY")
        start = e.get("uncertain_start_ms", e["open_time_utc"])
        end = e.get("uncertain_end_ms", e["open_time_utc"])
        for day in range(start - start % DAY, end - end % DAY + 1, DAY):
            ref = official.get(day)
            if ref is None:
                continue
            extra_hours = set(range(start - start % HOUR, end - end % HOUR + 1, HOUR))
            wanted = range(day, day + DAY, HOUR)
            if any(h not in present and h not in extra_hours for h in wanted):
                out["accounting"].append({"cohort": cohort, "symbol": symbol, "day": day,
                                          "kind": kind, "testable": False})
                continue
            bars = [by_open[h] for h in wanted if h in by_open]
            plain = _field_diffs(_derive_day(bars), ref) if bars else {"all": (0.0, 0.0)}
            with_extra = _field_diffs(_derive_day([*bars, _extra_bar(e)]), ref)
            out["accounting"].append({
                "cohort": cohort, "symbol": symbol, "day": day, "kind": kind, "testable": True,
                "plain_match": not plain, "explained_exactly": not with_extra,
                "unexplained": {f: v for f, v in with_extra.items()}})
    return out


def _days_of(e: dict[str, Any]) -> set[int]:
    start = e.get("uncertain_start_ms", e["open_time_utc"])
    end = e.get("uncertain_end_ms", e["open_time_utc"])
    return set(range(start - start % DAY, end - end % DAY + 1, DAY))


def _period(open_ms: int) -> str:
    return iso_ms(open_ms)[:7]


def disputed_rows(days: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per unexplained price-field mismatch (category a, b or c)."""
    rows: list[dict[str, Any]] = []
    for d in days:
        for f in PRICE_FIELDS:
            if f in d["unexplained"]:
                hourly, official = d["unexplained"][f]
                rows.append({"exchange_symbol": d["symbol"], "open_time_utc": d["day"], "field": f,
                             "hourly_value": hourly, "official_value": official,
                             "abs_diff": abs(hourly - official), "rel_diff": _rel(hourly, official),
                             "category": d["category"], "cohort": d["cohort"],
                             "quality_flag": "PRICE_DISPUTED"})
    rows.sort(key=lambda r: (r["exchange_symbol"], r["open_time_utc"], r["field"], r["cohort"]))
    return rows


def mismatch_summary(records: list[dict[str, Any]], compared: dict[str, int]) -> dict[str, Any]:
    """Break the mismatching days down by cohort, category, price versus volume/trade fields."""
    out: dict[str, Any] = {}
    for cohort in sorted(compared):
        days = [d for d in records if d["cohort"] == cohort]
        cats: dict[str, dict[str, Any]] = {}
        for c in ("a", "b", "c"):
            sel = [d for d in days if d["category"] == c]
            price = [d for d in sel if any(f in d["diffs"] for f in PRICE_FIELDS)]
            vol_only = [d for d in sel if d not in price]
            direction = {"hourly_below_official": 0, "hourly_above_official": 0}
            for d in vol_only:
                h, o = d["diffs"].get("volume", d["diffs"].get("trade_count", (0.0, 0.0)))
                direction["hourly_below_official" if h < o else "hourly_above_official"] += 1
            cats[c] = {"days": len(sel), "days_with_price_mismatch": len(price),
                       "explained_exactly_by_adding_the_row": sum(
                           1 for d in sel if d["explained_exactly"]),
                       "days_volume_or_trades_only": len(vol_only),
                       "volume_only_direction": direction,
                       "with_partial_session_candle": sum(
                           1 for d in sel if d["contains_partial_session_candle"])}
        field_counts: dict[str, int] = defaultdict(int)
        for d in days:
            for f in d["diffs"]:
                field_counts[f] += 1
        out[cohort] = {"days_compared": compared[cohort], "days_with_mismatch": len(days),
                       "mismatch_rate": len(days) / compared[cohort] if compared[cohort] else None,
                       "by_category": cats, "field_counts": dict(sorted(field_counts.items()))}
    return out


def accounting_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cohort in sorted({r["cohort"] for r in records}):
        sel = [r for r in records if r["cohort"] == cohort]
        testable = [r for r in sel if r["testable"]]
        out[cohort] = {
            "days": len(sel), "testable_days": len(testable),
            "not_testable_other_hours_missing": len(sel) - len(testable),
            "explained_exactly_by_adding_the_row": sum(1 for r in testable if r["explained_exactly"]),
            "plain_hourly_sum_already_matches": sum(1 for r in testable if r["plain_match"]),
            "not_explained": sum(1 for r in testable if not r["explained_exactly"]),
            "not_explained_with_price_mismatch": sum(
                1 for r in testable if any(f in r["unexplained"] for f in PRICE_FIELDS))}
    return out
