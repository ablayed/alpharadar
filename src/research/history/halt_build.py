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
from .partial import parse_name
from .resample import crosscheck, resample_1h
from .rowpolicy import RECOVERED, RowOutcome, evaluate_hourly_file
from .store import (
    DATASET_COLUMNS,
    Layout,
    content_hash,
    partition_path,
    sha256_hex,
    write_content_manifest,
    write_partitions,
)
from .timestamps import ArchiveError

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
