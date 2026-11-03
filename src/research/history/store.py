"""Raw store, quarantine, canonical Parquet, content manifests and run logs.

Content manifests are deterministic (no times, retries or run ids). Run logs are operational.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from .archive import CANONICAL_COLUMNS, ArchiveFile, official_digest
from .timestamps import ArchiveError

DATASETS = ("candles_1h", "candles_1d_official", "candles_4h", "candles_1d_resampled",
            "candles_1d_archive", "candles_1h_v2", "candles_1d_recovered", "candles_1h_v3",
            "candles_1h_partial_observations", "candles_1h_v4", "candles_1h_rejected_rows",
            "price_disputed_days")
# candles_1d_archive: official 1d archives used for universe ranking only (never for labels).
# Kept apart from the 1h-resampled 1d; three timestamps stay distinct.
ARCHIVE_1D_EXTRA = ("source", "market_observation_time", "source_publication_time",
                    "available_at_utc")
ARCHIVE_1D_SOURCE = "BINANCE_1D_ARCHIVE"
# P3b-2 datasets carry the finer interval a partial candle was reconciled against.
DATASET_COLUMNS: dict[str, tuple[str, ...]] = {
    "candles_1d_archive": (*CANONICAL_COLUMNS, *ARCHIVE_1D_EXTRA),
    "candles_1h_v2": (*CANONICAL_COLUMNS, "reconciled_against"),
    "candles_1d_recovered": (*CANONICAL_COLUMNS, *ARCHIVE_1D_EXTRA, "reconciled_against"),
    # P3b-3: v2 plus rows recovered by row_quarantine_policy_v1, and the preserved observations
    "candles_1h_v3": (*CANONICAL_COLUMNS, "reconciled_against"),
    "candles_1h_partial_observations": (
        *CANONICAL_COLUMNS, "close_offset_ms", "zero_trade", "next_open_gap_hours",
        "halt_inference"),
}
# P3b-4: v4 = v3 + rows recovered by systemic_row_defect_policy_v1; rejected rows are stored raw
REJECTED_RAW = ("raw_open_time", "raw_open", "raw_high", "raw_low", "raw_close", "raw_volume",
                "raw_close_time", "raw_quote_volume", "raw_trade_count", "raw_taker_buy_base",
                "raw_taker_buy_quote", "raw_ignore")
REJECTED_COLUMNS = ("exchange_symbol", "open_time_utc", "close_time_utc", *REJECTED_RAW,
                    "source_file", "source_sha256", "defect_type", "signature_id",
                    "evidence_status", "uncertain_start_ms", "uncertain_end_ms", "uncertain_hours")
PRICE_DISPUTED_COLUMNS = ("exchange_symbol", "open_time_utc", "field", "hourly_value",
                          "official_value", "abs_diff", "rel_diff", "category", "cohort",
                          "quality_flag")
DATASET_COLUMNS["candles_1h_v4"] = DATASET_COLUMNS["candles_1h_v3"]
DATASET_COLUMNS["candles_1h_rejected_rows"] = REJECTED_COLUMNS
DATASET_COLUMNS["price_disputed_days"] = PRICE_DISPUTED_COLUMNS

_SCHEMA = pa.schema([
    ("exchange_symbol", pa.string()), ("base_asset", pa.string()), ("quote_asset", pa.string()),
    ("open_time_utc", pa.int64()), ("close_time_utc", pa.int64()), ("duration_ms", pa.int64()),
    ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()), ("close", pa.float64()),
    ("volume", pa.float64()), ("quote_volume", pa.float64()), ("trade_count", pa.int64()),
    ("taker_buy_base", pa.float64()), ("taker_buy_quote", pa.float64()),
    ("source_file", pa.string()), ("source_sha256", pa.string()), ("source_ts_unit", pa.string()),
    ("parser_version", pa.string()), ("quality_flags", pa.string()),
    ("terminal_event_status", pa.string()),
])
_SCHEMA_ARCHIVE_1D = pa.schema([
    *_SCHEMA, ("source", pa.string()), ("market_observation_time", pa.int64()),
    ("source_publication_time", pa.string()), ("available_at_utc", pa.int64()),
])
_SCHEMA_1H_V2 = pa.schema([*_SCHEMA, ("reconciled_against", pa.string())])
_SCHEMA_1D_RECOVERED = pa.schema([*_SCHEMA_ARCHIVE_1D, ("reconciled_against", pa.string())])
_SCHEMA_OBSERVATIONS = pa.schema([
    *_SCHEMA, ("close_offset_ms", pa.int64()), ("zero_trade", pa.bool_()),
    ("next_open_gap_hours", pa.float64()), ("halt_inference", pa.string()),
])
_SCHEMA_REJECTED = pa.schema([
    ("exchange_symbol", pa.string()), ("open_time_utc", pa.int64()), ("close_time_utc", pa.int64()),
    *[(name, pa.string()) for name in REJECTED_RAW],
    ("source_file", pa.string()), ("source_sha256", pa.string()), ("defect_type", pa.string()),
    ("signature_id", pa.string()), ("evidence_status", pa.string()),
    ("uncertain_start_ms", pa.int64()), ("uncertain_end_ms", pa.int64()),
    ("uncertain_hours", pa.int64()),
])
_SCHEMA_PRICE_DISPUTED = pa.schema([
    ("exchange_symbol", pa.string()), ("open_time_utc", pa.int64()), ("field", pa.string()),
    ("hourly_value", pa.float64()), ("official_value", pa.float64()), ("abs_diff", pa.float64()),
    ("rel_diff", pa.float64()), ("category", pa.string()), ("cohort", pa.string()),
    ("quality_flag", pa.string()),
])
_SCHEMAS = {"candles_1d_archive": _SCHEMA_ARCHIVE_1D, "candles_1h_v2": _SCHEMA_1H_V2,
            "candles_1d_recovered": _SCHEMA_1D_RECOVERED, "candles_1h_v3": _SCHEMA_1H_V2,
            "candles_1h_partial_observations": _SCHEMA_OBSERVATIONS,
            "candles_1h_v4": _SCHEMA_1H_V2,
            "candles_1h_rejected_rows": _SCHEMA_REJECTED,
            "price_disputed_days": _SCHEMA_PRICE_DISPUTED}


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


@dataclass(frozen=True)
class Layout:
    root: Path

    def raw_zip(self, file: ArchiveFile) -> Path:
        return (self.root / "raw" / "binance" / "spot" / "monthly" / "klines"
                / file.symbol / file.interval / file.filename)

    def raw_checksum(self, file: ArchiveFile) -> Path:
        zip_path = self.raw_zip(file)
        return zip_path.with_name(zip_path.name + ".CHECKSUM")

    @property
    def quarantine(self) -> Path:
        return self.root / "quarantine"

    @property
    def content_manifests(self) -> Path:
        return self.root / "manifests" / "content"

    @property
    def run_logs(self) -> Path:
        return self.root / "manifests" / "runs"

    @property
    def catalogue_file(self) -> Path:
        return self.root / "catalogue" / "catalogue.json"

    def dataset_dir(self, dataset: str) -> Path:
        return self.root / "canonical" / dataset


class RunLog:
    """Append-only operational log; expected to differ between runs."""

    def __init__(self, layout: Layout, command: str) -> None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        self.run_id = f"{stamp}-{command}"
        self.path = layout.run_logs / f"{self.run_id}.jsonl"
        self._lock = threading.Lock()

    def log(self, event: str, **fields: Any) -> None:
        record = {"ts": datetime.now(UTC).isoformat(), "run_id": self.run_id, "event": event}
        record.update(fields)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")


def cumulative_bytes(layout: Layout, command: str | tuple[str, ...] | None = None) -> int:
    """Bytes charged by previous runs (shared P3a budget); ``command`` filters by run type."""
    total = 0
    if not layout.run_logs.exists():
        return 0
    for path in sorted(layout.run_logs.glob("*.jsonl")):
        wanted = (command,) if isinstance(command, str) else command
        if wanted is not None and not any(path.stem.endswith(f"-{c}") for c in wanted):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("event") in ("request", "request_error"):
                total += int(record.get("charged", 0))
    return total


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def store_raw(layout: Layout, file: ArchiveFile, zip_bytes: bytes, checksum_text: str) -> None:
    write_atomic(layout.raw_zip(file), zip_bytes)
    write_atomic(layout.raw_checksum(file), checksum_text.encode("utf-8"))


def is_verified_raw(layout: Layout, file: ArchiveFile) -> bool:
    zip_path, checksum_path = layout.raw_zip(file), layout.raw_checksum(file)
    if not (zip_path.exists() and checksum_path.exists()):
        return False
    try:
        digest = official_digest(checksum_path.read_text(encoding="utf-8"))
    except ArchiveError:
        return False
    return sha256_hex(zip_path.read_bytes()) == digest


def _quarantine_paths(layout: Layout, file: ArchiveFile) -> tuple[Path, Path, Path, Path]:
    folder = layout.quarantine / file.filename
    return (folder, folder / file.filename, folder / (file.filename + ".CHECKSUM"),
            folder / "reason.json")


def quarantine(
    layout: Layout,
    file: ArchiveFile,
    *,
    reason: str,
    detail: str,
    zip_bytes: bytes | None = None,
    checksum_text: str | None = None,
    _crash_hook: Callable[[], None] | None = None,
) -> Path:
    """Move a rejected file and its official companion into quarantine, together.

    copy -> verify -> commit (``reason.json``) -> remove source. A crash before the commit leaves
    the raw files intact (the partial quarantine folder is rolled back by ``recover_quarantine``);
    a crash after it is rolled forward. The ZIP and its companion are never separated. If there
    is no companion, ``companion_missing`` is recorded and nothing is synthesised.
    """
    folder, q_zip, q_sum, q_reason = _quarantine_paths(layout, file)
    if zip_bytes is None and layout.raw_zip(file).exists():
        zip_bytes = layout.raw_zip(file).read_bytes()
    if checksum_text is None and layout.raw_checksum(file).exists():
        checksum_text = layout.raw_checksum(file).read_text(encoding="utf-8")
    folder.mkdir(parents=True, exist_ok=True)
    if zip_bytes is not None:
        write_atomic(q_zip, zip_bytes)
        if q_zip.read_bytes() != zip_bytes:
            raise ArchiveError(f"quarantine copy of {file.filename} failed verification")
    if checksum_text is not None:
        write_atomic(q_sum, checksum_text.encode("utf-8"))
        if q_sum.read_text(encoding="utf-8") != checksum_text:
            raise ArchiveError(f"quarantine companion of {file.filename} failed verification")
    write_atomic(q_reason, canonical_json({
        "actual_sha256": sha256_hex(zip_bytes) if zip_bytes is not None else None,
        "companion_missing": checksum_text is None,
        "detail": detail, "file": file.filename, "reason": reason, "url": file.url,
    }))  # commit point
    if _crash_hook is not None:
        _crash_hook()
    _remove_raw(layout, file)
    return folder


def _remove_raw(layout: Layout, file: ArchiveFile) -> None:
    for stale in (layout.raw_zip(file), layout.raw_checksum(file)):
        if stale.exists():
            stale.unlink()


def recover_quarantine(layout: Layout, file: ArchiveFile) -> str | None:
    """Finish or undo an interrupted quarantine. Returns ``ROLLED_BACK``/``ROLLED_FORWARD``."""
    folder, q_zip, q_sum, q_reason = _quarantine_paths(layout, file)
    if not folder.exists():
        return None
    if not q_reason.exists():  # crashed before the commit point: raw is intact, undo the copy
        shutil.rmtree(folder)
        return "ROLLED_BACK"
    leftovers = [p for p in (layout.raw_zip(file), layout.raw_checksum(file)) if p.exists()]
    if not leftovers:
        return None
    for source, copy in ((layout.raw_zip(file), q_zip), (layout.raw_checksum(file), q_sum)):
        if source.exists() and (not copy.exists() or copy.read_bytes() != source.read_bytes()):
            shutil.rmtree(folder)  # committed copy does not match the source: undo instead
            return "ROLLED_BACK"
    _remove_raw(layout, file)
    return "ROLLED_FORWARD"


def restore_from_quarantine(layout: Layout, file: ArchiveFile) -> str | None:
    """Move a quarantined ZIP *and its official companion* back to the raw store.

    Local only. Requires the companion to be present and to match the ZIP; a companion is never
    reconstructed. Returns ``OFFICIAL_CHECKSUM`` on success, else None.
    """
    folder, q_zip, q_sum, _ = _quarantine_paths(layout, file)
    if not (q_zip.exists() and q_sum.exists()):
        return None
    payload, checksum_text = q_zip.read_bytes(), q_sum.read_text(encoding="utf-8")
    try:
        if official_digest(checksum_text) != sha256_hex(payload):
            return None
    except ArchiveError:
        return None
    store_raw(layout, file, payload, checksum_text)
    if (layout.raw_zip(file).read_bytes() != payload
            or layout.raw_checksum(file).read_text(encoding="utf-8") != checksum_text):
        raise ArchiveError(f"restored copy of {file.filename} failed verification")
    shutil.rmtree(folder)
    return "OFFICIAL_CHECKSUM"


def quarantined_files(layout: Layout) -> list[str]:
    if not layout.quarantine.exists():
        return []
    return sorted(p.name for p in layout.quarantine.iterdir() if (p / "reason.json").exists())


def content_hash(rows: list[dict[str, Any]], columns: tuple[str, ...] = CANONICAL_COLUMNS) -> str:
    """SHA-256 over a canonical, sorted row serialisation (never over Parquet bytes)."""
    ordered = sorted(rows, key=lambda r: (r["exchange_symbol"], r["open_time_utc"]))
    digest = hashlib.sha256()
    for row in ordered:
        digest.update("|".join(str(row[column]) for column in columns).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _partition_path(layout: Layout, dataset: str, symbol: str, year: int, month: int) -> Path:
    return (layout.dataset_dir(dataset) / f"symbol={symbol}" / f"year={year}"
            / f"month={month:02d}" / "part.parquet")


partition_path = _partition_path


def read_parquet(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = pq.ParquetFile(path).read().to_pylist()
    return rows


def write_partitions(
    layout: Layout, dataset: str, rows: list[dict[str, Any]], *, prune: bool = True
) -> dict[str, Any]:
    """Write rows by symbol/year/month. Unchanged partitions are left untouched."""
    columns = DATASET_COLUMNS.get(dataset, CANONICAL_COLUMNS)
    schema = _SCHEMAS.get(dataset, _SCHEMA)
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for row in rows:
        moment = datetime.fromtimestamp(row["open_time_utc"] / 1000, tz=UTC)
        groups.setdefault((row["exchange_symbol"], moment.year, moment.month), []).append(row)
    partitions: list[dict[str, Any]] = []
    for (symbol, year, month), part_rows in sorted(groups.items()):
        part_rows.sort(key=lambda r: r["open_time_utc"])
        digest = content_hash(part_rows, columns)
        path = _partition_path(layout, dataset, symbol, year, month)
        try:
            unchanged = path.exists() and content_hash(read_parquet(path), columns) == digest
        except KeyError:  # partition written under an older schema
            unchanged = False
        if not unchanged:
            path.parent.mkdir(parents=True, exist_ok=True)
            table = pa.Table.from_pylist(part_rows, schema=schema)
            tmp = path.with_name("part.parquet.tmp")
            pq.write_table(table, tmp)
            os.replace(tmp, path)
        partitions.append({"content_hash": digest, "month": month, "row_count": len(part_rows),
                           "symbol": symbol, "year": year})
    produced = {_partition_path(layout, dataset, k[0], k[1], k[2]) for k in groups}
    root = layout.dataset_dir(dataset)
    if prune and root.exists():
        for stale in root.glob("symbol=*/year=*/month=*/part.parquet"):
            if stale not in produced:
                stale.unlink()
    return {"dataset": dataset, "dataset_hash": content_hash(rows, columns), "partitions": partitions,
            "row_count": len(rows), "schema_version": "candles-v2"}


def read_dataset(layout: Layout, dataset: str) -> list[dict[str, Any]]:
    root = layout.dataset_dir(dataset)
    rows: list[dict[str, Any]] = []
    if root.exists():
        for path in sorted(root.glob("symbol=*/year=*/month=*/part.parquet")):
            rows.extend(read_parquet(path))
    rows.sort(key=lambda r: (r["exchange_symbol"], r["open_time_utc"]))
    return rows


def write_content_manifest(layout: Layout, name: str, payload: dict[str, Any]) -> Path:
    path = layout.content_manifests / f"{name}.json"
    write_atomic(path, canonical_json(payload))
    return path
