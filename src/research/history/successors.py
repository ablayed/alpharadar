"""Isolated Binance successor candles for lifecycle-only economic valuation.

Retrieval delegates to the existing budgeted archive pipeline. Validation uses the existing
checksum, timestamp, and hourly row-quarantine implementations; this module does not alter v4.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .archive import (
    HOUR_MS,
    LISTING_ENDPOINT,
    REQUEST_OVERHEAD_BYTES,
    ArchiveFile,
    BudgetedClient,
    HttpxTransport,
    official_digest,
    verify_checksum,
)
from .catalogue import Lister
from .pipeline import PlanItem, run_download
from .rowpolicy import RECOVERED, SYSTEMIC, SystemicContext, evaluate_hourly_file
from .store import Layout, RunLog, canonical_json, content_hash, write_atomic, write_partitions

MAX_TRANSFER_BYTES = 20_000_000
SYMBOLS = {"MCUSDT": "BEAMXUSDT", "TOMOUSDT": "VICUSDT"}
DATASET_PATH = Path("data/research/successors/successor_candles_1h_v1")
RAW_LAYOUT = Layout(Path("data/research/successors"))
CANONICAL_COLUMNS = (
    "exchange_symbol", "base_asset", "quote_asset", "open_time_utc", "close_time_utc",
    "duration_ms", "open", "high", "low", "close", "volume", "quote_volume", "trade_count",
    "taker_buy_base", "taker_buy_quote", "source_file", "source_sha256", "source_ts_unit",
    "parser_version", "quality_flags", "terminal_event_status",
)


def allowed_archive_url(url: str) -> bool:
    """Keep this run inside the two explicitly permitted Binance Vision hosts."""
    parsed = urlparse(url)
    if parsed.scheme != "https":
        return False
    if parsed.hostname == "data.binance.vision":
        return parsed.path.startswith("/data/spot/monthly/klines/")
    return parsed.hostname == "s3-ap-northeast-1.amazonaws.com" and parsed.path == "/data.binance.vision"


def archive_months(first: str, last: str) -> list[str]:
    if not re.fullmatch(r"\d{4}-\d{2}", first) or not re.fullmatch(r"\d{4}-\d{2}", last):
        raise ValueError("months must use YYYY-MM")
    year, month = map(int, first.split("-"))
    end_y, end_m = map(int, last.split("-"))
    if (year, month) > (end_y, end_m):
        raise ValueError("first month is after last month")
    result = []
    while (year, month) <= (end_y, end_m):
        result.append(f"{year:04d}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return result


def _monthly_listing(client: BudgetedClient, months: list[str]) -> tuple[dict[str, Any], list[PlanItem],
                                                                         dict[str, tuple[str, int]], int]:
    listing = Lister(client)
    detail: dict[str, Any] = {}
    items: list[PlanItem] = []
    expected: dict[str, tuple[str, int]] = {}
    estimated_objects = 0
    for source, successor in SYMBOLS.items():
        prefix = f"data/spot/monthly/klines/{successor}/1h/"
        url = f"{LISTING_ENDPOINT}?list-type=2&delimiter=%2F&max-keys=1000&prefix={prefix}"
        if not allowed_archive_url(url):
            raise ValueError(f"archive host is not allowlisted: {url}")
        result = listing.list(prefix)
        objects = {key.rsplit("/", 1)[-1]: (key, size) for key, size in result.objects}
        available: list[str] = []
        missing: list[str] = []
        sizes: dict[str, dict[str, int]] = {}
        for month in months:
            filename = f"{successor}-1h-{month}.zip"
            zip_obj, checksum_obj = objects.get(filename), objects.get(filename + ".CHECKSUM")
            if zip_obj is None or checksum_obj is None:
                missing.append(month)
                continue
            available.append(month)
            sizes[month] = {"zip": int(zip_obj[1]), "checksum": int(checksum_obj[1])}
            estimated_objects += sum(sizes[month].values()) + 2 * REQUEST_OVERHEAD_BYTES
            archive_file = ArchiveFile(successor, "1h", month)
            for candidate_url in (archive_file.url, archive_file.checksum_url):
                if not allowed_archive_url(candidate_url):
                    raise ValueError(f"archive host is not allowlisted: {candidate_url}")
            items.append(PlanItem(archive_file, "GET", "credited lifecycle successor valuation"))
            etag, _ = result.meta.get(zip_obj[0], ("", ""))
            expected[archive_file.filename] = (etag, int(zip_obj[1]))
        detail[successor] = {"months_available": available, "months_missing_from_listing": missing,
                             "sizes_bytes": sizes}
    return detail, items, expected, estimated_objects


def systemic_context_from_frozen_signatures(path: Path = Path("artifacts/p3b4/signatures.json")) -> SystemicContext:
    body = json.loads(path.read_text("utf-8"))
    signatures = {}
    for row in body.get("signatures", []):
        if row.get("qualifies"):
            signatures[(int(row["open_time_utc_ms"]), str(row["defect_type"]))] = frozenset(
                str(symbol) for symbol in row.get("symbols", []))
    return SystemicContext(signatures, int(body.get("k", 20)))


def verify_checksum_hard(payload: bytes, checksum_text: str) -> str:
    """Return the SHA-256 only when the official checksum matches; otherwise fail closed."""
    if not verify_checksum(payload, checksum_text):
        raise ValueError("official Binance archive checksum mismatch")
    return hashlib.sha256(payload).hexdigest()


def validate_and_write_dataset(months: list[str], *, downloaded_bytes: int,
                               listing_bytes: int) -> dict[str, Any]:
    """Validate verified raw downloads and write canonical bars to the isolated dataset path."""
    context = systemic_context_from_frozen_signatures()
    rows: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    archive_verification: list[dict[str, Any]] = []
    unresolved: dict[str, list[str]] = {}
    for symbol in SYMBOLS.values():
        available = []
        for month in months:
            file = ArchiveFile(symbol, "1h", month)
            zip_path, sum_path = RAW_LAYOUT.raw_zip(file), RAW_LAYOUT.raw_checksum(file)
            if not zip_path.exists() or not sum_path.exists():
                unresolved.setdefault(symbol, []).append(month)
                outcomes.append({"symbol": symbol, "month": month, "status": "MISSING"})
                continue
            payload = zip_path.read_bytes()
            checksum = sum_path.read_text("utf-8")
            source_sha256 = verify_checksum_hard(payload, checksum)
            archive_verification.append({"file": file.filename, "zip_sha256": source_sha256,
                                         "official_sha256": official_digest(checksum),
                                         "checksum_passed": True})
            result = evaluate_hourly_file(payload, checksum, file.filename, symbol, systemic=context)
            if result.outcome not in (RECOVERED, SYSTEMIC):
                unresolved.setdefault(symbol, []).append(month)
                outcomes.append({"symbol": symbol, "month": month, "status": result.outcome,
                                 "reason": result.reason})
                continue
            if not result.kept_rows:
                unresolved.setdefault(symbol, []).append(month)
                outcomes.append({"symbol": symbol, "month": month, "status": "EMPTY_AFTER_POLICY"})
                continue
            rows.extend(result.kept_rows)
            available.append(month)
            outcomes.append({"symbol": symbol, "month": month, "status": "VALIDATED",
                             "row_count": len(result.kept_rows),
                             "partial_observation_count": len(result.observations),
                             "rejected_row_count": len(result.rejected)})
        if not available:
            unresolved.setdefault(symbol, months.copy())

    # This path resolves through Layout.dataset_dir to data/research/successors/<dataset>.
    summary = write_partitions(RAW_LAYOUT, "../successor_candles_1h_v1", rows, prune=True)
    summary["dataset"] = "successor_candles_1h_v1"
    file_hashes = {}
    for path in sorted(DATASET_PATH.glob("symbol=*/year=*/month=*/part.parquet")):
        file_hashes[str(path.relative_to(DATASET_PATH)).replace("\\", "/")] = hashlib.sha256(
            path.read_bytes()).hexdigest()
    body = {
        "dataset": "successor_candles_1h_v1", "dataset_content_sha256": content_hash(rows),
        "dataset_parquet_sha256": hashlib.sha256("".join(file_hashes.values()).encode()).hexdigest(),
        "partition_sha256": file_hashes, "rows": len(rows),
        "symbols": sorted({str(r["exchange_symbol"]) for r in rows}),
        "months_requested": months, "months_validated": {
            symbol: [r["month"] for r in outcomes if r["symbol"] == symbol and r["status"] == "VALIDATED"]
            for symbol in SYMBOLS.values()},
        "months_unresolved": unresolved, "outcomes": outcomes,
        "archive_verification": archive_verification,
        "parsing": "existing parse_hourly_file + evaluate_hourly_file; P2 timestamp normalization",
        "row_quarantine_policy": "row_quarantine_policy_v1",
        "systemic_row_policy": "systemic_row_defect_policy_v1 using frozen p3b4 signatures",
        "checksum": "official Binance companion SHA-256; hard-fail on mismatch",
        "budget": {"cap_bytes": MAX_TRANSFER_BYTES, "listing_bytes_including_prior_dry_run": listing_bytes,
                   "download_bytes_including_overhead": downloaded_bytes,
                   "total_bytes": listing_bytes + downloaded_bytes},
        "write_partitions_summary": summary,
    }
    write_atomic(DATASET_PATH / "manifest.json", canonical_json(body))
    body["manifest_sha256"] = hashlib.sha256((DATASET_PATH / "manifest.json").read_bytes()).hexdigest()
    return body


def retrieve_and_build(months: list[str], *, dry_run_listing_bytes: int) -> dict[str, Any]:
    """Use the existing budgeted downloader, charging the earlier dry-run listing to the cap."""
    client = BudgetedClient(HttpxTransport(), MAX_TRANSFER_BYTES, spent_before=dry_run_listing_bytes,
                            min_interval=0.2)
    try:
        listing, items, expected, estimate = _monthly_listing(client, months)
        estimate_total = dry_run_listing_bytes + client.session_spent + estimate
        if estimate_total > MAX_TRANSFER_BYTES:
            raise ValueError(f"dry-run estimate exceeds {MAX_TRANSFER_BYTES} bytes: {estimate_total}")
        report = run_download(RAW_LAYOUT, client, items, RunLog(RAW_LAYOUT, "p501-successors"),
                              expected=expected, progress_every=10)
        # The archive pipeline quarantines checksum mismatches rather than raising. For this run,
        # any such response is a hard failure and is never admitted to the new dataset.
        if report.quarantined:
            raise ValueError(f"checksum or archive hard-fail: {report.quarantined}")
        requested = sum(len(listing[symbol]["months_available"]) for symbol in SYMBOLS.values())
        if len(report.downloaded) + len(report.skipped_verified) != requested:
            missing = sorted(set(i.file.filename for i in items) -
                             set(report.downloaded) - set(report.skipped_verified))
            # Missing archive files remain explicit unresolved months; there is no zero-fill.
            for name in missing:
                report.missing.append(name)
        manifest = validate_and_write_dataset(months, downloaded_bytes=client.spent - dry_run_listing_bytes,
                                              listing_bytes=dry_run_listing_bytes)
        manifest["listing"] = listing
        manifest["estimated_archive_and_overhead_bytes"] = estimate
        manifest["download_report"] = {"downloaded": report.downloaded,
                                       "skipped_verified": report.skipped_verified,
                                       "missing": report.missing, "changed": report.changed}
        manifest["bytes_fetched_actual_total"] = client.spent
        write_atomic(DATASET_PATH / "manifest.json", canonical_json(manifest))
        manifest["manifest_sha256"] = hashlib.sha256((DATASET_PATH / "manifest.json").read_bytes()).hexdigest()
        if client.spent > MAX_TRANSFER_BYTES:
            raise ValueError(f"actual transfer exceeded {MAX_TRANSFER_BYTES} bytes")
        return manifest
    finally:
        if isinstance(client.transport, HttpxTransport):
            client.transport.close()


def successor_month_coverage(symbol: str, first_slot: int, last_slot: int) -> dict[str, Any]:
    """Require every needed month partition; missing months are unresolved, never zero."""
    from ..economics.events import months_between
    root = DATASET_PATH / f"symbol={symbol}"
    have = set()
    for path in root.glob("year=*/month=*/part.parquet"):
        match = re.search(r"year=(\d+).month=(\d+)", str(path).replace("\\", "/"))
        if match:
            have.add(f"{int(match.group(1)):04d}-{int(match.group(2)):02d}")
    need = months_between(first_slot, last_slot)
    missing = [month for month in need if month not in have]
    return {"successor": symbol, "months_needed": need, "months_missing": missing,
            "status": "COMPLETE" if not missing else "UNRESOLVED",
            "first_slot": first_slot, "last_slot": last_slot,
            "first_tradeable_ms": first_slot * HOUR_MS}


def verify_allowlist(urls: list[str]) -> None:
    invalid = [url for url in urls if not allowed_archive_url(url)]
    if invalid:
        raise ValueError(f"URL outside Binance Vision allowlist: {invalid}")


__all__ = ["MAX_TRANSFER_BYTES", "SYMBOLS", "DATASET_PATH", "archive_months",
           "allowed_archive_url", "retrieve_and_build", "successor_month_coverage",
           "systemic_context_from_frozen_signatures", "validate_and_write_dataset",
           "verify_allowlist", "verify_checksum_hard"]
