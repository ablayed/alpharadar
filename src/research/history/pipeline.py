"""Pilot orchestration: plan, download, validate, build, universe. Network only via a client."""
from __future__ import annotations

import csv
import io
import threading
from concurrent.futures import ThreadPoolExecutor
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .archive import (
    PARSER_VERSION,
    REQUEST_OVERHEAD_BYTES,
    SCHEMA_VERSION,
    TERMINAL_CANDLE_POLICY,
    ArchiveFile,
    BudgetedClient,
    GapEntry,
    canonical_rows,
    dedupe_rows,
    official_digest,
    parse_kline_rows,
    read_zip_csv,
    session_finer,
    verify_checksum,
)
from .catalogue import Catalogue, ExclusionRegistry, detect_candidates_v2
from .lifecycle import (
    LIFECYCLE_COLUMNS,
    MIGRATIONS,
    P2_GAP_FIELDS,
    build_lifecycle_rows,
    iso_ms,
    migration_gaps,
    terminal_event_status,
    terminal_info_available_from_ms,
)
from .resample import crosscheck, resample_1h
from .store import (
    Layout,
    RunLog,
    content_hash,
    is_verified_raw,
    quarantine,
    quarantined_files,
    recover_quarantine,
    read_dataset,
    restore_from_quarantine,
    sha256_hex,
    write_atomic,
    store_raw,
    write_content_manifest,
    write_partitions,
)
from .timestamps import ArchiveError
from .usage import is_partial
from .universe import (
    DailyBar,
    SymbolInfo,
    compute_membership,
    decision_months,
    membership_csv,
    next_month,
)

DELISTED_SYMBOLS = ["AMBUSDT", "ALPACAUSDT", "RNDRUSDT", "FRONTUSDT"]
PILOT_SYMBOLS = ["ALPACAUSDT", "AMBUSDT", "BTCUSDT", "ETHUSDT", "FRONTUSDT", "RENDERUSDT",
                 "RNDRUSDT", "SLFUSDT"]
ESTIMATED_ZIP_BYTES = {"1h": 40_000, "1d": 3_000}
ESTIMATED_CHECKSUM_BYTES = 100
_PARSE_ERRORS = (ArchiveError, zipfile.BadZipFile, UnicodeDecodeError, csv.Error)


@dataclass(frozen=True)
class PlanItem:
    file: ArchiveFile
    mode: str  # "GET" (zip + checksum) or "HEAD" (existence observation only)
    purpose: str

    @property
    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.file.symbol, self.file.interval, self.file.period, self.mode)


def _months(first: str, last: str) -> list[str]:
    out, current = [], first
    while current <= last:
        out.append(current)
        current = next_month(current)
    return out


def pilot_plan() -> list[PlanItem]:
    spec: list[tuple[str, str, list[str], str, str]] = [
        ("BTCUSDT", "1h", ["2024-12", "2025-01"], "GET", "ms->us boundary; resample cross-check"),
        ("BTCUSDT", "1d", _months("2024-06", "2025-01"), "GET", "history for real membership"),
        ("ETHUSDT", "1h", ["2024-12", "2025-01"], "GET", "ms->us boundary; resample cross-check"),
        ("ETHUSDT", "1d", _months("2024-06", "2025-01"), "GET", "history for real membership"),
        ("AMBUSDT", "1h", ["2025-02"], "GET", "full delisting"),
        ("AMBUSDT", "1d", _months("2024-10", "2025-02"), "GET", "full delisting"),
        ("AMBUSDT", "1h", ["2025-03"], "HEAD", "ARCHIVE_ABSENCE_ONLY expected"),
        ("ALPACAUSDT", "1h", ["2025-05"], "GET", "full delisting"),
        ("ALPACAUSDT", "1d", _months("2025-01", "2025-05"), "GET", "full delisting"),
        ("ALPACAUSDT", "1h", ["2025-06"], "HEAD", "ARCHIVE_ABSENCE_ONLY expected"),
        ("RNDRUSDT", "1h", ["2024-07"], "GET", "migration predecessor"),
        ("RNDRUSDT", "1d", _months("2024-04", "2024-07"), "GET", "migration predecessor"),
        ("RENDERUSDT", "1h", ["2024-07", "2024-08"], "GET", "migration successor"),
        ("RENDERUSDT", "1d", _months("2024-07", "2024-11"), "GET", "migration successor"),
        ("FRONTUSDT", "1h", ["2024-08"], "GET", "migration predecessor"),
        ("SLFUSDT", "1h", ["2024-08", "2024-09"], "GET", "migration successor"),
    ]
    items = [PlanItem(ArchiveFile(sym, iv, month), mode, why)
             for sym, iv, months, mode, why in spec for month in months]
    return sorted(items, key=lambda i: i.sort_key)


def plan_document(items: list[PlanItem]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    estimate = 0
    for item in items:
        if item.mode == "GET":
            cost = (2 * REQUEST_OVERHEAD_BYTES + ESTIMATED_ZIP_BYTES[item.file.interval]
                    + ESTIMATED_CHECKSUM_BYTES)
            urls = [item.file.url, item.file.checksum_url]
        else:
            cost, urls = REQUEST_OVERHEAD_BYTES, [item.file.url]
        estimate += cost
        entries.append({"file": item.file.filename, "mode": item.mode, "purpose": item.purpose,
                        "urls": urls, "estimated_bytes": cost})
    return {
        "estimated_bytes_total": estimate,
        "estimate_basis": "per-request overhead 512 B + assumed 40 kB (1h) / 3 kB (1d) zip + 100 B "
                          "checksum; actual sizes recorded in run logs",
        "files": entries,
        "get_file_count": sum(1 for i in items if i.mode == "GET"),
        "head_file_count": sum(1 for i in items if i.mode == "HEAD"),
        "required_get_files": [i.file.filename for i in items if i.mode == "GET"],
    }


# ---------------------------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------------------------

@dataclass
class DownloadReport:
    downloaded: list[str] = field(default_factory=list)
    skipped_verified: list[str] = field(default_factory=list)
    quarantined: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    head: dict[str, int] = field(default_factory=dict)
    changed: list[str] = field(default_factory=list)
    skipped_quarantined: list[str] = field(default_factory=list)


def run_download(
    layout: Layout, client: BudgetedClient, items: list[PlanItem], log: RunLog,
    expected: dict[str, tuple[str, int]] | None = None, progress_every: int = 0,
    workers: int = 1,
) -> DownloadReport:
    """Resumable download. ``expected`` maps filename -> (etag, size) from the inventory; a
    difference is logged as OBJECT_CHANGED_SINCE_INVENTORY and the new object is still verified
    against its own official checksum. Budget enforcement uses actual bytes only. With
    ``workers`` > 1 objects are fetched concurrently, still under the client's shared request-rate
    limiter and byte reservations."""
    report = DownloadReport()

    def process(item: PlanItem) -> None:
        file = item.file
        if item.mode == "HEAD":
            response = client.request("HEAD", file.url)
            report.head[file.url] = response.status
            log.log("head", url=file.url, status=response.status)
            return
        if is_verified_raw(layout, file):
            report.skipped_verified.append(file.filename)
            log.log("skip_verified", file=file.filename)
            return
        if (layout.quarantine / file.filename / "reason.json").exists():
            report.skipped_quarantined.append(file.filename)
            log.log("skip_quarantined", file=file.filename)
            return
        zip_response = client.request("GET", file.url)
        if zip_response.status != 200:
            report.missing.append(file.filename)
            log.log("missing", file=file.filename, status=zip_response.status)
            return
        if expected and file.filename in expected:
            want_etag, want_size = expected[file.filename]
            if (want_etag and zip_response.etag and zip_response.etag != want_etag) or (
                    want_size and len(zip_response.body) != want_size):
                report.changed.append(file.filename)
                log.log("object_changed_since_inventory", file=file.filename,
                        flag="OBJECT_CHANGED_SINCE_INVENTORY", inventory_etag=want_etag,
                        inventory_size=want_size, etag=zip_response.etag,
                        size=len(zip_response.body))
        checksum_response = client.request("GET", file.checksum_url)
        if checksum_response.status != 200:
            quarantine(layout, file, reason="CHECKSUM_UNAVAILABLE",
                       detail=f"checksum HTTP {checksum_response.status}",
                       zip_bytes=zip_response.body)
            report.quarantined.append(file.filename)
            return
        checksum_text = checksum_response.body.decode("utf-8", errors="replace")
        try:
            matches = verify_checksum(zip_response.body, checksum_text)
            reason, detail = "CHECKSUM_MISMATCH", f"expected {official_digest(checksum_text)}"
        except ArchiveError as exc:
            matches, reason, detail = False, "MALFORMED_CHECKSUM", str(exc)
        if not matches:
            quarantine(layout, file, reason=reason, detail=detail,
                       zip_bytes=zip_response.body, checksum_text=checksum_text)
            report.quarantined.append(file.filename)
            log.log("quarantined", file=file.filename, reason=reason)
            return
        store_raw(layout, file, zip_response.body, checksum_text)
        report.downloaded.append(file.filename)
        log.log("stored", file=file.filename, bytes=len(zip_response.body))

    def progress(seen: int) -> None:
        if progress_every and seen % progress_every == 0:
            print(f"  download: {seen}/{len(items)} objects, {client.spent} bytes charged, "
                  f"{client.requests} requests", flush=True)

    ordered = sorted(items, key=lambda i: i.sort_key)
    try:
        if workers <= 1:
            for seen, item in enumerate(ordered, start=1):
                progress(seen)
                process(item)
        else:
            stop = threading.Event()

            def guarded(item: PlanItem) -> None:
                if stop.is_set():
                    return
                try:
                    process(item)
                except BaseException:
                    stop.set()
                    raise

            first_error: BaseException | None = None
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(guarded, item) for item in ordered]
                try:
                    for seen, future in enumerate(futures, start=1):
                        progress(seen)
                        try:
                            future.result()
                        except BaseException as exc:
                            first_error = first_error or exc
                except BaseException:
                    stop.set()
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
            if first_error is not None:
                raise first_error
    except BaseException as exc:
        log.log("interrupted", error=repr(exc), downloaded=len(report.downloaded))
        raise
    finally:
        if report.head:
            write_content_manifest(layout, "head_observations", {
                "observations": [{"status": s, "url": u} for u, s in sorted(report.head.items())]})
    return report


# ---------------------------------------------------------------------------------------------
# validate / load
# ---------------------------------------------------------------------------------------------

HOUR_MS = 3_600_000
TERMINAL_POLICY_ID = "terminal_v1"
SESSION_POLICY_ID = "partial_session_policy_v1"
VOLUME_FIELDS = ("volume", "quote_volume", "taker_buy_base", "taker_buy_quote")


class PartialTerminalUnverifiable(ArchiveError):
    """The 1h bars needed to reconcile a partial terminal candle are not available."""

    def __init__(self, message: str, detail: dict[str, Any]) -> None:
        super().__init__(message)
        self.detail = detail


class PartialTerminalMismatch(ArchiveError):
    def __init__(self, message: str, detail: dict[str, Any]) -> None:
        super().__init__(message)
        self.detail = detail


@dataclass
class LoadedFile:
    item: PlanItem
    rows: list[dict[str, Any]]
    ledger: list[GapEntry]
    manifest: dict[str, Any]
    terminal: list[dict[str, Any]] = field(default_factory=list)


def is_last_archive(catalogue: Catalogue | None, file: ArchiveFile) -> bool:
    """Policy condition 2: ``file`` is the symbol's last monthly archive for its interval."""
    if catalogue is None or catalogue.status != "VERIFIED":
        return False
    listing = catalogue.pilot_listings.get(file.symbol) or catalogue.sample_listings.get(file.symbol)
    months = (listing or {}).get("intervals", {}).get(file.interval)
    if months:
        return bool(file.period == max(months))
    last = catalogue.inventory_last.get(file.symbol, {}).get(file.interval)
    return last is not None and file.period == last


def reconcile_partial(
    row: dict[str, Any], finer_rows: dict[int, dict[str, Any]], *, file: str, finer_ms: int,
    finer_name: str = "1h", reason_prefix: str = "PARTIAL_TERMINAL",
) -> dict[str, Any]:
    """Compare a shortened candle with the aggregate of the next finer interval's bars.

    OHLC and trade count must match exactly, volumes within 1e-9 relative. Missing finer bars
    give UNVERIFIABLE (the candle stays quarantined); nothing is ever filled in.
    """
    start, end = row["open_time_utc"], row["close_time_utc"]
    wanted = list(range(start, end + 1, finer_ms))
    present = [finer_rows[t] for t in wanted if t in finer_rows]
    base: dict[str, Any] = {
        "file": file,
        "reconciled_against": finer_name,
        "partial_row": {k: row[k] for k in ("exchange_symbol", "open_time_utc", "close_time_utc",
                                              "duration_ms", "open", "high", "low", "close",
                                              *VOLUME_FIELDS, "trade_count")},
        "hourly_rows": [{k: r[k] for k in ("open_time_utc", "open", "high", "low", "close",
                                             *VOLUME_FIELDS, "trade_count")} for r in present],
        "hours_expected": len(wanted),
        "hours_available": len(present),
    }
    if len(present) != len(wanted):
        base.update(comparison={}, result="UNVERIFIABLE", decision="QUARANTINED",
                    reason=f"{reason_prefix}_UNVERIFIABLE" if reason_prefix != "PARTIAL"
                    else "PARTIAL_UNVERIFIABLE")
        return base
    aggregate = {
        "open": present[0]["open"], "high": max(r["high"] for r in present),
        "low": min(r["low"] for r in present), "close": present[-1]["close"],
        "trade_count": sum(r["trade_count"] for r in present),
        **{f: sum(r[f] for r in present) for f in VOLUME_FIELDS},
    }
    comparison: dict[str, Any] = {}
    ok = True
    for name, value in aggregate.items():
        actual = row[name]
        if name in VOLUME_FIELDS:
            rel = abs(actual - value) / max(abs(actual), abs(value), 1e-300) if actual != value else 0.0
            match = rel <= 1e-9
            comparison[name] = {"partial": actual, "aggregate": value, "match": match,
                                "relative_error": rel}
        else:
            match = actual == value
            comparison[name] = {"partial": actual, "aggregate": value, "match": match}
        ok = ok and match
    base.update(comparison=comparison, result="MATCH" if ok else "MISMATCH",
                decision="ACCEPTED" if ok else "QUARANTINED",
                reason="" if ok else f"{reason_prefix}_MISMATCH")
    return base


def reconcile_terminal(
    row: dict[str, Any], h1_rows: dict[int, dict[str, Any]], *, file: str
) -> dict[str, Any]:
    """terminal_candle_policy_v1 condition 5: reconcile a partial row against its 1h bars."""
    return reconcile_partial(row, h1_rows, file=file, finer_ms=HOUR_MS)


def load_file(
    layout: Layout, item: PlanItem, catalogue: Catalogue | None = None,
    h1_by_symbol: dict[str, dict[int, dict[str, Any]]] | None = None,
    *, policy: str = TERMINAL_POLICY_ID,
    m1_by_symbol: dict[str, dict[int, dict[str, Any]]] | None = None,
) -> LoadedFile:
    """Checksum + strict parse of one raw file. Raises ArchiveError family on failure."""
    file = item.file
    payload = layout.raw_zip(file).read_bytes()
    checksum_text = layout.raw_checksum(file).read_text(encoding="utf-8")
    if not verify_checksum(payload, checksum_text):
        raise ArchiveError("SHA-256 does not match the official checksum")
    _, csv_bytes = read_zip_csv(payload)
    session = policy == SESSION_POLICY_ID
    allow = file.interval != "1h" and is_last_archive(catalogue, file)
    raw_rows = parse_kline_rows(csv_bytes, interval=file.interval, allow_terminal_partial=allow,
                                allow_partial_session=session)
    unique, ledger = dedupe_rows(raw_rows, symbol=file.symbol, interval=file.interval,
                                 source_file=file.filename)
    digest = sha256_hex(payload)
    rows = canonical_rows(unique, symbol=file.symbol, source_file=file.filename,
                          source_sha256=digest)
    terminal: list[dict[str, Any]] = []
    last_archive = is_last_archive(catalogue, file)
    for index, row in enumerate(rows):
        if "PARTIAL_TERMINAL_CANDLE" not in row["quality_flags"]:
            continue
        is_terminal = index == len(rows) - 1 and last_archive
        finer_name, finer_ms = (session_finer(file.interval, row["duration_ms"])
                                if session else ("1h", HOUR_MS)) or ("1h", HOUR_MS)
        finer_map = ((m1_by_symbol if finer_name == "1m" else h1_by_symbol) or {}).get(
            file.symbol, {})
        if session:
            row["quality_flags"] = ("PARTIAL_TERMINAL_CANDLE" if is_terminal
                                    else "PARTIAL_SESSION_CANDLE")
            report = reconcile_partial(row, finer_map, file=file.filename, finer_ms=finer_ms,
                                       finer_name=finer_name, reason_prefix="PARTIAL")
        else:
            report = reconcile_terminal(row, finer_map, file=file.filename)
        report["kind"] = "TERMINAL" if is_terminal else "SESSION"
        if report["result"] == "UNVERIFIABLE":
            raise PartialTerminalUnverifiable(
                f"{report['hours_available']} of {report['hours_expected']} {finer_name} bars "
                "available", report)
        if report["result"] == "MISMATCH":
            raise PartialTerminalMismatch(
                f"partial candle differs from its {finer_name} aggregate", report)
        row["reconciled_against"] = finer_name
        if is_terminal or not session:
            row["terminal_event_status"] = terminal_event_status(file.symbol, row["close_time_utc"])
            report["terminal_event_status"] = row["terminal_event_status"]
            report["terminal_information_available_from_ms"] = terminal_info_available_from_ms(
                file.symbol, row["close_time_utc"])
        terminal.append(report)
    units = sorted({r.unit for r in unique})
    manifest = {
        "byte_size": len(payload),
        "canonical_content_hash": content_hash(rows),
        "checksum_provenance": ("RECONSTRUCTED" if layout.raw_checksum(file).with_name(
            file.filename + ".RECONSTRUCTED").exists() else "OFFICIAL_FETCH"),
        "file": file.filename,
        "interval": file.interval,
        "official_sha256": official_digest(checksum_text),
        "parser_version": PARSER_VERSION,
        "partial_terminal_rows": len(terminal),
        "period": file.period,
        "raw_row_count": len(raw_rows),
        "row_count": len(rows),
        "schema_version": SCHEMA_VERSION,
        "symbol": file.symbol,
        "terminal_candle_policy": TERMINAL_CANDLE_POLICY,
        **({"partial_session_policy": SESSION_POLICY_ID} if session else {}),
        "timestamp_unit": units[0] if len(units) == 1 else "mixed",
        "url": file.url,
        "verified_sha256": digest,
    }
    return LoadedFile(item, rows, ledger, manifest, terminal)


@dataclass
class ValidationReport:
    verified: list[str] = field(default_factory=list)
    quarantined: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    restored: list[str] = field(default_factory=list)
    terminal: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.quarantined or self.missing)


def _quarantine_reason(exc: ArchiveError) -> str:
    if isinstance(exc, PartialTerminalUnverifiable):
        return str(exc.detail.get("reason") or "PARTIAL_TERMINAL_UNVERIFIABLE")
    if isinstance(exc, PartialTerminalMismatch):
        return str(exc.detail.get("reason") or "PARTIAL_TERMINAL_MISMATCH")
    return "CHECKSUM_MISMATCH" if "SHA-256" in str(exc) else "PARSE_ERROR"


def load_all(
    layout: Layout, items: list[PlanItem], catalogue: Catalogue | None, log: RunLog | None = None,
    *, policy: str = TERMINAL_POLICY_ID,
) -> tuple[list[LoadedFile], ValidationReport]:
    """Load every required file (1h first, so partial terminal candles can be reconciled).

    Quarantined files are re-examined from their quarantined bytes; no network is used.
    """
    report = ValidationReport()
    loaded: list[LoadedFile] = []
    h1_by_symbol: dict[str, dict[int, dict[str, Any]]] = {}
    m1_by_symbol: dict[str, dict[int, dict[str, Any]]] = {}
    finer_rank = {"1m": 0, "1h": 1}
    ordered = sorted((i for i in items if i.mode == "GET"),
                     key=lambda i: (finer_rank.get(i.file.interval, 2), *i.sort_key))
    for item in ordered:
        file = item.file
        recover_quarantine(layout, file)
        if not layout.raw_zip(file).exists():
            provenance = restore_from_quarantine(layout, file)
            if provenance:
                report.restored.append(f"{file.filename}:{provenance}")
        if not layout.raw_zip(file).exists():
            (report.quarantined if file.filename in quarantined_files(layout)
             else report.missing).append(file.filename)
            continue
        try:
            lf = load_file(layout, item, catalogue, h1_by_symbol, policy=policy,
                           m1_by_symbol=m1_by_symbol)
        except _PARSE_ERRORS as exc:
            payload = layout.raw_zip(file).read_bytes()
            checksum = (layout.raw_checksum(file).read_text(encoding="utf-8")
                        if layout.raw_checksum(file).exists() else None)
            reason = _quarantine_reason(exc) if isinstance(exc, ArchiveError) else "PARSE_ERROR"
            quarantine(layout, file, reason=reason, detail=str(exc), zip_bytes=payload,
                       checksum_text=checksum)
            report.quarantined.append(file.filename)
            detail = getattr(exc, "detail", None)
            if detail:
                report.terminal.append({**detail, "decision": "QUARANTINED", "reason": reason})
            if log:
                log.log("quarantined", file=file.filename, reason=reason, detail=str(exc))
            continue
        if file.interval == "1h":
            h1_by_symbol.setdefault(file.symbol, {}).update(
                {r["open_time_utc"]: r for r in lf.rows})
        elif file.interval == "1m":
            m1_by_symbol.setdefault(file.symbol, {}).update(
                {r["open_time_utc"]: r for r in lf.rows})
        report.verified.append(file.filename)
        report.terminal.extend(lf.terminal)
        loaded.append(lf)
    return loaded, report


def run_validate(
    layout: Layout, items: list[PlanItem], log: RunLog | None = None,
    catalogue: Catalogue | None = None,
) -> ValidationReport:
    return load_all(layout, items, catalogue, log)[1]


# ---------------------------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------------------------

@dataclass
class BuildResult:
    dataset_hashes: dict[str, str] = field(default_factory=dict)
    file_manifests: list[dict[str, Any]] = field(default_factory=list)
    ledger: list[GapEntry] = field(default_factory=list)
    crosscheck: dict[str, Any] = field(default_factory=dict)
    lifecycle: list[dict[str, Any]] = field(default_factory=list)
    gap_mismatches: list[str] = field(default_factory=list)
    head: dict[str, int] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    quarantined: list[str] = field(default_factory=list)
    terminal: list[dict[str, Any]] = field(default_factory=list)


def _first_last(rows: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    spans: dict[str, tuple[int, int]] = {}
    for row in rows:
        sym, t = row["exchange_symbol"], row["open_time_utc"]
        lo, hi = spans.get(sym, (t, t))
        spans[sym] = (min(lo, t), max(hi, t))
    return spans


def _scopes(
    observed: dict[str, tuple[int, int]], h1_rows: list[dict[str, Any]], catalogue: Catalogue | None
) -> dict[str, tuple[str, str]]:
    scopes: dict[str, tuple[str, str]] = {}
    for symbol in observed:
        months = sorted({datetime.fromtimestamp(r["open_time_utc"] / 1000, tz=UTC).strftime("%Y-%m")
                         for r in h1_rows if r["exchange_symbol"] == symbol})
        listed: list[str] = []
        if catalogue is not None and catalogue.status == "VERIFIED":
            listing = catalogue.pilot_listings.get(symbol, {})
            listed = sorted(listing.get("intervals", {}).get("1h", {}))
        if not listed or not months:
            scopes[symbol] = ("UNKNOWN", "UNKNOWN")
        else:
            scopes[symbol] = ("TRUE_FIRST" if listed[0] == months[0] else "PILOT_RANGE_START",
                              "TRUE_LAST" if listed[-1] == months[-1] else "PILOT_RANGE_END")
    return scopes


def run_build(
    layout: Layout, items: list[PlanItem], catalogue: Catalogue | None,
    head: dict[str, int] | None = None,
) -> BuildResult:
    result = BuildResult(head=dict(head or {}))
    loaded, report = load_all(layout, items, catalogue)
    result.missing, result.quarantined = report.missing, report.quarantined
    result.terminal = sorted(report.terminal, key=lambda t: t["file"])
    h1: list[dict[str, Any]] = []
    d1: list[dict[str, Any]] = []
    for lf in sorted(loaded, key=lambda x: x.item.sort_key):
        (h1 if lf.item.file.interval == "1h" else d1).extend(lf.rows)
        result.ledger.extend(lf.ledger)
        result.file_manifests.append(lf.manifest)
        write_content_manifest(layout, f"file_{lf.item.file.filename}", lf.manifest)
    h4, ledger4 = resample_1h(h1, "4h")
    d1r, ledger1d = resample_1h(h1, "1d")
    result.ledger.extend(ledger4 + ledger1d)
    for name, rows in (("candles_1h", h1), ("candles_1d_official", d1), ("candles_4h", h4),
                       ("candles_1d_resampled", d1r)):
        summary = write_partitions(layout, name, rows)
        write_content_manifest(layout, f"dataset_{name}", summary)
        result.dataset_hashes[name] = summary["dataset_hash"]
    complete_d1 = [r for r in d1 if "PARTIAL_TERMINAL_CANDLE" not in r["quality_flags"]]
    result.crosscheck = {
        "scope": "BTCUSDT/ETHUSDT 1d resampled from 1h vs official 1d, 2024-12 and 2025-01 "
                 "(partial terminal candles excluded)",
        **crosscheck([r for r in d1r if r["exchange_symbol"] in ("BTCUSDT", "ETHUSDT")],
                     complete_d1),
    }
    observed = _first_last(h1)
    partial_symbols = {r["exchange_symbol"] for r in d1
                       if "PARTIAL_TERMINAL_CANDLE" in r["quality_flags"]}
    result.lifecycle = build_lifecycle_rows(observed, _scopes(observed, h1, catalogue),
                                            result.head, partial_symbols)
    computed = migration_gaps(observed)
    for pair in MIGRATIONS:
        if pair not in computed:
            result.gap_mismatches.append(f"{pair[0]}->{pair[1]}: observed candles unavailable")
        elif computed[pair] != P2_GAP_FIELDS[pair]:
            result.gap_mismatches.append(f"{pair[0]}->{pair[1]}: {computed[pair]}")
    result.ledger.sort(key=lambda g: g.sort_key())
    return result


def gap_ledger_csv(ledger: list[GapEntry]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["kind", "symbol", "interval", "open_time_utc_ms", "open_time_utc", "count",
                     "detail", "source_file"])
    for g in sorted(ledger, key=lambda e: e.sort_key()):
        writer.writerow([g.kind, g.symbol, g.interval, g.open_time_utc, iso_ms(g.open_time_utc),
                         g.count, g.detail, g.source_file])
    return buffer.getvalue().encode("utf-8")


def lifecycle_csv(rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=LIFECYCLE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------------------------
# universe
# ---------------------------------------------------------------------------------------------

def run_universe(
    layout: Layout, catalogue: Catalogue | None, registry: ExclusionRegistry,
    *, first: str = "2024-10", last: str = "2025-02", top_n: int = 50,
    symbols: list[str] | None = None,
) -> bytes:
    bars: dict[str, list[DailyBar]] = {}
    for row in read_dataset(layout, "candles_1d_official"):
        bars.setdefault(row["exchange_symbol"], []).append(
            DailyBar(row["open_time_utc"], row["close_time_utc"], row["quote_volume"],
                     partial=is_partial(row)))
    first_candle: dict[str, int] = {}
    for row in read_dataset(layout, "candles_1h"):
        sym = row["exchange_symbol"]
        first_candle[sym] = min(first_candle.get(sym, row["open_time_utc"]), row["open_time_utc"])
    flagged: set[str] = set()
    if catalogue is not None and catalogue.status == "VERIFIED":
        flagged = {f["symbol"] for f in detect_candidates_v2(catalogue.symbols, registry)}
    infos: list[SymbolInfo] = []
    for symbol in symbols or PILOT_SYMBOLS:
        exclusion = registry.classify_for_universe(symbol, flagged)
        earliest = catalogue.earliest_month(symbol) if catalogue is not None else None
        infos.append(SymbolInfo(symbol, earliest, exclusion.category if exclusion else None,
                                first_candle.get(symbol)))
    rows = compute_membership(infos, bars, decision_months(first, last), top_n=top_n,
                              registry_version=registry.version)
    return membership_csv(rows)


# ---------------------------------------------------------------------------------------------
# checksum companions (P3a.2)
# ---------------------------------------------------------------------------------------------

@dataclass
class ChecksumReport:
    replaced: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


def reconstructed_files(layout: Layout, items: list[PlanItem]) -> list[PlanItem]:
    return [i for i in items if i.mode == "GET"
            and layout.raw_checksum(i.file).with_name(i.file.filename + ".RECONSTRUCTED").exists()]


def run_refetch_checksums(
    layout: Layout, client: BudgetedClient, items: list[PlanItem], log: RunLog
) -> ChecksumReport:
    """Replace reconstructed companions with the official ones.

    Two phases: fetch and verify every companion against its stored ZIP first; only if all of
    them match is anything written. One failure means nothing is overwritten.
    """
    report = ChecksumReport()
    fetched: list[tuple[ArchiveFile, str]] = []
    for item in sorted(reconstructed_files(layout, items), key=lambda i: i.sort_key):
        file = item.file
        response = client.request("GET", file.checksum_url)
        text = response.body.decode("utf-8", errors="replace")
        try:
            ok = response.status == 200 and verify_checksum(layout.raw_zip(file).read_bytes(), text)
        except ArchiveError:
            ok = False
        log.log("checksum_fetched", file=file.filename, status=response.status, verified=ok,
                official_sha256=text.strip().split()[0] if text.strip() else "",
                zip_sha256=sha256_hex(layout.raw_zip(file).read_bytes()))
        if not ok:
            report.failed.append(file.filename)
        fetched.append((file, text))
    if report.failed:
        return report
    for file, text in fetched:
        write_atomic(layout.raw_checksum(file), text.encode("utf-8"))
        layout.raw_checksum(file).with_name(file.filename + ".RECONSTRUCTED").unlink()
        report.replaced.append(file.filename)
        log.log("checksum_replaced", file=file.filename)
    return report
