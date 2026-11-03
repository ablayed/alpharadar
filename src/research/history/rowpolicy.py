"""row_quarantine_policy_v1: row-level handling of shortened hourly rows.

File-level quarantine stays for checksum failures, ZIP/CSV structure faults, wrong column counts,
non-numeric fields, conflicting duplicates, and any hard invariant violated by any row (OHLC
invariant, negative volume or trades, close before open, open off the grid, duration beyond the
interval, a row overlapping the next row's open).

A *shortened* row (``close < open + interval - 1``) that passes every hard invariant and does not
overlap the next row is handled row by row: if it reconciles under partial_session_policy_v1 that
result is kept; otherwise it is a **partial observation** - real recorded trading, never a bar and
never proof of a halt. Every other valid row of the file is kept. Hours missing after an observation
are gaps; nothing is ever filled, clamped or repaired.
"""
from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass, field
from typing import Any

from .archive import (
    GapEntry,
    RawKline,
    canonical_rows,
    dedupe_rows,
    read_zip_csv,
    session_shape_ok,
    verify_checksum,
)
from .pipeline import reconcile_partial
from .timestamps import INTERVAL_MS, ArchiveError, normalize_close_timestamp, normalize_timestamp

POLICY_ID = "row_quarantine_policy_v1"
RECOVERED = "RECOVERED_WITH_MARKERS"
STILL = "STILL_QUARANTINED"
FLAG = "PARTIAL_UNRECONCILED"
HOUR_MS = INTERVAL_MS["1h"]
OBSERVATION_COLUMNS_EXTRA = ("close_offset_ms", "zero_trade", "next_open_gap_hours", "halt_inference")


@dataclass
class RowOutcome:
    file: str
    outcome: str
    reason: str
    kept_rows: list[dict[str, Any]] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    ledger: list[GapEntry] = field(default_factory=list)
    accepted_partial_session: int = 0
    detail: str = ""

    @property
    def markers(self) -> int:
        return len(self.observations)


def _still(file: str, reason: str, detail: str = "") -> RowOutcome:
    return RowOutcome(file, STILL, reason, detail=detail)


def _parse(table: list[list[str]], interval: str) -> tuple[list[RawKline], str, str]:
    """Rows -> RawKline in file order, or (reason, detail) for a structural fault."""
    rows: list[RawKline] = []
    for number, row in enumerate(table, start=1):
        if len(row) != 12:
            return [], "COLUMN_COUNT", f"row {number}: expected 12 columns, got {len(row)}"
        try:
            raw_open, raw_close = int(row[0]), int(row[6])
            o, h, lo, c, v, qv = map(float, (row[1], row[2], row[3], row[4], row[5], row[7]))
            trades = int(row[8])
            tb, tq = float(row[9]), float(row[10])
        except ValueError:
            return [], "NON_NUMERIC_FIELD", f"row {number}: non-numeric kline field"
        try:
            open_ms, unit = normalize_timestamp(raw_open, interval=interval)
            close_ms, close_unit = normalize_close_timestamp(raw_close, interval=interval)
        except ArchiveError as exc:
            return [], "TIMESTAMP_UNREADABLE", f"row {number}: {exc}"
        rows.append(RawKline(open_ms, close_ms, o, h, lo, c, v, qv, trades, tb, tq,
                             unit if unit == close_unit else "mixed"))
    return rows, "", ""


def hard_violations(rows: list[RawKline], step: int) -> list[tuple[str, str]]:
    """(reason, detail) for every hard-invariant violation; empty means the file may proceed."""
    out: list[tuple[str, str]] = []
    for number, r in enumerate(rows, start=1):
        if min(r.volume, r.quote_volume, r.taker_base, r.taker_quote) < 0 or r.trades < 0:
            out.append(("NEGATIVE_VOLUME_OR_TRADES", f"row {number}"))
        if r.close_ms < r.open_ms:
            out.append(("CLOSE_BEFORE_OPEN", f"row {number}"))
        elif r.close_ms - r.open_ms + 1 > step:
            out.append(("DURATION_EXCEEDS_INTERVAL", f"row {number}"))
        if r.high < max(r.open, r.close, r.low) or r.low > min(r.open, r.close, r.high):
            out.append(("OHLC_INVARIANT", f"row {number}"))
        if r.open_ms % step:
            out.append(("OPEN_OFF_GRID", f"row {number}"))
    ordered = sorted(rows, key=lambda r: r.open_ms)
    for a, b in zip(ordered, ordered[1:], strict=False):
        if a.open_ms != b.open_ms and a.close_ms >= b.open_ms:
            out.append(("OVERLAPS_NEXT_ROW", f"open {a.open_ms}"))
    return out


def evaluate_hourly_file(
    payload: bytes, checksum_text: str | None, file: str, symbol: str,
    *, m1_rows: dict[int, dict[str, Any]] | None = None,
) -> RowOutcome:
    """Apply row_quarantine_policy_v1 to one stored 1h file (no network, no repair)."""
    step = INTERVAL_MS["1h"]
    if checksum_text is None:
        return _still(file, "COMPANION_MISSING")
    try:
        if not verify_checksum(payload, checksum_text):
            return _still(file, "CHECKSUM_FAILURE")
    except ArchiveError as exc:
        return _still(file, "CHECKSUM_FAILURE", str(exc))
    try:
        _, csv_bytes = read_zip_csv(payload)
        table = list(csv.reader(io.TextIOWrapper(io.BytesIO(csv_bytes), encoding="utf-8",
                                                 newline="")))
    except (ArchiveError, zipfile.BadZipFile, UnicodeDecodeError, csv.Error) as exc:
        return _still(file, "ZIP_OR_CSV_STRUCTURE", str(exc))
    if not table:
        return _still(file, "EMPTY_FILE")
    rows, reason, detail = _parse(table, "1h")
    if reason:
        return _still(file, reason, detail)
    by_open: dict[int, RawKline] = {}
    for r in rows:
        previous = by_open.get(r.open_ms)
        if previous is not None and previous != r:
            return _still(file, "CONFLICTING_DUPLICATE", f"open {r.open_ms}")
        by_open[r.open_ms] = r
    unique = [by_open[k] for k in sorted(by_open)]
    violations = hard_violations(unique, step)
    if violations:
        reasons = sorted({v[0] for v in violations})
        return _still(file, "+".join(reasons), "; ".join(f"{a}: {b}" for a, b in violations[:3]))

    sha = _sha(payload)
    kept_raw: list[RawKline] = []
    observed: list[tuple[RawKline, float | None]] = []
    accepted = 0
    next_open = {u.open_ms: (unique[i + 1].open_ms if i + 1 < len(unique) else None)
                 for i, u in enumerate(unique)}
    for r in unique:
        if r.close_ms - r.open_ms + 1 == step:
            kept_raw.append(r)
            continue
        # a shortened row: reconcile under partial_session_policy_v1 if it can be, else observe it
        candidate = canonical_rows([r], symbol=symbol, source_file=file, source_sha256=sha)[0]
        report = (reconcile_partial(candidate, m1_rows, file=file, finer_ms=INTERVAL_MS["1m"],
                                    finer_name="1m", reason_prefix="PARTIAL")
                  if m1_rows and session_shape_ok(r.open_ms, r.close_ms, step, "1h") else None)
        if report is not None and report["result"] == "MATCH":
            kept_raw.append(RawKline(r.open_ms, r.close_ms, r.open, r.high, r.low, r.close,
                                     r.volume, r.quote_volume, r.trades, r.taker_base,
                                     r.taker_quote, r.unit, True))
            accepted += 1
            continue
        nxt = next_open[r.open_ms]
        gap = None if nxt is None else (nxt - (r.open_ms + step)) / HOUR_MS
        observed.append((r, gap))
    kept, ledger = dedupe_rows(kept_raw, symbol=symbol, interval="1h", source_file=file) \
        if kept_raw else ([], [])
    kept_rows = canonical_rows(kept, symbol=symbol, source_file=file, source_sha256=sha)
    for row in kept_rows:
        if "PARTIAL_TERMINAL_CANDLE" in row["quality_flags"]:
            row["quality_flags"] = "PARTIAL_SESSION_CANDLE"
            row["reconciled_against"] = "1m"
    observations: list[dict[str, Any]] = []
    for r, gap in observed:
        row = canonical_rows([r], symbol=symbol, source_file=file, source_sha256=sha)[0]
        row["quality_flags"] = FLAG
        row["terminal_event_status"] = ""
        row["close_offset_ms"] = (r.open_ms + step - 1) - r.close_ms
        row["zero_trade"] = r.trades == 0
        row["next_open_gap_hours"] = gap
        row["halt_inference"] = "LIKELY_HALT" if gap is not None and gap > 0 else "UNKNOWN"
        observations.append(row)
    return RowOutcome(file, RECOVERED, "SHORTENED_ROWS_HANDLED_PER_ROW", kept_rows, observations,
                      ledger, accepted)


def _sha(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()
