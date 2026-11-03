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

P3b-4 adds ``systemic_row_defect_policy_v1``: a hard-invariant row that carries an exchange-wide
signature (same defect type at the same normalised open timestamp in at least K distinct symbols'
files) may be excluded on its own instead of quarantining the file. Idiosyncratic defects stay
file-level. The excluded row is stored unaltered and its uncertain interval becomes a gap.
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
SYSTEMIC_POLICY_ID = "systemic_row_defect_policy_v1"
SYSTEMIC = "RECOVERED_SYSTEMIC"
SYSTEMIC_EVIDENCE = "SYSTEMIC_INVALID_OBSERVATION"
SYSTEMIC_GAP_KIND = "SYSTEMIC_INVALID_OBSERVATION"
DEFAULT_K = 20
MAX_SYSTEMIC_ROWS = 2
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
    rejected: list[dict[str, Any]] = field(default_factory=list)
    signature_ids: list[str] = field(default_factory=list)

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


def parse_hourly_file(
    payload: bytes, checksum_text: str | None, file: str
) -> tuple[list[RawKline], dict[int, list[str]], RowOutcome | None]:
    """Verify and parse one stored 1h file: (unique rows by open, raw CSV fields by open, or the
    file-level outcome for a structural fault). Never repairs anything."""
    if checksum_text is None:
        return [], {}, _still(file, "COMPANION_MISSING")
    try:
        if not verify_checksum(payload, checksum_text):
            return [], {}, _still(file, "CHECKSUM_FAILURE")
    except ArchiveError as exc:
        return [], {}, _still(file, "CHECKSUM_FAILURE", str(exc))
    try:
        _, csv_bytes = read_zip_csv(payload)
        table = list(csv.reader(io.TextIOWrapper(io.BytesIO(csv_bytes), encoding="utf-8",
                                                 newline="")))
    except (ArchiveError, zipfile.BadZipFile, UnicodeDecodeError, csv.Error) as exc:
        return [], {}, _still(file, "ZIP_OR_CSV_STRUCTURE", str(exc))
    if not table:
        return [], {}, _still(file, "EMPTY_FILE")
    rows, reason, detail = _parse(table, "1h")
    if reason:
        return [], {}, _still(file, reason, detail)
    by_open: dict[int, RawKline] = {}
    raw_by_open: dict[int, list[str]] = {}
    for r, fields in zip(rows, table, strict=True):
        previous = by_open.get(r.open_ms)
        if previous is not None and previous != r:
            return [], {}, _still(file, "CONFLICTING_DUPLICATE", f"open {r.open_ms}")
        by_open[r.open_ms] = r
        raw_by_open.setdefault(r.open_ms, fields)
    return [by_open[k] for k in sorted(by_open)], raw_by_open, None


def row_defects(rows: list[RawKline], step: int) -> dict[int, list[str]]:
    """Hard-invariant defect types by exact normalised open timestamp (never by row index). An
    overlap is attributed to the earlier row."""
    out: dict[int, set[str]] = {}
    for r in rows:
        kinds = out.setdefault(r.open_ms, set())
        if min(r.volume, r.quote_volume, r.taker_base, r.taker_quote) < 0 or r.trades < 0:
            kinds.add("NEGATIVE_VOLUME_OR_TRADES")
        if r.close_ms < r.open_ms:
            kinds.add("CLOSE_BEFORE_OPEN")
        elif r.close_ms - r.open_ms + 1 > step:
            kinds.add("DURATION_EXCEEDS_INTERVAL")
        if r.high < max(r.open, r.close, r.low) or r.low > min(r.open, r.close, r.high):
            kinds.add("OHLC_INVARIANT")
        if r.open_ms % step:
            kinds.add("OPEN_OFF_GRID")
    ordered = sorted(rows, key=lambda r: r.open_ms)
    for a, b in zip(ordered, ordered[1:], strict=False):
        if a.open_ms != b.open_ms and a.close_ms >= b.open_ms:
            out[a.open_ms].add("OVERLAPS_NEXT_ROW")
    return {k: sorted(v) for k, v in sorted(out.items()) if v}


def signature_id(open_ms: int, defect_type: str) -> str:
    return f"SIG-{open_ms}-{defect_type}"


@dataclass(frozen=True)
class SystemicContext:
    """Exchange-wide signatures computed from the files themselves: (open_ms, defect type) ->
    distinct symbols whose file carries that defect at that exact timestamp."""

    signatures: dict[tuple[int, str], frozenset[str]]
    k: int = DEFAULT_K

    def qualifies(self, open_ms: int, defect_type: str) -> bool:
        return len(self.signatures.get((open_ms, defect_type), frozenset())) >= self.k


def scan_signatures(
    defects_by_file: dict[str, tuple[str, dict[int, list[str]]]], k: int = DEFAULT_K
) -> SystemicContext:
    """{file: (symbol, defects by open)} -> signatures across distinct symbols."""
    acc: dict[tuple[int, str], set[str]] = {}
    for symbol, defects in defects_by_file.values():
        for open_ms, kinds in defects.items():
            for kind in kinds:
                acc.setdefault((open_ms, kind), set()).add(symbol)
    return SystemicContext({key: frozenset(v) for key, v in sorted(acc.items())}, k)


def uncertain_interval(r: RawKline, step: int) -> tuple[int, int]:
    """Earliest to latest instant the defective row could cover: from its open to the larger of
    its close and its slot end (an overlap with the next row is covered by the close)."""
    return r.open_ms, max(r.close_ms, r.open_ms + step - 1)


def interval_hours(start: int, end: int, step: int) -> int:
    return end // step - start // step + 1


def systemic_exclusion(
    unique: list[RawKline], defects: dict[int, list[str]], context: SystemicContext,
    file: str, step: int,
) -> tuple[list[RawKline], list[RawKline], str, str]:
    """Apply the three conditions. Returns (remaining, excluded, reason, detail); a non-empty
    reason means the file stays quarantined whole."""
    if len(defects) > MAX_SYSTEMIC_ROWS:
        return [], [], "TOO_MANY_DEFECTIVE_ROWS", f"{len(defects)} defective rows"
    for open_ms, kinds in defects.items():
        for kind in kinds:
            if not context.qualifies(open_ms, kind):
                n = len(context.signatures.get((open_ms, kind), frozenset()))
                return [], [], "NO_SYSTEMIC_SIGNATURE", f"{kind} at {open_ms}: {n} symbols < {context.k}"
    excluded = [r for r in unique if r.open_ms in defects]
    remaining = [r for r in unique if r.open_ms not in defects]
    leftover = hard_violations(remaining, step)
    if leftover:
        return [], [], "NEIGHBOUR_OR_REMAINDER_INVALID", "; ".join(f"{a}: {b}" for a, b in leftover[:3])
    return remaining, excluded, "", ""


def evaluate_hourly_file(
    payload: bytes, checksum_text: str | None, file: str, symbol: str,
    *, m1_rows: dict[int, dict[str, Any]] | None = None, systemic: SystemicContext | None = None,
) -> RowOutcome:
    """Apply row_quarantine_policy_v1 (and, when ``systemic`` is given, the P3b-4
    systemic_row_defect_policy_v1) to one stored 1h file (no network, no repair)."""
    step = INTERVAL_MS["1h"]
    unique, raw_by_open, fault = parse_hourly_file(payload, checksum_text, file)
    if fault is not None:
        return fault
    violations = hard_violations(unique, step)
    rejected_rows: list[RawKline] = []
    signature_ids: list[str] = []
    if violations:
        reasons = sorted({v[0] for v in violations})
        base_reason = "+".join(reasons)
        base_detail = "; ".join(f"{a}: {b}" for a, b in violations[:3])
        if systemic is None:
            return _still(file, base_reason, base_detail)
        defects = row_defects(unique, step)
        remaining, rejected_rows, why, why_detail = systemic_exclusion(unique, defects, systemic,
                                                                       file, step)
        if why:
            return _still(file, why, f"{base_reason}: {why_detail}")
        unique = remaining
        signature_ids = [signature_id(r.open_ms, k) for r in rejected_rows for k in defects[r.open_ms]]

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
    if not rejected_rows:
        return RowOutcome(file, RECOVERED, "SHORTENED_ROWS_HANDLED_PER_ROW", kept_rows, observations,
                          ledger, accepted)
    rejected = [rejected_row(r, raw_by_open[r.open_ms], symbol, file, sha, step,
                             [signature_id(r.open_ms, k) for k in defects[r.open_ms]],
                             defects[r.open_ms]) for r in rejected_rows]
    for row in rejected:
        ledger.append(GapEntry(
            SYSTEMIC_GAP_KIND, symbol, "1h", row["uncertain_start_ms"] - row["uncertain_start_ms"] % step,
            row["uncertain_hours"],
            f"uncertain interval {row['uncertain_start_ms']}..{row['uncertain_end_ms']} ms of a "
            f"{row['defect_type']} row ({row['signature_id']}); {SYSTEMIC_EVIDENCE}; never filled",
            file))
    return RowOutcome(file, SYSTEMIC, "SYSTEMIC_ROW_EXCLUDED", kept_rows, observations, ledger,
                      accepted, rejected=rejected, signature_ids=signature_ids)


RAW_COLUMNS = ("raw_open_time", "raw_open", "raw_high", "raw_low", "raw_close", "raw_volume",
               "raw_close_time", "raw_quote_volume", "raw_trade_count", "raw_taker_buy_base",
               "raw_taker_buy_quote", "raw_ignore")


def rejected_row(
    r: RawKline, fields: list[str], symbol: str, file: str, sha: str, step: int,
    signature_ids: list[str], defect_types: list[str],
) -> dict[str, Any]:
    """The defective row exactly as the file has it, plus its provenance and uncertain interval."""
    start, end = uncertain_interval(r, step)
    row: dict[str, Any] = {
        "exchange_symbol": symbol, "open_time_utc": r.open_ms, "close_time_utc": r.close_ms,
        **dict(zip(RAW_COLUMNS, fields, strict=True)),
        "source_file": file, "source_sha256": sha,
        "defect_type": "+".join(defect_types), "signature_id": ";".join(signature_ids),
        "evidence_status": SYSTEMIC_EVIDENCE,
        "uncertain_start_ms": start, "uncertain_end_ms": end,
        "uncertain_hours": interval_hours(start, end, step),
    }
    return row


def _sha(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()
