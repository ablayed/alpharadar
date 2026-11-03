"""partial_session_policy_v1 support: categorising quarantined files from their actual rows and
working out which finer-interval months (if any) could reconcile them.

Inspection is read-only metadata extraction from checksum-verified files; it never repairs,
clamps or accepts a row. Acceptance happens only in ``pipeline.load_file`` after reconciliation.
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .archive import MINUTE_MS, session_finer, session_shape_ok
from .timestamps import INTERVAL_MS, ArchiveError, normalize_close_timestamp, normalize_timestamp

CATEGORIES = ("MID_SERIES_PARTIAL_SESSION", "NEGATIVE_VOLUME_DEFECT", "TERMINAL_SUB_HOUR", "OTHER")
HOUR_MS = INTERVAL_MS["1h"]
CATEGORY_COLUMNS = (
    "file", "symbol", "interval", "period", "category", "final_archive_month", "rows_in_file",
    "shortened_rows", "shortest_minutes", "all_shortened_on_grid", "needs_finer", "fetch_reason",
    "reconcilable_in_principle", "note",
)


@dataclass
class Finding:
    file: str
    symbol: str
    interval: str
    period: str
    category: str
    final_archive_month: bool
    rows_in_file: int
    shortened: list[dict[str, Any]] = field(default_factory=list)
    defects: list[str] = field(default_factory=list)
    all_on_grid: bool = False
    needs_finer: str = ""
    fetch_reason: str = ""
    reconcilable: bool = False
    note: str = ""

    def csv_row(self) -> dict[str, Any]:
        shortest = min((s["duration_ms"] for s in self.shortened), default=0) / 60_000
        return {
            "file": self.file, "symbol": self.symbol, "interval": self.interval,
            "period": self.period, "category": self.category,
            "final_archive_month": str(self.final_archive_month).lower(),
            "rows_in_file": self.rows_in_file, "shortened_rows": len(self.shortened),
            "shortest_minutes": f"{shortest:.4f}" if self.shortened else "",
            "all_shortened_on_grid": str(self.all_on_grid).lower(), "needs_finer": self.needs_finer,
            "fetch_reason": self.fetch_reason,
            "reconcilable_in_principle": str(self.reconcilable).lower(), "note": self.note,
        }


def parse_name(filename: str) -> tuple[str, str, str]:
    """SYMBOL-INTERVAL-YYYY-MM.zip -> (symbol, interval, period)."""
    stem = filename[:-4] if filename.endswith(".zip") else filename
    symbol, interval = stem.split("-")[0], stem.split("-")[1]
    return symbol, interval, stem[-7:]


def _scan(payload: bytes, interval: str) -> tuple[int, list[dict[str, Any]], list[str]]:
    """Lenient row scan: (row count, shortened rows, defects). Never raises on content."""
    step = INTERVAL_MS[interval]
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = archive.infolist()
        if len(members) != 1:
            return 0, [], [f"{len(members)} ZIP members"]
        table = list(csv.reader(io.TextIOWrapper(io.BytesIO(archive.read(members[0])),
                                                 encoding="utf-8", newline="")))
    shortened: list[dict[str, Any]] = []
    defects: list[str] = []
    for number, row in enumerate(table, start=1):
        try:
            open_ms, _ = normalize_timestamp(int(row[0]), interval=interval)
            close_ms, _ = normalize_close_timestamp(int(row[6]), interval=interval)
            volumes = [float(row[5]), float(row[7]), float(row[9]), float(row[10])]
            trades = int(row[8])
        except (ArchiveError, ValueError, IndexError):
            defects.append(f"row {number}: unparseable")
            continue
        if min(volumes) < 0 or trades < 0:
            defects.append(f"row {number}: negative volume or trade count")
        duration = close_ms - open_ms + 1
        if duration <= 0:
            defects.append(f"row {number}: close precedes open")
        elif duration != step:
            shortened.append({
                "row": number, "is_last_row": number == len(table), "duration_ms": duration,
                "trades": trades, "volume": volumes[0],
                "on_grid": session_shape_ok(open_ms, close_ms, step, interval),
                "open_on_grid": open_ms % step == 0,
                "close_plus_1_on_minute": (close_ms + 1) % MINUTE_MS == 0,
                "close_plus_1_on_hour": (close_ms + 1) % HOUR_MS == 0,
            })
    return len(table), shortened, defects


def inspect_file(payload: bytes, filename: str, final_month: bool) -> Finding:
    """Category and reconciliation needs of one quarantined file, from its rows."""
    symbol, interval, period = parse_name(filename)
    rows, shortened, defects = _scan(payload, interval)
    finding = Finding(filename, symbol, interval, period, "OTHER", final_month, rows, shortened,
                      defects)
    finding.all_on_grid = bool(shortened) and all(s["on_grid"] for s in shortened)
    negative = any("negative" in d for d in defects)
    last_short = next((s for s in shortened if s["is_last_row"]), None)
    if negative:
        finding.category = "NEGATIVE_VOLUME_DEFECT"
        finding.note = "official file contains negative volume or trade count; never clamped"
    elif defects:
        finding.note = "; ".join(defects[:3])
    elif final_month and last_short is not None and last_short["duration_ms"] < HOUR_MS:
        finding.category = "TERMINAL_SUB_HOUR"
        finding.note = "final row of the final archive month is shorter than one hour"
    elif shortened and not final_month:
        finding.category = "MID_SERIES_PARTIAL_SESSION"
    elif shortened:
        finding.note = "final archive month: shortened rows outside the terminal sub-hour case"
    else:
        finding.note = "no shortened row found (see parse error)"
    if shortened and not defects:
        off = [s for s in shortened if not s["on_grid"]]
        if off:
            finding.note = (finding.note + "; " if finding.note else "") + (
                f"{len(off)} shortened row(s) not on the finer-interval grid (close+1 or open "
                "off-grid): cannot be reconciled")
        needs = {session_finer(interval, s["duration_ms"])[0]  # type: ignore[index]
                 for s in shortened if s["on_grid"] and session_finer(interval, s["duration_ms"])}
        finding.reconcilable = finding.all_on_grid
        if finding.reconcilable:
            finding.needs_finer = "+".join(sorted(needs))
            reasons = []
            for s in shortened:
                if session_finer(interval, s["duration_ms"]) == ("1m", MINUTE_MS):
                    reasons.append(
                        f"row {s['row']}: {interval} candle of {s['duration_ms'] / 60_000:g} min "
                        "is shorter than the 1h grid")
            finding.fetch_reason = "; ".join(reasons)
    return finding


def inspect_quarantine(
    quarantine_csv: Path, quarantine_dir: Path, last_months: dict[tuple[str, str], str],
    raw_dir: Path | None = None,
) -> list[Finding]:
    """Findings for every row of ``quarantined_files.csv`` (never hardcoded counts)."""
    findings: list[Finding] = []
    with quarantine_csv.open(encoding="utf-8", newline="") as handle:
        names = [row["file"] for row in csv.DictReader(handle)]
    for name in sorted(names):
        symbol, interval, period = parse_name(name)
        folder = quarantine_dir / name
        zip_path = folder / name
        if not zip_path.exists() and raw_dir is not None:
            zip_path = raw_dir / symbol / interval / name  # restored after reconciliation
        final = last_months.get((symbol, interval)) == period
        if zip_path.exists():
            findings.append(inspect_file(zip_path.read_bytes(), name, final))
        else:
            reason = (json.loads((folder / "reason.json").read_text("utf-8")).get("reason", "")
                      if (folder / "reason.json").exists() else "missing")
            findings.append(Finding(name, symbol, interval, period, "OTHER", final, 0,
                                    note=f"quarantined bytes not found ({reason})"))
    return findings


def categories_csv(findings: list[Finding]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CATEGORY_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(f.csv_row() for f in findings)
    return buffer.getvalue().encode("utf-8")


def inspect_live(
    names: list[str], quarantine_dir: Path, last_months: dict[tuple[str, str], str]
) -> list[Finding]:
    """Findings for files currently in quarantine (including newly quarantined 1h spell files)."""
    findings: list[Finding] = []
    for name in sorted(names):
        symbol, interval, period = parse_name(name)
        zip_path = quarantine_dir / name / name
        if zip_path.exists():
            findings.append(inspect_file(zip_path.read_bytes(), name,
                                         last_months.get((symbol, interval)) == period))
    return findings
