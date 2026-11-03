"""Corporate actions as lifecycle events. Series stay separate: nothing is ever stitched.

Dates and the trading-interruption span are derived from the archive's own first/last candle
timestamps (read leniently from checksum-verified files, including quarantined ones, as metadata
only). Candidate detection lists coincidences for human review and never links series.
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .evidence import EvidenceSource
from .store import Layout
from .timestamps import INTERVAL_MS, ArchiveError, normalize_close_timestamp, normalize_timestamp

DAY_MS = INTERVAL_MS["1d"]
CANDIDATE_WINDOW_DAYS = 14
_BN = "https://www.binance.com/en"


@dataclass(frozen=True)
class CorporateAction:
    event_id: str
    event_type: str  # TOKEN_SWAP | FORK_DISTRIBUTION
    old_symbol: str
    successors: tuple[str, ...]
    ratio_text: str
    old_units: float
    new_units: tuple[float, ...]
    source_url: str
    needles: tuple[str, ...]


EVENTS = (
    CorporateAction("VEN_TO_VET_2018", "TOKEN_SWAP", "VENUSDT", ("VETUSDT",),
                    "1 VEN : 100 VET", 1.0, (100.0,),
                    f"{_BN}-ZA/support/announcement/detail/360008162992", ("VEN", "VET")),
    CorporateAction("NPXS_TO_PUNDIX_2021", "TOKEN_SWAP", "NPXSUSDT", ("PUNDIXUSDT",),
                    "1000 NPXS : 1 PUNDIX", 1000.0, (1.0,),
                    f"{_BN}/support/announcement/detail/8bdcb060635b491d912247fb00603d4d",
                    ("NPXS", "PUNDIX")),
    CorporateAction("BCC_FORK_2018", "FORK_DISTRIBUTION", "BCCUSDT", ("BCHABCUSDT", "BCHSVUSDT"),
                    "1 BCC : 1 BCHABC + 1 BCHSV", 1.0, (1.0, 1.0),
                    f"{_BN}/support/announcement/detail/360019875411", ("BCC", "BCH")),
)


def evidence_sources() -> tuple[EvidenceSource, ...]:
    return tuple(EvidenceSource(e.event_id, "OFFICIAL_BINANCE", e.source_url, e.needles)
                 for e in EVENTS)


def evidence_status(fetched: list[dict[str, Any]], url: str) -> str:
    """FETCHED if the page was retrieved with its key terms, else URL_SUPPLIED_BY_REVIEWER."""
    for entry in fetched:
        if entry["url"] == url and entry.get("status") == 200 and entry.get("needles_found"):
            return "FETCHED"
    return "URL_SUPPLIED_BY_REVIEWER"


def _scan_ends(payload: bytes, interval: str) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """((first open, first close), (last open, last close)) in ms; lenient, metadata only."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = archive.infolist()
        if len(members) != 1:
            return None
        table = list(csv.reader(io.TextIOWrapper(io.BytesIO(archive.read(members[0])),
                                                 encoding="utf-8", newline="")))
    stamps: list[tuple[int, int]] = []
    for row in table:
        try:
            stamps.append((normalize_timestamp(int(row[0]), interval=interval)[0],
                           normalize_close_timestamp(int(row[6]), interval=interval)[0]))
        except (ArchiveError, ValueError, IndexError):
            continue
    return (stamps[0], stamps[-1]) if stamps else None


def archive_bounds(layout: Layout, symbol: str, interval: str = "1d") -> dict[str, Any] | None:
    """First and last candle of a symbol from its raw (or quarantined) monthly archives."""
    from .store import Layout as _L  # noqa: F401  (type only)

    files: dict[str, Path] = {}
    raw_dir = layout.root / "raw" / "binance" / "spot" / "monthly" / "klines" / symbol / interval
    if raw_dir.exists():
        for p in raw_dir.glob(f"{symbol}-{interval}-*.zip"):
            files[p.name[-11:-4]] = p
    if layout.quarantine.exists():
        for folder in layout.quarantine.glob(f"{symbol}-{interval}-*.zip"):
            inner = folder / folder.name
            if inner.exists():
                files.setdefault(folder.name[-11:-4], inner)
    if not files:
        return None
    first_ends = _scan_ends(files[min(files)].read_bytes(), interval)
    last_ends = _scan_ends(files[max(files)].read_bytes(), interval)
    if first_ends is None or last_ends is None:
        return None
    return {"first_open": first_ends[0][0], "first_close": first_ends[0][1],
            "last_open": last_ends[1][0], "last_close": last_ends[1][1],
            "first_month": min(files), "last_month": max(files), "granularity": interval}


def _iso(ms: int | None) -> str:
    return "" if ms is None else datetime.fromtimestamp(ms / 1000, tz=UTC).strftime(
        "%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


CORPORATE_COLUMNS = (
    "event_id", "event_type", "old_symbol", "successor_symbols", "ratio_text", "old_units",
    "new_units", "old_last_candle_open", "old_last_candle_close", "successor_first_candles",
    "interruption_hours", "overlap_hours", "granularity", "source_url", "evidence_status", "series_stitched",
    "usage_rule",
)
USAGE_RULE = ("a holding passing through the event receives the stated ratio of the successor(s); "
              "no trading is assumed during the interruption; series are never stitched")


def corporate_rows(layout: Layout, fetched: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event in EVENTS:
        old = archive_bounds(layout, event.old_symbol)
        firsts: dict[str, dict[str, Any] | None] = {s: archive_bounds(layout, s)
                                                    for s in event.successors}
        known = [f["first_open"] for f in firsts.values() if f]
        gap_hours = ((min(known) - old["last_close"]) / 3_600_000
                     if old and known else None)
        rows.append({
            "event_id": event.event_id, "event_type": event.event_type,
            "old_symbol": event.old_symbol, "successor_symbols": "+".join(event.successors),
            "ratio_text": event.ratio_text, "old_units": event.old_units,
            "new_units": "+".join(f"{u:g}" for u in event.new_units),
            "old_last_candle_open": _iso(old["last_open"]) if old else "",
            "old_last_candle_close": _iso(old["last_close"]) if old else "",
            "successor_first_candles": "; ".join(
                f"{s}={_iso(f['first_open'])}" if f else f"{s}=UNKNOWN" for s, f in firsts.items()),
            # gap > 0: old series ended before the successor began (no trading in between);
            # gap < 0: both traded concurrently for that long (an overlap, not an interruption)
            "interruption_hours": "" if gap_hours is None else f"{max(0.0, gap_hours):.2f}",
            "overlap_hours": "" if gap_hours is None else f"{max(0.0, -gap_hours):.2f}",
            "granularity": "1d archive timestamps (first/last candle of the monthly files)",
            "source_url": event.source_url, "evidence_status": evidence_status(fetched, event.source_url),
            "series_stitched": "false", "usage_rule": USAGE_RULE,
        })
    return rows


def corporate_csv(rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CORPORATE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


CANDIDATE_COLUMNS = ("old_symbol", "new_symbol", "old_last_candle_close", "new_first_candle_open",
                     "gap_days", "known_event", "note")


def candidates(
    bounds: dict[str, tuple[int, int]], ended: set[str]
) -> list[dict[str, Any]]:
    """Ended series paired with a new symbol whose first candle is within 14 days of the old
    series' last candle. Informational only: nothing is linked or stitched."""
    known = {(e.old_symbol, s) for e in EVENTS for s in e.successors}
    out: list[dict[str, Any]] = []
    window = CANDIDATE_WINDOW_DAYS * DAY_MS
    for old in sorted(ended):
        if old not in bounds:
            continue
        old_first, old_last_close = bounds[old]
        for new in sorted(bounds):
            if new == old:
                continue
            new_first, _ = bounds[new]
            if new_first <= old_first:
                continue  # the new symbol must appear after the old series began
            delta = new_first - old_last_close
            if abs(delta) <= window:
                out.append({
                    "old_symbol": old, "new_symbol": new,
                    "old_last_candle_close": _iso(old_last_close),
                    "new_first_candle_open": _iso(new_first),
                    "gap_days": f"{delta / DAY_MS:.2f}",
                    "known_event": str((old, new) in known).lower(),
                    "note": "coincidence of dates only; review list, never an automatic link",
                })
    return out


def candidates_csv(rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CANDIDATE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def evidence_json(fetched: list[dict[str, Any]]) -> bytes:
    return (json.dumps(fetched, indent=2, sort_keys=True) + "\n").encode("utf-8")
