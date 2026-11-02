"""Lifecycle events table, seeded only from P2-verified events.

Series stay separate: a migration (RNDR -> RENDER, FRONT -> SLF) is two rows linked by
predecessor/successor fields, never a stitched price series.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from .archive import split_symbol
from .timestamps import INTERVAL_MS, ArchiveError

EVIDENCE_QUALITIES = ("VERIFIED_BY_ANNOUNCEMENT", "VERIFIED_BY_ARCHIVE", "ARCHIVE_ABSENCE_ONLY")
HOUR_MS = INTERVAL_MS["1h"]

LIFECYCLE_COLUMNS = (
    "canonical_asset_id", "exchange_symbol", "base_asset", "quote_asset", "valid_from", "valid_to",
    "event_type", "predecessor_symbol", "successor_symbol", "conversion_ratio", "source_url",
    "publication_time_utc", "effective_time_utc", "confidence", "observed_first_candle",
    "observed_first_scope", "observed_last_candle", "observed_last_scope", "evidence_quality",
    "archive_verified", "open_time_delta_hours", "missing_bar_count",
    "announced_interruption_hours", "terminal_partial_1d_candle", "note",
)


def lifecycle_gap(
    *,
    predecessor_last_open: datetime,
    successor_first_open: datetime,
    announced_stop: datetime,
    announced_start: datetime,
    interval: str = "1h",
) -> dict[str, int]:
    """Calculate unambiguous migration gap fields from timezone-aware UTC times."""
    if interval not in INTERVAL_MS:
        raise ArchiveError(f"unsupported interval: {interval}")
    values = (predecessor_last_open, successor_first_open, announced_stop, announced_start)
    if any(value.tzinfo is None or value.utcoffset() is None for value in values):
        raise ArchiveError("lifecycle timestamps must be timezone-aware")
    step_seconds = INTERVAL_MS[interval] // 1000
    open_delta_seconds = int((successor_first_open - predecessor_last_open).total_seconds())
    interruption_seconds = int((announced_start - announced_stop).total_seconds())
    if open_delta_seconds < 0 or interruption_seconds < 0:
        raise ArchiveError("lifecycle timestamps are not ordered")
    if open_delta_seconds % step_seconds or interruption_seconds % step_seconds:
        raise ArchiveError("lifecycle timestamps are not aligned to the interval")
    return {
        "open_time_delta_hours": open_delta_seconds // 3600,
        "missing_bar_count": max(0, open_delta_seconds // step_seconds - 1),
        "announced_interruption_hours": interruption_seconds // 3600,
    }


def utc(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(UTC)


def iso_ms(open_ms: int | None) -> str:
    if open_ms is None:
        return ""
    return datetime.fromtimestamp(open_ms / 1000, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# Announcement facts exactly as recorded in docs/research/P2_HISTORICAL_DATA_FEASIBILITY.md.
# Publication times are those printed by Binance and treated as UTC by P2.
@dataclass(frozen=True)
class SeedEvent:
    symbol: str
    event_type: str
    asset_id: str
    publication: str
    effective: str
    source_url: str
    predecessor: str = ""
    successor: str = ""
    ratio: float | None = None
    note: str = ""


_ANN = "https://www.binance.com/en/support/announcement/detail/"
SEED_EVENTS: tuple[SeedEvent, ...] = (
    SeedEvent("AMBUSDT", "FULL_SPOT_DELISTING", "AMB", "2025-02-17T07:00:00+00:00",
              "2025-02-24T03:00:00+00:00", _ANN + "f3cc64a8758d4bb394e0830e5b31da97",
              note="all AMB Spot pairs cease trading"),
    SeedEvent("ALPACAUSDT", "FULL_SPOT_DELISTING", "ALPACA", "2025-04-24T04:00:00+00:00",
              "2025-05-02T03:00:00+00:00", _ANN + "0274f9d47da1437990bc13eb17b0ec99",
              note="all ALPACA Spot pairs cease trading"),
    SeedEvent("RNDRUSDT", "MIGRATION_PREDECESSOR", "RENDER", "2024-07-10T06:30:00+00:00",
              "2024-07-22T03:00:00+00:00", _ANN + "d1f2ae8d99b24439a7a900caa9bb6b3b",
              successor="RENDERUSDT", ratio=1.0, note="RNDR to RENDER token migration"),
    SeedEvent("RENDERUSDT", "MIGRATION_SUCCESSOR", "RENDER", "2024-07-26T09:00:00+00:00",
              "2024-07-26T08:00:00+00:00", _ANN + "7aa2bb48ab194bb9aebbc3f72b5819ed",
              predecessor="RNDRUSDT", ratio=1.0, note="completion announcement; separate series"),
    SeedEvent("FRONTUSDT", "MIGRATION_PREDECESSOR", "SLF", "2024-08-19T11:00:00+00:00",
              "2024-08-27T03:00:00+00:00", _ANN + "3ab5488a00e04d4fb338c77ea28326a8",
              successor="SLFUSDT", ratio=1.0, note="FRONT to SLF token migration"),
    SeedEvent("SLFUSDT", "MIGRATION_SUCCESSOR", "SLF", "2024-08-30T10:00:00+00:00",
              "2024-08-30T08:00:00+00:00", _ANN + "65f69bc68ca64182b6df3d958f14f38e",
              predecessor="FRONTUSDT", ratio=1.0, note="completion announcement; separate series"),
)

# (predecessor, successor) -> announced stop/start, per the P2 report.
MIGRATIONS = {
    ("RNDRUSDT", "RENDERUSDT"): ("2024-07-22T03:00:00+00:00", "2024-07-26T08:00:00+00:00"),
    ("FRONTUSDT", "SLFUSDT"): ("2024-08-27T03:00:00+00:00", "2024-08-30T08:00:00+00:00"),
}
P2_GAP_FIELDS = {
    ("RNDRUSDT", "RENDERUSDT"): {
        "open_time_delta_hours": 102, "missing_bar_count": 101, "announced_interruption_hours": 101,
    },
    ("FRONTUSDT", "SLFUSDT"): {
        "open_time_delta_hours": 78, "missing_bar_count": 77, "announced_interruption_hours": 77,
    },
}


TERMINAL_EVENT_TYPES = ("FULL_SPOT_DELISTING", "MIGRATION_PREDECESSOR")


def _matching_event(symbol: str, close_ms: int) -> SeedEvent | None:
    for event in SEED_EVENTS:
        if event.symbol == symbol and event.event_type in TERMINAL_EVENT_TYPES and (
                int(utc(event.effective).timestamp() * 1000) == close_ms + 1):
            return event
    return None


def terminal_event_status(symbol: str, close_ms: int) -> str:
    """VERIFIED_BY_ANNOUNCEMENT iff a lifecycle entry's effective time equals close_time + 1.

    Data validity is proven elsewhere (hourly reconciliation); this field only explains the
    event. UNVERIFIED_TERMINAL is never proof of delisting and never quarantines data.
    """
    return "VERIFIED_BY_ANNOUNCEMENT" if _matching_event(symbol, close_ms) else "UNVERIFIED_TERMINAL"


def terminal_info_available_from_ms(symbol: str, close_ms: int) -> int:
    """Earliest instant at which "this symbol ends" may influence any rule: the announcement's
    publication time, or the terminal candle itself when no announcement is known."""
    event = _matching_event(symbol, close_ms)
    return int(utc(event.publication).timestamp() * 1000) if event else close_ms


def migration_gaps(first_last: dict[str, tuple[int, int]]) -> dict[tuple[str, str], dict[str, int]]:
    """Gap fields computed from observed candles (first, last open ms per symbol)."""
    result: dict[tuple[str, str], dict[str, int]] = {}
    for (pred, succ), (stop, start) in MIGRATIONS.items():
        if pred not in first_last or succ not in first_last:
            continue
        result[(pred, succ)] = lifecycle_gap(
            predecessor_last_open=datetime.fromtimestamp(first_last[pred][1] / 1000, tz=UTC),
            successor_first_open=datetime.fromtimestamp(first_last[succ][0] / 1000, tz=UTC),
            announced_stop=utc(stop),
            announced_start=utc(start),
        )
    return result


def build_lifecycle_rows(
    observed: dict[str, tuple[int, int]],
    scopes: dict[str, tuple[str, str]],
    head_observations: dict[str, int],
    partial_terminal: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Lifecycle rows. ``observed`` maps symbol -> (first_open_ms, last_open_ms) of 1h bars;
    ``scopes`` maps symbol -> (first_scope, last_scope); ``head_observations`` maps
    URL -> HTTP status of HEAD-only probes."""
    gaps = migration_gaps(observed)
    rows: list[dict[str, Any]] = []
    for event in SEED_EVENTS:
        base, quote = split_symbol(event.symbol)
        first, last = observed.get(event.symbol, (None, None))
        first_scope, last_scope = scopes.get(event.symbol, ("UNKNOWN", "UNKNOWN"))
        gap: dict[str, int] = {}
        for pair, fields in gaps.items():
            if event.symbol in pair:
                gap = fields
        is_successor = event.event_type == "MIGRATION_SUCCESSOR"
        rows.append({
            "canonical_asset_id": event.asset_id,
            "exchange_symbol": event.symbol,
            "base_asset": base,
            "quote_asset": quote,
            "valid_from": iso_ms(first),
            "valid_to": "" if is_successor else iso_ms(last),
            "event_type": event.event_type,
            "predecessor_symbol": event.predecessor,
            "successor_symbol": event.successor,
            "conversion_ratio": "" if event.ratio is None else repr(event.ratio),
            "source_url": event.source_url,
            "publication_time_utc": event.publication.replace("+00:00", "Z"),
            "effective_time_utc": event.effective.replace("+00:00", "Z"),
            "confidence": "HIGH",
            "observed_first_candle": iso_ms(first),
            "observed_first_scope": first_scope,
            "observed_last_candle": iso_ms(last),
            "observed_last_scope": last_scope,
            "evidence_quality": "VERIFIED_BY_ANNOUNCEMENT",
            "archive_verified": "true" if first is not None else "false",
            "open_time_delta_hours": gap.get("open_time_delta_hours", ""),
            "missing_bar_count": gap.get("missing_bar_count", ""),
            "announced_interruption_hours": gap.get("announced_interruption_hours", ""),
            "terminal_partial_1d_candle": "true" if event.symbol in (partial_terminal or set())
            else "false",
            "note": event.note,
        })
    for url, status in sorted(head_observations.items()):
        symbol = url.rsplit("/", 1)[-1].split("-")[0]
        base, quote = split_symbol(symbol)
        rows.append({
            "canonical_asset_id": base, "exchange_symbol": symbol, "base_asset": base,
            "quote_asset": quote, "valid_from": "", "valid_to": "",
            "event_type": "ARCHIVE_ABSENCE_OBSERVATION", "predecessor_symbol": "",
            "successor_symbol": "", "conversion_ratio": "", "source_url": url,
            "publication_time_utc": "", "effective_time_utc": "",
            "confidence": "LOW" if status == 404 else "NONE",
            "observed_first_candle": "", "observed_first_scope": "", "observed_last_candle": "",
            "observed_last_scope": "",
            "evidence_quality": "ARCHIVE_ABSENCE_ONLY", "archive_verified": "false",
            "open_time_delta_hours": "", "missing_bar_count": "", "announced_interruption_hours": "",
            "terminal_partial_1d_candle": "",
            "note": f"HEAD status {status}; absence is not proof of delisting",
        })
    return rows
