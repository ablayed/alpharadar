"""Lifecycle events table, seeded only from P2-verified events.

Series stay separate: a migration (RNDR -> RENDER, FRONT -> SLF) is two rows linked by
predecessor/successor fields, never a stitched price series.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from .archive import split_symbol
from .timestamps import INTERVAL_MS, ArchiveError

LIFECYCLE_V3 = Path("data/research/lifecycle/lifecycle_v3.parquet")
LIFECYCLE_V3_CSV = Path("artifacts/p5/lifecycle_v3.csv")
USER_VERIFIED_V2 = Path("artifacts/p5/user_verified_events_v2.json")
LIFECYCLE_V3_COLUMNS = (
    "event_id", "mapping_id", "type", "source_symbol", "successor_symbol", "ratio",
    "announcement_publication_time", "entitlement_time", "source_last_candle",
    "successor_first_candle", "interruption_or_overlap", "evidence_status", "provenance",
    "urls", "terminal_status", "rounding_rule",
)


def load_lifecycle(version: str) -> list[dict[str, Any]]:
    """Load the single canonical lifecycle table for a requested version."""
    if version != "v3":
        raise ValueError(f"unsupported lifecycle version: {version!r}")
    if not LIFECYCLE_V3.exists():
        raise FileNotFoundError(f"lifecycle {version} has not been built: {LIFECYCLE_V3}")
    return cast(list[dict[str, Any]], pq.read_table(LIFECYCLE_V3).to_pylist())


def _archive_bounds(symbol: str, interval: str = "1h") -> tuple[str, str]:
    """Return archive first/last open timestamps for a symbol, without network access."""
    import glob

    root = Path("data/research/canonical") / f"candles_{interval}_v4" / f"symbol={symbol}"
    paths = sorted(glob.glob(str(root / "year=*" / "month=*" / "part.parquet")))
    if not paths and interval == "1h":
        root = Path("data/research/canonical/candles_1d_archive") / f"symbol={symbol}"
        paths = sorted(glob.glob(str(root / "year=*" / "month=*" / "part.parquet")))
    if not paths:
        return "UNKNOWN", "UNKNOWN"
    table = pq.read_table(paths, columns=["open_time_utc"])
    values = table.column("open_time_utc").to_numpy()
    if not len(values):
        return "UNKNOWN", "UNKNOWN"
    return iso_ms(int(values.min())), iso_ms(int(values.max()))


def _parse_ratio(old_units: str, new_units: str) -> str:
    """Normalize an integer/decimal pair as an exact Decimal string."""
    return format((Decimal(new_units) / Decimal(old_units)).normalize(), "f")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_lifecycle_v3() -> list[dict[str, str]]:
    """Merge frozen lifecycle/corporate-action ledgers with the reviewer-supplied mappings.

    This builder reads only local archives and frozen CSV inputs. It never fetches URLs and never
    assigns reviewer-supplied rows a fetched evidence status.
    """
    rows: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(row: dict[str, str]) -> None:
        if row["mapping_id"] not in seen:
            seen.add(row["mapping_id"])
            rows.append(row)

    p3a = _read_csv(Path("artifacts/p3a/lifecycle_events.csv"))
    for r in p3a:
        typ = r["event_type"]
        if typ in ("MIGRATION_PREDECESSOR", "MIGRATION_SUCCESSOR"):
            continue
        if typ == "ARCHIVE_ABSENCE_OBSERVATION":
            continue
        if typ == "FULL_SPOT_DELISTING":
            mapping = r["exchange_symbol"] + "_DELISTING"
            add(_row(r["canonical_asset_id"], mapping, "DELISTING", r["exchange_symbol"], "",
                     "", r["publication_time_utc"], r["effective_time_utc"],
                     r["observed_last_candle"], "UNKNOWN", "UNKNOWN", r["evidence_quality"],
                     "P3A_LIFECYCLE_EVENTS", r["source_url"], "CONFIRMED_DELISTING"))
    for source, successor, event, status, url, provenance in (
        ("RNDRUSDT", "RENDERUSDT", "RNDR_TO_RENDER", "VERIFIED_BY_ANNOUNCEMENT",
         "https://www.binance.com/en/support/announcement/detail/d1f2ae8d99b24439a7a900caa9bb6b3b",
         "EXTERNALLY_VERIFIED_OFFICIAL_SOURCE"),
        ("FRONTUSDT", "SLFUSDT", "FRONT_TO_SLF", "VERIFIED_BY_ANNOUNCEMENT",
         "https://www.binance.com/en/support/announcement/detail/3ab5488a00e04d4fb338c77ea28326a8",
         "P3A_LIFECYCLE_EVENTS"),
    ):
        old_last = next((r["observed_last_candle"] for r in p3a if r["exchange_symbol"] == source), "UNKNOWN")
        new_first = next((r["observed_first_candle"] for r in p3a
                          if r["exchange_symbol"] == successor), "UNKNOWN")
        publication = next((r["publication_time_utc"] for r in p3a
                            if r["exchange_symbol"] == source), "UNKNOWN")
        add(_row(event, event, "TOKEN_SWAP", source, successor, "1", publication, old_last,
                 old_last, new_first, _interval(old_last, new_first), status, provenance, url))

    p3b = _read_csv(Path("artifacts/p3b2/corporate_actions.csv"))
    p4b = _read_csv(Path("artifacts/p4b/corporate_actions_v2.csv"))
    reviewer_event_ids = {"EOS_TO_A_2025", "MATIC_TO_POL_2024", "FTM_TO_S_2025"}
    combined = {r["event_id"]: r for r in p3b}
    combined.update({r["event_id"]: r for r in p4b})
    for r in combined.values():
        if r["event_id"] in reviewer_event_ids:
            continue
        successors = r["successor_symbols"].split("+")
        source_last = r["old_last_candle_close"] or "UNKNOWN"
        first_map = dict((part.split("=", 1) for part in r["successor_first_candles"].split("; ") if "=" in part))
        for idx, successor in enumerate(successors):
            successor = successor.strip()
            new_first = first_map.get(successor, "UNKNOWN")
            old_units, new_units = r["old_units"], r["new_units"]
            if r["event_type"] == "FORK_DISTRIBUTION":
                ratio = "1"
            else:
                ratio = _parse_ratio(old_units, new_units)
            typ = r["event_type"]
            evidence = r["evidence_status"]
            if evidence == "VERIFIED_OFFICIAL":
                evidence = "VERIFIED_BY_ANNOUNCEMENT"
            prov = "EXTERNALLY_VERIFIED_OFFICIAL_SOURCE" if evidence == "URL_SUPPLIED_BY_REVIEWER" else "P4B_ARCHIVE_TABLE"
            add(_row(r["event_id"], f"{r['event_id']}_{successor}", typ, r["old_symbol"], successor,
                     ratio, "UNKNOWN", source_last, source_last, new_first,
                     r["interruption_hours"] + "h interruption; " + r["overlap_hours"] + "h overlap",
                     evidence, prov, r.get("source_urls", r.get("source_url", ""))))

    reviewer = (
        ("EOS_TO_A_2025", "TOKEN_SWAP", "EOSUSDT", "AUSDT", "1", "2025-05-26T02:59:59.999Z",
         "https://www.binance.com/en/support/announcement/detail/f5a19fab8c5d4078a1235a17f542dfc5"),
        ("MATIC_TO_POL_2024", "TOKEN_SWAP", "MATICUSDT", "POLUSDT", "1", "2024-09-10T02:59:59.999Z",
         "https://www.binance.com/en/support/announcement/detail/619c4929fc3f4a0d9df7f9ae1d4519a5"),
        ("FTM_TO_S_2025", "TOKEN_SWAP", "FTMUSDT", "SUSDT", "1", "2025-01-13T02:59:59.999Z",
         "https://www.binance.com/en/support/announcement/detail/30f60a488b224e0b89f24569348da205"),
        ("TOMO_TO_VIC", "TOKEN_SWAP", "TOMOUSDT", "VICUSDT", "1", "UNKNOWN",
         "https://www.binance.com/en/support/announcement/detail/034eee2293964e26b915b1ec5c42972a"),
        ("MC_TO_BEAMX", "REDENOMINATION", "MCUSDT", "BEAMXUSDT", "100", "UNKNOWN",
         "https://www.binance.com/en/support/announcement/detail/c8705b752c7c47fc814a373a0f1856ee"),
        ("ASI_MERGER_2024", "MERGER", "AGIXUSDT", "FETUSDT", "0.433350", "UNKNOWN",
         "https://www.binance.com/en/support/announcement/detail/3dc0eae584cd4accb34cb914dacf670d"),
        ("ASI_MERGER_2024", "MERGER", "OCEANUSDT", "FETUSDT", "0.433226", "UNKNOWN",
         "https://www.binance.com/en/support/announcement/detail/3dc0eae584cd4accb34cb914dacf670d"),
    )
    for event, typ, source, successor, ratio, entitlement, url in reviewer:
        source_first, source_last = _archive_bounds(source)
        successor_first, _ = _archive_bounds(successor)
        if entitlement == "UNKNOWN":
            entitlement = source_last
        add(_row(event, f"{event}_{source}", typ, source, successor, ratio, "UNKNOWN", entitlement,
                 source_last, successor_first, _interval(source_last, successor_first),
                 "PENDING_USER_VERIFICATION", "EXTERNALLY_VERIFIED_OFFICIAL_SOURCE", url))

    # Preserve an archive gap as an interruption of the same series.  FTT resumes in the local
    # archive after a long gap; this is not a delisting and does not create a successor mapping.
    import glob

    ftt_paths = sorted(glob.glob(
        "data/research/canonical/candles_1h_v4/symbol=FTTUSDT/year=*/month=*/part.parquet"))
    if ftt_paths:
        values = pq.read_table(ftt_paths, columns=["open_time_utc"]).column("open_time_utc").to_numpy()
        values.sort()
        gaps = values[1:] - values[:-1]
        if len(gaps):
            gap_i = int(gaps.argmax())
            if gaps[gap_i] > 2 * HOUR_MS:
                left, right = iso_ms(int(values[gap_i])), iso_ms(int(values[gap_i + 1]))
                add(_row("FTT_ARCHIVE_GAP", "FTT_ARCHIVE_GAP", "ARCHIVE_INTERRUPTION", "FTTUSDT",
                         "FTTUSDT", "", "UNKNOWN", left, left, right,
                         _interval(left, right), "ARCHIVE_DERIVED", "LOCAL_ARCHIVE",
                         "", ""))

    rows.sort(key=lambda row: (row["event_id"], row["mapping_id"]))
    return rows


def _row(event: str, mapping: str, typ: str, source: str, successor: str, ratio: str,
         publication: str, entitlement: str, source_last: str, successor_first: str,
         interval: str, evidence: str, provenance: str, urls: str,
         terminal_status: str = "") -> dict[str, str]:
    return {"event_id": event, "mapping_id": mapping, "type": typ, "source_symbol": source,
            "successor_symbol": successor, "ratio": ratio, "announcement_publication_time": publication or "UNKNOWN",
            "entitlement_time": entitlement or "UNKNOWN", "source_last_candle": source_last or "UNKNOWN",
            "successor_first_candle": successor_first or "UNKNOWN", "interruption_or_overlap": interval,
            "evidence_status": evidence, "provenance": provenance, "urls": urls,
            "terminal_status": terminal_status, "rounding_rule": "NONE"}


def _interval(source_last: str, successor_first: str) -> str:
    if source_last in ("", "UNKNOWN") or successor_first in ("", "UNKNOWN"):
        return "UNKNOWN"
    left, right = datetime.fromisoformat(source_last.replace("Z", "+00:00")), datetime.fromisoformat(
        successor_first.replace("Z", "+00:00"))
    hours = (right - left).total_seconds() / 3600
    return f"{abs(hours):g}h {'interruption' if hours > 0 else 'overlap' if hours < 0 else 'touch'}"


def write_lifecycle_v3(rows: list[dict[str, str]]) -> None:
    """Persist the versioned Parquet and review-friendly CSV plus false verification placeholders."""
    LIFECYCLE_V3.parent.mkdir(parents=True, exist_ok=True)
    LIFECYCLE_V3_CSV.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=pa.schema([(name, pa.string()) for name in LIFECYCLE_V3_COLUMNS]))
    pq.write_table(table, LIFECYCLE_V3, compression="zstd")
    with LIFECYCLE_V3_CSV.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=LIFECYCLE_V3_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    existing: dict[str, dict[str, Any]] = {str(x.get("mapping_id")): x for x in
        json.loads(USER_VERIFIED_V2.read_text("utf-8")).get("events", [])} if USER_VERIFIED_V2.exists() else {}
    events = []
    for row in rows:
        if row["provenance"] != "EXTERNALLY_VERIFIED_OFFICIAL_SOURCE":
            continue
        urls = [x.rsplit("=", 1)[-1] for x in row["urls"].split(" | ") if x]
        old = existing.get(row["mapping_id"], {})
        events.append({"event_id": row["event_id"], "mapping_id": row["mapping_id"],
                       "ratio": row["ratio"], "urls": urls,
                       "verified": old.get("verified") is True,
                       **({k: old[k] for k in ("check_date", "verified_ratio", "verified_urls") if k in old})})
    USER_VERIFIED_V2.write_text(json.dumps({"schema": "user_verified_events_v2", "events": events},
                                           indent=2) + "\n", encoding="utf-8", newline="\n")


def terminal_status(*, archived_candle_exists: bool, official_source_url: str | None) -> str:
    """Keep archive termination separate from an officially confirmed delisting."""
    if official_source_url and official_source_url.startswith("https://"):
        return "CONFIRMED_DELISTING"
    if archived_candle_exists:
        return "LAST_ARCHIVED_CANDLE"
    return "UNKNOWN"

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
