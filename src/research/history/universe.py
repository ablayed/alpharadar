"""Point-in-time monthly universe membership (``universe_rules_v1``).

Membership for decision month M uses only bars with ``close_time < first instant of M``.
This is a research universe, not Shariah screening: every row carries ``UNSCREENED``.
"""
from __future__ import annotations

import csv
import io
import statistics
from bisect import bisect_left
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from .timestamps import INTERVAL_MS

RULES_VERSION = "universe_rules_v1"
MIN_AGE_DAYS = 90
WINDOW_DAYS = 30
MIN_COMPLETENESS = 0.95
DAY_MS = INTERVAL_MS["1d"]
HOUR_MS = INTERVAL_MS["1h"]
MIN_AGE_MS = MIN_AGE_DAYS * DAY_MS

MEMBERSHIP_COLUMNS = (
    "decision_month", "symbol", "eligible", "reason", "rank", "in_top_n", "listing_age_ms",
    "listing_age_exact", "listing_age_days_display", "age_basis", "completeness_30d",
    "median_quote_volume_30d", "rules_version", "registry_version", "screening", "universe_scope",
)


@dataclass(frozen=True)
class DailyBar:
    open_time_ms: int
    close_time_ms: int
    quote_volume: float
    # Accepted partial terminal candle: never used for completeness, ranking or returns.
    partial: bool = False


@dataclass(frozen=True)
class SymbolInfo:
    symbol: str
    # Earliest month (YYYY-MM) present in the archive catalogue; None when the catalogue is blocked.
    earliest_archive_month: str | None
    # Reason the catalogue rules (exclusion registry) exclude the symbol, or None.
    excluded_reason: str | None = None
    # Open time of the symbol's first 1h candle, when the first-month 1h file is available.
    first_candle_ms: int | None = None


def month_start_ms(month: str) -> int:
    year, mon = (int(part) for part in month.split("-"))
    return int(datetime(year, mon, 1, tzinfo=UTC).timestamp() * 1000)


def next_month(month: str) -> str:
    year, mon = (int(part) for part in month.split("-"))
    return f"{year + 1}-01" if mon == 12 else f"{year}-{mon + 1:02d}"


def decision_months(first: str, last: str) -> list[str]:
    months, current = [], first
    while current <= last:
        months.append(current)
        current = next_month(current)
    return months


def _month_of(open_time_ms: int) -> str:
    return datetime.fromtimestamp(open_time_ms / 1000, tz=UTC).strftime("%Y-%m")


def format_age(age_ms: int) -> str:
    sign = "-" if age_ms < 0 else ""
    days, rest = divmod(abs(age_ms), DAY_MS)
    hours, rest = divmod(rest, HOUR_MS)
    minutes, rest = divmod(rest, 60_000)
    return f"{sign}{days}d{hours:02d}h{minutes:02d}m{rest / 1000:06.3f}s"


def _fmt(value: float | None) -> str:
    return "" if value is None else repr(value)


def compute_membership(
    infos: list[SymbolInfo],
    bars: dict[str, list[DailyBar]],
    months: list[str],
    *,
    top_n: int = 50,
    scope: str = "PILOT_NOT_SURVIVOR_COMPLETE",
    registry_version: str = "",
    availability_lag_ms: int = 0,
    skip_unlisted: bool = False,
) -> list[dict[str, Any]]:
    """Membership per decision month.

    A bar is known at ``close_time + availability_lag_ms`` (availability_v1 uses 15 minutes, the
    latency of a live system polling the public API; the archive's later publication date does
    not delay availability). The trailing window is the 30 daily slots ending at the latest slot
    known at the decision instant. ``skip_unlisted`` emits a row only for symbols whose earliest
    archive month precedes the decision month, so symbols that appear later leave no trace in
    earlier months.
    """
    prepared: dict[str, tuple[list[int], list[int], list[float]]] = {}
    for symbol, series in bars.items():
        clean = sorted((b for b in series if not b.partial), key=lambda b: b.open_time_ms)
        prepared[symbol] = ([b.open_time_ms for b in clean], [b.close_time_ms for b in clean],
                            [b.quote_volume for b in clean])
    ordered_infos = sorted(infos, key=lambda i: i.symbol)
    rows: list[dict[str, Any]] = []
    for month in months:
        decision_ms = month_start_ms(month)
        last_open = (decision_ms - DAY_MS - availability_lag_ms) // DAY_MS * DAY_MS
        window_start, window_end = last_open - (WINDOW_DAYS - 1) * DAY_MS, last_open + DAY_MS
        evaluated: list[dict[str, Any]] = []
        for info in ordered_infos:
            if skip_unlisted and info.earliest_archive_month is not None and (
                    info.earliest_archive_month >= month):
                continue
            opens, closes, volumes = prepared.get(info.symbol, ([], [], []))
            lo, hi = bisect_left(opens, window_start), bisect_left(opens, window_end)
            in_window = hi - lo
            completeness = in_window / WINDOW_DAYS
            median = statistics.median(volumes[lo:hi]) if in_window else None
            age_ms: int | None = None
            basis = "UNKNOWN"
            if info.earliest_archive_month is not None:
                first_month = info.earliest_archive_month
                idx = bisect_left(opens, month_start_ms(first_month))
                first_visible = (idx < len(opens) and _month_of(opens[idx]) == first_month
                                 and closes[idx] + availability_lag_ms < decision_ms)
                if info.first_candle_ms is not None and _month_of(info.first_candle_ms) == first_month:
                    start_ms, basis = info.first_candle_ms, "FIRST_CANDLE_1H"
                elif first_visible:
                    # A 1d bar opens at 00:00 even if trading began later, so only its end is a
                    # safe (youngest-possible) listing instant.
                    start_ms, basis = opens[idx] + DAY_MS, "FIRST_DAILY_BAR_END_LOWER_BOUND"
                else:
                    start_ms, basis = month_start_ms(next_month(first_month)), "MONTH_END_LOWER_BOUND"
                age_ms = decision_ms - start_ms
            if info.excluded_reason == "UNRESOLVED_CLASSIFICATION":
                reason = "UNRESOLVED_CLASSIFICATION"
            elif info.excluded_reason is not None:
                reason = f"EXCLUDED_{info.excluded_reason}"
            elif age_ms is None:
                reason = "LISTING_AGE_UNKNOWN"
            elif age_ms < MIN_AGE_MS:  # exact comparison, never rounded
                reason = "LISTING_AGE_BELOW_90D"
            elif not in_window:
                reason = "NO_DATA_IN_TRAILING_WINDOW"
            elif completeness < MIN_COMPLETENESS:
                reason = "COMPLETENESS_BELOW_95PCT"
            else:
                reason = "ELIGIBLE"
            evaluated.append({
                "decision_month": month, "symbol": info.symbol, "eligible": reason == "ELIGIBLE",
                "reason": reason, "age_ms": age_ms, "age_basis": basis,
                "completeness_30d": completeness, "median": median,
            })
        ranked = sorted((e for e in evaluated if e["eligible"]),
                        key=lambda e: (-e["median"], e["symbol"]))
        ranks = {e["symbol"]: i + 1 for i, e in enumerate(ranked)}
        for entry in evaluated:
            rank = ranks.get(entry["symbol"])
            rows.append({
                "decision_month": entry["decision_month"],
                "symbol": entry["symbol"],
                "eligible": "true" if entry["eligible"] else "false",
                "reason": entry["reason"],
                "rank": "" if rank is None else rank,
                "in_top_n": "true" if rank is not None and rank <= top_n else "false",
                "listing_age_ms": "" if entry["age_ms"] is None else entry["age_ms"],
                "listing_age_exact": "" if entry["age_ms"] is None else format_age(entry["age_ms"]),
                "listing_age_days_display": "" if entry["age_ms"] is None
                else round(entry["age_ms"] / DAY_MS),
                "age_basis": entry["age_basis"],
                "completeness_30d": repr(entry["completeness_30d"]),
                "median_quote_volume_30d": _fmt(entry["median"]),
                "rules_version": RULES_VERSION,
                "registry_version": registry_version,
                "screening": "UNSCREENED",
                "universe_scope": scope,
            })
    return rows


def membership_csv(rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=MEMBERSHIP_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")
