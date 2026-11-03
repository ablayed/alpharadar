"""Archive timestamp normalisation, ported from P2 with identical behaviour."""
from __future__ import annotations

from datetime import UTC, datetime

INTERVAL_MS = {"1m": 60_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


class ArchiveError(ValueError):
    """A strict validation failure; official files are never repaired."""


def normalize_timestamp(raw: int, *, interval: str) -> tuple[int, str]:
    """Return UTC milliseconds plus detected archive unit, rejecting ambiguity."""
    if interval not in INTERVAL_MS:
        raise ArchiveError(f"unsupported interval: {interval}")
    # Unix milliseconds for Binance's supported archive era are 13 digits;
    # microseconds are 16 digits.  A fixed epoch window prevents magnitude-only
    # acceptance of arbitrary large integers.
    if 1_500_000_000_000 <= raw <= 2_100_000_000_000:
        milliseconds, unit = raw, "milliseconds"
    elif 1_500_000_000_000_000 <= raw <= 2_100_000_000_000_000:
        if raw % 1000:
            # Microsecond precision is valid, but kline *open* times must land
            # exactly on millisecond boundaries after conversion.
            raise ArchiveError(f"microsecond kline open time is not millisecond-aligned: {raw}")
        milliseconds, unit = raw // 1000, "microseconds"
    else:
        raise ArchiveError(f"ambiguous or out-of-range archive timestamp: {raw}")
    try:
        datetime.fromtimestamp(milliseconds / 1000, tz=UTC)
    except (OverflowError, OSError, ValueError) as exc:
        raise ArchiveError(f"invalid UTC timestamp: {raw}") from exc
    return milliseconds, unit


def normalize_close_timestamp(raw: int, *, interval: str) -> tuple[int, str]:
    """Normalize a kline close time, whose microsecond value ends in 999999."""
    if 1_500_000_000_000 <= raw <= 2_100_000_000_000:
        return raw, "milliseconds"
    if 1_500_000_000_000_000 <= raw <= 2_100_000_000_000_000:
        return raw // 1000, "microseconds"
    raise ArchiveError(f"ambiguous or out-of-range archive timestamp: {raw}")
