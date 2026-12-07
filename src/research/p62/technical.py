"""Offline, causal candle resampling and descriptive technical evidence."""
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import fsum, isfinite

from . import ta_indicators, ta_structure
from .market import Candle

_TIMEFRAMES = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}
CALENDAR = ("1w", "1mo")
TIMEFRAMES = (*_TIMEFRAMES, *CALENDAR)
MAX_BARS = 120


@dataclass(frozen=True, slots=True)
class Aggregate:
    closed_at: datetime
    available_at: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


def _utc(t):
    if not isinstance(t, datetime) or t.utcoffset() != timedelta(0):
        raise ValueError("as_of must be aware UTC")


def _floor(t, label):
    day = t.replace(hour=0, minute=0, second=0, microsecond=0)
    if label == "1mo":
        return day.replace(day=1)
    if label == "1w":
        return day - timedelta(days=day.weekday())
    step = _TIMEFRAMES[label]
    return day + timedelta(minutes=((t.hour * 60 + t.minute) // step) * step)


def _prior(t, label):
    if label == "1mo":
        return (t - timedelta(days=1)).replace(day=1)
    return t - timedelta(minutes=10080 if label == "1w" else _TIMEFRAMES[label])


def _visible(rows, symbol, cutoff, minutes):
    slots = {}
    for row in rows:
        if not isinstance(row, Candle):
            return {}, "invalid-injected-candle"
        if row.available_at > cutoff or row.event_at > cutoff:
            continue
        if row.symbol != symbol:
            return {}, "mixed-symbols"
        if (row.event_at.hour * 60 + row.event_at.minute) % minutes:
            return {}, "source-close-misaligned"
        if row.event_at in slots:
            return {}, "duplicate-source-close"
        slots[row.event_at] = row
    return slots, None


def _bucket(slots, *, start, end, step):
    t = start + step
    values = []
    while t <= end:
        row = slots.get(t)
        if row is None:
            return None, "gap-or-delayed-source-close"
        if any(x is None for x in (row.open, row.high, row.low, row.base_volume)):
            return None, "incomplete-ohlcv"
        seq = tuple(map(float, (row.open, row.high, row.low, row.close, row.base_volume)))
        if not all(isfinite(x) for x in seq) or min(seq[:4]) <= 0 or seq[4] < 0:
            return None, "invalid-ohlcv"
        values.append((row.available_at, seq))
        t += step
    try:
        volume = fsum(row[4] for _, row in values)
    except OverflowError:
        return None, "invalid-volume-sum"
    return Aggregate(
        end, max(available for available, _ in values), values[0][1][0],
        max(row[1] for _, row in values), min(row[2] for _, row in values),
        values[-1][1][3], volume,
    ), None


def _evidence(latest, indicators, structure):
    # One descriptor per family. Co-derived price oscillators are not separate votes.
    frames = {}
    avg = indicators.get("ema_20")
    if avg is not None:
        frames["trend"] = (
            "close-above-ema20" if latest.close > avg else
            "close-below-ema20" if latest.close < avg else "close-at-ema20"
        )
    rsi = indicators.get("rsi_14")
    if rsi is not None:
        frames["momentum"] = (
            "rsi-above-center" if rsi > 50 else "rsi-below-center" if rsi < 50 else "rsi-centered"
        )
    vol = indicators.get("volume_ratio_20")
    if vol is not None:
        frames["volume"] = (
            "above-reference-volume" if vol > 1 else
            "below-reference-volume" if vol < 1 else "at-reference-volume"
        )
    if structure.get("breakout") in ("up", "down"):
        frames["structure"] = f"prior-range-breakout-{structure['breakout']}"
    conflicts = ()
    if frames.get("trend") == "close-above-ema20" and frames.get("momentum") == "rsi-below-center":
        conflicts = ("trend-and-momentum-disagree",)
    if frames.get("trend") == "close-below-ema20" and frames.get("momentum") == "rsi-above-center":
        conflicts = ("trend-and-momentum-disagree",)
    return frames, conflicts


def technical_snapshot(rows, symbol, as_of, *, base_minutes=60, timeframes=TIMEFRAMES):
    """Only caller-injected bars; UTC ISO weeks and calendar months, open-left buckets."""
    _utc(as_of)
    as_of = as_of.astimezone(UTC)
    if type(base_minutes) is not int or base_minutes not in (5, 15, 60):
        raise ValueError("source interval must be 5, 15, or 60 minutes")
    labels = tuple(timeframes)
    if len(set(labels)) != len(labels) or any(name not in TIMEFRAMES for name in labels):
        raise ValueError("unsupported or repeated timeframe")
    slots, error = _visible(rows, symbol, as_of, base_minutes)
    step = timedelta(minutes=base_minutes)
    result = {}
    for label in labels:
        if label in _TIMEFRAMES and _TIMEFRAMES[label] < base_minutes:
            result[label] = {"status": "unavailable", "reason": "source-too-coarse"}
            continue
        if error:
            result[label] = {"status": "unavailable", "reason": error}
            continue
        end = _floor(as_of, label)
        aggregates = []
        stop = "rolling-window-limit"
        while len(aggregates) < MAX_BARS:
            start = _prior(end, label)
            item, reason = _bucket(slots, start=start, end=end, step=step)
            if reason is not None:
                stop = reason
                break
            aggregates.append(item)
            end = start
        if not aggregates:
            result[label] = {
                "status": "unavailable", "reason": stop,
                "expected_close_at": _floor(as_of, label),
            }
            continue
        aggregates.reverse()
        indicators = ta_indicators.calculate(aggregates)
        structure = ta_structure.calculate(aggregates)
        if any(type(v) is float and not isfinite(v)
               for v in (*indicators.values(), *structure.values())):
            result[label] = {"status": "unavailable", "reason": "indeterminate-number"}
            continue
        clocks = {}
        for key, index in structure.items():
            if key.endswith("_index") and type(index) is int and 0 <= index < len(aggregates):
                anchor = aggregates[index]
                clocks[key.removesuffix("_index") + "_close_at"] = anchor.closed_at
                if key.endswith(("_known_at_index", "_confirmed_at_index")):
                    clocks[key.removesuffix("_index") + "_available_at"] = max(
                        row.available_at for row in aggregates[:index + 1]
                    )
        evidence, conflicts = _evidence(aggregates[-1], indicators, structure)
        result[label] = {
            "status": "descriptive-only", "as_of": as_of,
            "first_close_at": aggregates[0].closed_at,
            "last_close_at": aggregates[-1].closed_at,
            "last_available_at": max(row.available_at for row in aggregates),
            "closed_bars": len(aggregates), "older_history_boundary": stop,
            "indicator_values": indicators, "structure": structure,
            "event_clocks": clocks, "evidence": evidence, "counterevidence": conflicts,
        }
    trends = {name: frame["evidence"]["trend"] for name, frame in result.items()
              if "trend" in frame.get("evidence", {})}
    disagreement = {"close-above-ema20", "close-below-ema20"} <= set(trends.values())
    return {
        "mode": "descriptive-only", "base_minutes": base_minutes, "symbol": symbol,
        "cross_timeframe": {"trend_observations": trends,
                            "counterevidence": ("timeframe-trends-disagree",) if disagreement else ()},
        "as_of": as_of, "timeframes": result,
        "definition_version": "technical-intelligence-v1", "max_seed_bars": MAX_BARS,
        "provenance": "injected source; homogeneous venue and quote required of caller",
        "limits": ("no trade signals or forecasts", "correlated measures are not votes",
                   "a missing value is not a neutral score"),
    }
