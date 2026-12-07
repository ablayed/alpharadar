"""Read-only, descriptive per-asset composition of injected radar snapshots."""
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Literal

from .intelligence import synthetic_intelligence

_DESCRIPTIVE = "descriptive-only"
_TREND = {"close-above-ema20": "up", "close-below-ema20": "down"}
_MOMENTUM = {"rsi-above-center": "up", "rsi-below-center": "down"}


def _utc(clock):
    return isinstance(clock, datetime) and clock.utcoffset() == timedelta(0)


def _causal(as_of, *clocks):
    return all(_utc(time) for time in clocks) and all(
        left <= right for left, right in zip(clocks, (*clocks[1:], as_of))
    )


@dataclass(frozen=True, slots=True)
class SyntheticCatalyst:
    """Explicit fixture identity; planned event dates are not evidence of occurrence."""

    symbol: str
    event_id: str
    state: Literal["planned", "confirmed"]
    category: str
    event_at: datetime
    first_observed_at: datetime
    available_at: datetime
    risk_note: str

    def __post_init__(self):
        strings = (self.symbol, self.event_id, self.category, self.risk_note)
        if any(not isinstance(item, str) or not item.strip() for item in strings):
            raise ValueError("catalyst identifiers, category and risk note must be non-empty")
        if any(not _utc(clock) for clock in (
            self.event_at, self.first_observed_at, self.available_at,
        )):
            raise ValueError("catalyst timestamps must be aware UTC")
        if self.state not in ("planned", "confirmed"):
            raise ValueError("invalid catalyst state")
        if self.first_observed_at > self.available_at or (
            self.state == "confirmed" and self.event_at > self.first_observed_at
        ):
            raise ValueError("invalid catalyst chronology")


def _unavailable(reason):
    return {"status": "unavailable", "reason": reason}


def _catalysts(rows, symbol, as_of):
    versions = {}
    for item in rows:
        if not isinstance(item, SyntheticCatalyst):
            raise TypeError("only typed synthetic catalysts are supported")
        if item.symbol == symbol and item.available_at <= as_of:
            versions.setdefault(item.event_id, set()).add(item)
    events, conflicts = [], []
    for event_id, entries in sorted(versions.items()):
        categories = {item.category for item in entries}
        if len(categories) > 1 or len({item.event_at for item in entries
                                      if item.state == "confirmed"}) > 1:
            conflicts.append(event_id)
            continue
        # A later schedule update cannot turn a confirmed event back into a plan.
        priority = max((item.state == "confirmed", item.available_at) for item in entries)
        latest = {item for item in entries if (
            item.state == "confirmed", item.available_at
        ) == priority}
        if len(latest) != 1:
            conflicts.append(event_id)
            continue
        event = next(iter(latest))
        events.append({
            **asdict(event),
            "occurrence_known": event.state == "confirmed",
            "schedule_elapsed_unconfirmed": event.state == "planned" and event.event_at <= as_of,
        })
    return {
        "status": "synthetic-descriptive" if events else "unavailable",
        "events": events, "ambiguous_event_ids": conflicts,
        "limit": "Missing fixtures do not show absence of actual catalysts.",
    }


def _zones(structure, clocks, close_at, available_at):
    zones = []
    for field, value in structure.items():
        if field == "support":
            origin = "swing_low_known_at"
        elif field == "resistance":
            origin = "swing_high_known_at"
        elif field.startswith(("fib_retracement_", "fib_extension_")):
            origin = "fib_known_at"
        elif field in ("range_prior_low", "range_prior_high"):
            origin = None
        else:
            continue
        if type(value) not in (float, int) or not isfinite(value) or value <= 0:
            continue
        known = clocks.get(f"{origin}_close_at") if origin else close_at
        visible = clocks.get(f"{origin}_available_at") if origin else available_at
        if not _causal(available_at, known, visible) or known > close_at:
            continue
        zones.append({
            "kind": field, "price": value, "known_at_close": known, "available_at": visible,
            "bars_age_seconds": (close_at - known).total_seconds(),
            "limit": "Historical reference; not independently retested or a trading level.",
        })
    return zones


def _patterns(structure, clocks, close_at, available_at):
    patterns = []
    for name in ("candlestick_pattern", "chart_formation", "bullish_divergence",
                 "bearish_divergence"):
        value = structure.get(name)
        if not value or value == "none":
            continue
        known = close_at if name == "candlestick_pattern" else clocks.get(f"{name}_known_at_close_at")
        visible = (
            available_at if name == "candlestick_pattern" else
            clocks.get(f"{name}_known_at_available_at")
        )
        if not _causal(available_at, known, visible) or known > close_at:
            continue
        item = {"kind": name, "value": value, "known_at_close": known, "available_at": visible}
        if name == "chart_formation":
            confirmation = clocks.get("chart_formation_confirmed_at_close_at")
            disclosed = clocks.get("chart_formation_confirmed_at_available_at")
            if _causal(available_at, known, confirmation, disclosed) and (confirmation <= close_at and visible <= disclosed):
                item.update(confirmation_at_close=confirmation, confirmation_available_at=disclosed)
        patterns.append(item)
    return patterns


def _frame(frame, as_of):
    if frame["status"] != _DESCRIPTIVE:
        return _unavailable(frame["reason"])
    close_at, available = frame["last_close_at"], frame["last_available_at"]
    if frame["as_of"] != as_of or not _causal(as_of, close_at, available):
        return _unavailable("inconsistent-technical-snapshot-clock")
    indicators, structure, evidence = (
        frame["indicator_values"], frame["structure"], frame["evidence"],
    )
    trend = _TREND.get(evidence.get("trend"), evidence.get("trend"))
    momentum = _MOMENTUM.get(evidence.get("momentum"), evidence.get("momentum"))
    width = indicators.get("bb_width_ratio_20")
    clocks = frame["event_clocks"]
    return {
        "status": _DESCRIPTIVE,
        "coverage": {
            "closed_bars": frame["closed_bars"],
            "older_history_boundary": frame["older_history_boundary"],
            "last_close_at": close_at, "last_available_at": available,
            "age_seconds": (as_of - close_at).total_seconds(),
            "indicator_values_missing": tuple(k for k, v in indicators.items() if v is None),
        },
        "families": {
            "trend_and_structure": {
                "direction": trend, "strength_adx_14": indicators.get("adx_14"),
                "market_structure": structure.get("market_structure"),
                "breakout": structure.get("breakout"),
            },
            "momentum": {"direction": momentum, "rsi_14": indicators.get("rsi_14")},
            "volatility_and_compression": {
                "atr_14": indicators.get("atr_14"), "bb_width_to_baseline": width,
                "bands_narrower_than_reference": None if width is None else width < 1,
                "inside_tight_prior_range": structure.get("consolidation"),
            },
            "participation": {
                "volume_condition": evidence.get("volume"),
                "volume_ratio_20": indicators.get("volume_ratio_20"),
            },
        },
        "price_references": _zones(structure, clocks, close_at, available),
        "pattern_occurrences": _patterns(structure, clocks, close_at, available),
        "counterevidence": frame["counterevidence"],
    }


def _market_context(asset, intelligence, as_of):
    book = asset["book"]
    if book["status"] == _DESCRIPTIVE and not _causal(
        as_of, book["event_at"], book["received_at"], book["available_at"]
    ):
        book = _unavailable("inconsistent-book-clock")
    close = intelligence["common_hourly_close"]
    if not _causal(as_of, close):
        return _unavailable("inconsistent-market-window-clock")
    horizons = {label: dict(metrics) for label, metrics in asset["horizons"].items()}
    counterevidence = tuple(asset["counterevidence"])
    if book["status"] == "unavailable":
        for metrics in horizons.values():
            removed = metrics.pop("observed_return_less_hurdle_pct_points", None)
            if removed is not None:
                metrics["observed_return_less_hurdle_pct_points_reason"] = book["reason"]
        counterevidence = tuple(
            item for item in counterevidence
            if not item.endswith(":observed-return-did-not-clear-current-cost-hurdle")
        )
    return {
        "horizons": horizons,
        "common_hourly_close": close,
        "watchlist_regime": intelligence["regime"],
        "instantaneous_cost_reference": book,
        "counterevidence": counterevidence,
        "limit": "A single displayed book is neither a realized cost nor future liquidity.",
    }


def asset_report(intelligence: dict, symbol: str, *,
                 catalysts: tuple[SyntheticCatalyst, ...] = ()) -> dict:
    """Consume a same-cutoff intelligence_report() payload; do not replay rolled-up data.

    Caller is responsible for valid homogeneous venue/quote inputs to the upstream
    radar. Catalysts are synthetic-only and their availability is filtered here.
    """
    as_of = intelligence["as_of"]
    if not _utc(as_of):
        raise ValueError("asset report requires an aware UTC snapshot cutoff")
    asset = intelligence["symbols"].get(symbol)
    if asset is None:
        raise ValueError("symbol absent from injected intelligence")
    technical = intelligence.get("technical", {}).get(symbol)
    frames = {}
    if technical and technical["as_of"] == as_of and technical["symbol"] == symbol:
        frames = {name: _frame(frame, as_of) for name, frame in technical["timeframes"].items()}
    direction_groups = {
        direction: tuple(name for name, frame in frames.items() if (
            frame["status"] == _DESCRIPTIVE and
            frame["families"]["trend_and_structure"]["direction"] == direction
        ))
        for direction in ("up", "down")
    }
    return {
        "version": "asset-report-v1", "mode": _DESCRIPTIVE, "symbol": symbol, "as_of": as_of,
        "technical": {
            "status": _DESCRIPTIVE if any(
                item["status"] == _DESCRIPTIVE for item in frames.values()
            ) else "unavailable",
            "timeframes": frames,
            "aligned_timeframes": {side: group for side, group in direction_groups.items()
                                   if len(group) > 1},
            "direction_conflict": all(direction_groups.values()),
            "direction_groups": direction_groups,
            "limits": (
                "Evidence families and overlapping timeframes are not independent votes.",
                "Levels can be stale; their age is reported without assuming they are active.",
                "Patterns describe historical occurrences, not active setups.",
            ),
        },
        "market_context": _market_context(asset, intelligence, as_of),
        "catalysts": _catalysts(catalysts, symbol, as_of),
        "market_positioning": _unavailable("no-authorised-positioning-input"),
        "forecast": _unavailable("no-validated-forecast"),
        "fundamental_valuation": _unavailable("no-fundamental-valuation-input"),
        "limits": ("Not a forecast, probability, strategy validation or execution instruction.",),
    }


def synthetic_asset_report():
    """Deterministic local fixture; no downloads, quotes, signals or orders."""
    intelligence = synthetic_intelligence(include_weekly=True, include_technical=True)
    now = intelligence["as_of"]
    planned = SyntheticCatalyst(
        "BTCUSDT", "fixture-review", "planned", "regulatory",
        now + timedelta(days=2), now - timedelta(days=1), now - timedelta(days=1),
        "A synthetic scheduled review is not evidence of an outcome.",
    )
    confirmed = SyntheticCatalyst(
        "BTCUSDT", "fixture-disclosure", "confirmed", "institutional",
        now - timedelta(hours=2), now - timedelta(hours=1), now - timedelta(minutes=30),
        "Synthetic disclosure timing does not indicate economic surprise.",
    )
    return asset_report(intelligence, "BTCUSDT", catalysts=(planned, confirmed))
