"""Descriptive price structure on one validated, closed and available OHLCV prefix."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, SupportsFloat


class PriceBar(Protocol):
    @property
    def open(self) -> SupportsFloat: ...
    @property
    def high(self) -> SupportsFloat: ...
    @property
    def low(self) -> SupportsFloat: ...
    @property
    def close(self) -> SupportsFloat: ...


Readout = dict[str, float | int | str | bool | None]
PIVOT_RADIUS = 2
RANGE_WINDOW = 20
MOMENTUM_LOOKBACK = 5
RETRACEMENTS = (("236", 0.236), ("382", 0.382), ("500", 0.5),
                ("618", 0.618), ("786", 0.786))
EXTENSIONS = (("1272", 1.272), ("1618", 1.618))


@dataclass(frozen=True, slots=True)
class Pivot:
    anchor: int
    known_at: int
    price: float


def _pivots(values: Sequence[float], *, highs: bool) -> list[Pivot]:
    """Strict local extremes; plateaux are not pivots. First usable two closes later."""
    r = PIVOT_RADIUS
    comparison = (lambda price, other: price > other) if highs else (
        lambda price, other: price < other
    )
    return [
        Pivot(i, i + r, values[i])
        for i in range(r, len(values) - r)
        if all(comparison(values[i], values[j])
               for j in range(i - r, i + r + 1) if i != j)
    ]


def _divergence(
    pivots: Sequence[Pivot], close: Sequence[float], *, bullish: bool
) -> tuple[bool | None, int | None]:
    """Compare the most recent two confirmed price swings and momentum at their anchors."""
    if len(pivots) < 2 or pivots[-2].anchor < MOMENTUM_LOOKBACK:
        return None, None
    a, b = pivots[-2:]

    def momentum(i: int) -> float:
        return close[i] / close[i - MOMENTUM_LOOKBACK] - 1.0

    detected = (
        b.price < a.price and momentum(b.anchor) > momentum(a.anchor) if bullish else
        b.price > a.price and momentum(b.anchor) < momentum(a.anchor)
    )
    return detected, b.known_at if detected else None


def _candle_pattern(bars: Sequence[PriceBar]) -> str | None:
    if not bars:
        return None
    b = bars[-1]
    op, close = float(b.open), float(b.close)
    span = float(b.high) - float(b.low)
    if span and abs(close - op) <= 0.1 * span:
        return "doji"
    if len(bars) > 1:
        a = bars[-2]
        po, pc = float(a.open), float(a.close)
        if po > pc and close > op and op <= pc and close >= po and (op < pc or close > po):
            return "bullish_engulfing"
        if po < pc and close < op and op >= pc and close <= po and (op > pc or close < po):
            return "bearish_engulfing"
    return "none"


def _formation(
    highs: Sequence[Pivot], lows: Sequence[Pivot], close: Sequence[float]
) -> tuple[str | None, float | None, int | None, int | None]:
    """Latest fully confirmed double extreme, with a separate neckline-close confirmation."""
    if len(highs) < 2 and len(lows) < 2:
        return None, None, None, None
    candidates: list[tuple[int, int, str, float, bool]] = []
    for main, opposing, name, top in (
        (highs, lows, "double_top", True), (lows, highs, "double_bottom", False)
    ):
        if len(main) < 2:
            continue
        a, b = main[-2:]
        between = [x for x in opposing if a.anchor < x.anchor < b.anchor]
        mean_level = (a.price + b.price) / 2
        if not between or b.anchor - a.anchor > 40 or abs(a.price - b.price) > 0.015 * mean_level:
            continue
        neck = min(between, key=lambda x: x.price) if top else max(
            between, key=lambda x: x.price
        )
        depth = min(a.price, b.price) - neck.price if top else neck.price - max(a.price, b.price)
        if depth >= 0.02 * mean_level:
            candidates.append((b.known_at, b.anchor, name, neck.price, top))
    if not candidates:
        return "none", None, None, None
    if len(candidates) == 2 and candidates[0][:2] == candidates[1][:2]:
        return "ambiguous", None, None, None
    known, _, name, neck_price, top = max(candidates)
    # A boundary observed before second-pivot registration cannot become an earlier signal.
    side = (lambda p: p < neck_price) if top else (lambda p: p > neck_price)
    first = next((i for i in range(known, len(close)) if side(close[i])), None)
    return name, neck_price, known, first


def calculate(bars: Sequence[PriceBar]) -> Readout:
    """Summarise an as-of prefix; indices are zero-based positions in that prefix.

    Pivots describe historical anchor bars, but facts first become available at
    their known-at index. `None` means unavailable, not negative evidence.
    Thresholds are illustrative definitions (not tuned or validated trade rules).
    """
    close = [float(x.close) for x in bars]
    high = [float(x.high) for x in bars]
    low = [float(x.low) for x in bars]
    highs, lows = _pivots(high, highs=True), _pivots(low, highs=False)
    latest_high, latest_low = highs[-1] if highs else None, lows[-1] if lows else None
    result: Readout = {
        "support": latest_low.price if latest_low else None,
        "resistance": latest_high.price if latest_high else None,
        "swing_high": latest_high.price if latest_high else None,
        "swing_high_anchor_index": latest_high.anchor if latest_high else None,
        "swing_high_known_at_index": latest_high.known_at if latest_high else None,
        "swing_low": latest_low.price if latest_low else None,
        "swing_low_anchor_index": latest_low.anchor if latest_low else None,
        "swing_low_known_at_index": latest_low.known_at if latest_low else None,
        "fib_direction": None,
        "fib_start_anchor_index": None,
        "fib_end_anchor_index": None,
        "fib_known_at_index": None,
        "fib_start_price": None,
        "fib_end_price": None,
        "range_prior_high": None,
        "range_prior_low": None,
        "breakout": None,
        "consolidation": None,
        "market_structure": None,
        "candlestick_pattern": _candle_pattern(bars),
    }
    for level, _ in RETRACEMENTS:
        result[f"fib_retracement_{level}"] = None
    for level, _ in EXTENSIONS:
        result[f"fib_extension_{level}"] = None
    if (latest_high and latest_low and latest_high.anchor != latest_low.anchor
            and latest_low.price < latest_high.price):
        start, end = ((latest_low, latest_high) if latest_low.anchor < latest_high.anchor
                      else (latest_high, latest_low))
        result["fib_direction"] = "up" if end.price > start.price else "down"
        result["fib_start_anchor_index"] = start.anchor
        result["fib_end_anchor_index"] = end.anchor
        result["fib_known_at_index"] = end.known_at
        result["fib_start_price"], result["fib_end_price"] = start.price, end.price
        delta = end.price - start.price
        for level, ratio in RETRACEMENTS:
            result[f"fib_retracement_{level}"] = end.price - delta * ratio
        for level, ratio in EXTENSIONS:
            result[f"fib_extension_{level}"] = start.price + delta * ratio
    if len(bars) > RANGE_WINDOW:
        prior_high = max(high[-1 - RANGE_WINDOW:-1])
        prior_low = min(low[-1 - RANGE_WINDOW:-1])
        result["range_prior_high"], result["range_prior_low"] = prior_high, prior_low
        breakout = "up" if close[-1] > prior_high else (
            "down" if close[-1] < prior_low else "inside"
        )
        result["breakout"] = breakout
        result["consolidation"] = (
            breakout == "inside" and (prior_high - prior_low) / prior_low <= 0.04
        )
    if len(highs) >= 2 and len(lows) >= 2:
        ah, bh = highs[-2:]
        al, bl = lows[-2:]
        result["market_structure"] = (
            "higher_highs_higher_lows" if bh.price > ah.price and bl.price > al.price else
            "lower_highs_lower_lows" if bh.price < ah.price and bl.price < al.price else
            "mixed_or_range"
        )
    for name, pivots, is_bullish in (("bullish", lows, True), ("bearish", highs, False)):
        detected, known = _divergence(pivots, close, bullish=is_bullish)
        result[f"{name}_divergence"] = detected
        result[f"{name}_divergence_known_at_index"] = known
    formation, neck, known, confirmed = _formation(highs, lows, close)
    result.update(
        chart_formation=formation, chart_neckline=neck,
        chart_formation_known_at_index=known, chart_formation_confirmed_at_index=confirmed,
    )
    return result
