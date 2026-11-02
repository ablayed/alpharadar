"""How an accepted PARTIAL_TERMINAL_CANDLE may (and may not) be used (terminal_candle_policy_v1).

| Use                                                       | Policy                        |
|-----------------------------------------------------------|-------------------------------|
| daily features, returns used as training observations     | excluded  -> ``complete_bars``|
| daily completeness, universe ranking, resample cross-check| excluded  -> ``complete_bars``|
| lifecycle ``observed_last_candle`` evidence               | included, flagged             |
| terminal valuation of a position held at cessation        | included  -> last price       |
| simulated exit fills                                      | never without evidence        |

The move from the last complete bar to the terminal price must never be dropped from economic
evaluation: ``terminal_scenarios`` is the pre-declared set P4 has to report.
"""
from __future__ import annotations

from typing import Any

PARTIAL_FLAG = "PARTIAL_TERMINAL_CANDLE"


def is_partial(row: dict[str, Any]) -> bool:
    return PARTIAL_FLAG in str(row["quality_flags"]).split(";")


def complete_bars(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bars usable for features, returns, completeness, ranking and cross-checks."""
    return [r for r in rows if not is_partial(r)]


def last_observed_price(rows: list[dict[str, Any]]) -> float | None:
    """Last observed price, including an accepted partial terminal candle."""
    if not rows:
        return None
    return float(max(rows, key=lambda r: r["open_time_utc"])["close"])


def complete_bar_returns(rows: list[dict[str, Any]]) -> list[tuple[int, float]]:
    """Close-to-close returns over *consecutive complete* bars only (no partial, no gap bridge)."""
    bars = sorted(complete_bars(rows), key=lambda r: r["open_time_utc"])
    out: list[tuple[int, float]] = []
    for prev, cur in zip(bars, bars[1:], strict=False):
        if cur["open_time_utc"] == prev["open_time_utc"] + prev["duration_ms"]:
            out.append((cur["open_time_utc"], cur["close"] / prev["close"] - 1.0))
    return out


def exit_fill_allowed(row: dict[str, Any], *, separate_evidence: bool = False) -> bool:
    """A simulated exit at a partial terminal candle (or after the previous complete bar) is
    never assumed; it needs separate evidence."""
    return separate_evidence or not is_partial(row)


def terminal_scenarios(quantity: float, last_price: float, haircut: float) -> dict[str, float]:
    """The three pre-declared terminal valuations for a position held through cessation."""
    if not 0.0 <= haircut <= 1.0:
        raise ValueError("haircut must be a fraction in [0, 1]")
    return {
        "a_last_observed_price": quantity * last_price,
        "b_last_price_less_haircut": quantity * last_price * (1.0 - haircut),
        "c_zero_unresolved_bound": 0.0,
    }
