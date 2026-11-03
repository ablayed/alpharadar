"""Gap-aware marks, fills, stops, label endpoints and returns (P4 data contract, P3b-3).

Hours missing from the canonical table are gaps. Four modes, never mixed:

* **as-of state at t** (anything a decision could see): the last observed price at or before t,
  marked STALE with its age while inside a gap. Never the reopening price: that is future
  information at t.
* **retrospective result**: the realised outcome, including the first trade after the reopening.
* **order simulation**: no fill during a gap.
* **stops/exits triggered during a gap**: executed at the first available trade after the reopening,
  never at the trigger price.

A return spanning a gap is a ``gap_return`` (stored with its duration), never an ordinary 1-hour
return, and is excluded from contiguous-hour volatility.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

HOUR_MS = 3_600_000
DEFAULT_CENSOR_GAP_HOURS = 24


def _bars(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: r["open_time_utc"])


def _locate(bars: list[dict[str, Any]], t_ms: int) -> tuple[int | None, bool]:
    """(index of the last bar closed at or before t, whether t lies inside a bar)."""
    last: int | None = None
    for i, bar in enumerate(bars):
        if bar["open_time_utc"] <= t_ms <= bar["close_time_utc"]:
            return (i - 1 if i else None), True
        if bar["close_time_utc"] <= t_ms:
            last = i
        else:
            break
    return last, False


def in_gap(rows: list[dict[str, Any]], t_ms: int) -> bool:
    """True if no canonical bar covers t and t lies after the first bar (a halt, outage or end)."""
    bars = _bars(rows)
    if not bars or t_ms < bars[0]["open_time_utc"]:
        return False
    last, inside = _locate(bars, t_ms)
    return not inside and last is not None


def as_of_mark(rows: list[dict[str, Any]], t_ms: int) -> dict[str, Any] | None:
    """Last observed price at or before t. STALE (with its age) while t is inside a gap."""
    bars = _bars(rows)
    last, inside = _locate(bars, t_ms)
    if last is None:
        return None
    bar = bars[last]
    stale = (not inside) and in_gap(rows, t_ms)
    return {"price": bar["close"], "as_of_close_time": bar["close_time_utc"],
            "status": "STALE" if stale else "FRESH",
            "age_hours": (t_ms - bar["close_time_utc"]) / HOUR_MS}


def _first_after(bars: list[dict[str, Any]], t_ms: int) -> dict[str, Any] | None:
    for bar in bars:
        if bar["open_time_utc"] > t_ms:
            return bar
    return None


def retrospective_mark(rows: list[dict[str, Any]], t_ms: int) -> dict[str, Any] | None:
    """Realised outcome at t. Inside a gap this is the first trade after the reopening, which is
    only observable then (``available_from``); it is never an as-of value."""
    bars = _bars(rows)
    if in_gap(rows, t_ms):
        nxt = _first_after(bars, t_ms)
        if nxt is None:
            return None
        return {"price": nxt["open"], "source": "FIRST_TRADE_AFTER_REOPEN",
                "available_from": nxt["open_time_utc"]}
    mark = as_of_mark(rows, t_ms)
    return None if mark is None else {"price": mark["price"], "source": "LAST_OBSERVED",
                                      "available_from": mark["as_of_close_time"]}


def retrospective_pnl(rows: list[dict[str, Any]], quantity: float, entry_price: float,
                      t_ms: int) -> float | None:
    mark = retrospective_mark(rows, t_ms)
    return None if mark is None else quantity * (mark["price"] - entry_price)


def fill_allowed(rows: list[dict[str, Any]], t_ms: int) -> bool:
    """Order simulation: no fill during a gap."""
    return not in_gap(rows, t_ms)


def stop_exit(rows: list[dict[str, Any]], trigger_time_ms: int, trigger_price: float
              ) -> dict[str, Any] | None:
    """A stop or exit triggered inside a gap executes at the first available trade after the
    reopening, never at the trigger price."""
    if not in_gap(rows, trigger_time_ms):
        return {"price": trigger_price, "time": trigger_time_ms, "source": "TRIGGER"}
    nxt = _first_after(_bars(rows), trigger_time_ms)
    if nxt is None:
        return None
    return {"price": nxt["open"], "time": nxt["open_time_utc"], "source": "FIRST_TRADE_AFTER_REOPEN"}


def label_endpoint(
    rows: list[dict[str, Any]], t_ms: int, horizon_hours: int,
    max_gap_hours: int = DEFAULT_CENSOR_GAP_HOURS,
) -> dict[str, Any]:
    """DEPRECATED for P4: use ``label_endpoint_v2`` (kept unchanged because committed tests use it).

    Endpoint is the close of the last canonical bar at or before t+h. If t+h falls inside a
    gap longer than G hours the label is CENSORED_BY_GAP; an observed endpoint is kept even if the
    path crossed a gap."""
    bars = _bars(rows)
    end = t_ms + horizon_hours * HOUR_MS
    last, inside = _locate(bars, end)
    if last is None:
        return {"status": "NO_DATA", "price": None}
    if not inside and in_gap(rows, end):
        nxt = _first_after(bars, end)
        if nxt is None:
            return {"status": "CENSORED_END_OF_SERIES", "price": None}
        missing = (nxt["open_time_utc"] - bars[last]["open_time_utc"]) // HOUR_MS - 1
        if missing > max_gap_hours:
            return {"status": "CENSORED_BY_GAP", "price": None, "gap_hours": missing}
    path = [b for b in bars if t_ms < b["close_time_utc"] <= bars[last]["close_time_utc"]]
    crossed = any(b2["open_time_utc"] - b1["open_time_utc"] > HOUR_MS
                  for b1, b2 in zip(path, path[1:], strict=False))
    return {"status": "OBSERVED", "price": bars[last]["close"],
            "endpoint_close_time": bars[last]["close_time_utc"], "path_crossed_gap": crossed}


def split_returns(rows: list[dict[str, Any]]) -> tuple[list[float], list[dict[str, Any]]]:
    """(contiguous 1h log returns, gap_returns with durations). Gap returns are never ordinary
    1-hour returns."""
    bars = _bars(rows)
    contiguous: list[float] = []
    gaps: list[dict[str, Any]] = []
    for a, b in zip(bars, bars[1:], strict=False):
        ret = math.log(b["close"] / a["close"])
        step = b["open_time_utc"] - a["open_time_utc"]
        if step == HOUR_MS:
            contiguous.append(ret)
        else:
            gaps.append({"start_close_time": a["close_time_utc"], "end_close_time": b["close_time_utc"],
                         "duration_hours": step / HOUR_MS - 1, "log_return": ret})
    return contiguous, gaps


def contiguous_volatility(rows: list[dict[str, Any]]) -> float | None:
    """Root-mean-square of contiguous 1h log returns only (gap returns excluded)."""
    contiguous, _ = split_returns(rows)
    if not contiguous:
        return None
    return math.sqrt(sum(r * r for r in contiguous) / len(contiguous))


def position_outcome(
    rows: list[dict[str, Any]], entry_ms: int, entry_price: float, quantity: float,
    horizon_hours: int, max_gap_hours: int = DEFAULT_CENSOR_GAP_HOURS,
) -> dict[str, Any]:
    """Portfolio view of a position. Label censoring applies to forecast evaluation only: the
    position is never closed by a fill inside a gap or a rejected row and never disappears. Its
    retrospective result is the first observed trade after the gap, or, with no later observation,
    a terminal scenario the simulation must declare (``TERMINAL_SCENARIO_REQUIRED``)."""
    end = entry_ms + horizon_hours * HOUR_MS
    label = label_endpoint(rows, entry_ms, horizon_hours, max_gap_hours)
    mark = retrospective_mark(rows, end)
    held_through_gap = in_gap(rows, end)
    if mark is None:
        return {"label_status": label["status"], "position": "TERMINAL_SCENARIO_REQUIRED",
                "held_through_gap": held_through_gap, "pnl": None, "fill_in_gap": False}
    return {"label_status": label["status"], "position": "BOOKED", "mark": mark,
            "held_through_gap": held_through_gap, "fill_in_gap": False,
            "pnl": quantity * (mark["price"] - entry_price)}


# ---------------------------------------------------------------------------------------------
# label_endpoint_v2: the single endpoint rule for P4 (decision at D 00:15, availability_v1)
# ---------------------------------------------------------------------------------------------

CENSOR_CODES_V2 = ("", "CENSORED_BY_GAP", "CENSORED_END_OF_SERIES", "IMMATURE", "NO_DATA")


def endpoint_slots_v2(
    hours: Any, close: Any, slot: Any, last_global_hour: int,
    max_gap_hours: int = DEFAULT_CENSOR_GAP_HOURS,
) -> tuple[Any, Any, Any]:
    """Vectorised rule behind ``label_endpoint_v2``. ``hours`` are the sorted hour slots (open
    time // 1h) of one series, ``slot`` the hour slot of the latest bar known at t+h
    (``24*(d+h) - 1``). Returns (end_hour, end_price, censor code index into CENSOR_CODES_V2).

    The decision is at 00:15, so the bar opening at t+h is still in progress and never the
    endpoint. Staleness is counted in whole missing hour slots between the endpoint bar and the
    slot. More than ``max_gap_hours`` -> CENSORED_BY_GAP; no bar at or after the slot ->
    CENSORED_END_OF_SERIES; a slot after the last complete data -> IMMATURE. A censored endpoint
    has no price; nothing is filled.
    """
    n = len(slot)
    if len(hours) == 0:
        return (np.full(n, -1, dtype=np.int64), np.full(n, np.nan),
                np.full(n, CENSOR_CODES_V2.index("NO_DATA"), dtype=np.int8))
    pos = np.searchsorted(hours, slot, side="right") - 1
    has = pos >= 0
    pos_c = np.maximum(pos, 0)
    end_hour = np.where(has, hours[pos_c], -1)
    missing = slot - end_hour
    censor = np.zeros(n, dtype=np.int8)
    censor[~has] = CENSOR_CODES_V2.index("NO_DATA")
    ended = has & (int(hours[-1]) < slot)
    censor[has & ~ended & (missing > max_gap_hours)] = CENSOR_CODES_V2.index("CENSORED_BY_GAP")
    censor[ended] = CENSOR_CODES_V2.index("CENSORED_END_OF_SERIES")
    censor[slot > last_global_hour] = CENSOR_CODES_V2.index("IMMATURE")
    price = np.where(censor == 0, close[pos_c], np.nan)
    return end_hour, price, censor


def label_endpoint_v2(
    hours: Any, close: Any, decision_day: int, horizon_days: int, last_global_hour: int,
    max_gap_hours: int = DEFAULT_CENSOR_GAP_HOURS,
) -> dict[str, Any]:
    """Endpoint of one label: the close of the last canonical bar known at t+h, t = D 00:15."""
    slot = np.array([(decision_day + horizon_days) * 24 - 1], dtype=np.int64)
    end_hour, price, censor = endpoint_slots_v2(np.asarray(hours), np.asarray(close), slot,
                                                last_global_hour, max_gap_hours)
    code = CENSOR_CODES_V2[int(censor[0])]
    return {"status": code or "OBSERVED", "censor": code, "price": None if code else float(price[0]),
            "end_hour": int(end_hour[0]), "missing_hour_slots": int(slot[0] - end_hour[0])}
