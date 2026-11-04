"""Exact, event-aware lifecycle operations sourced only from ``lifecycle_v3``."""
from __future__ import annotations

import json
from decimal import Decimal
from datetime import datetime
from pathlib import Path
from typing import Any

from ..history.lifecycle import load_lifecycle
from .ledger import Ledger

VERIFIED_STATUSES = {"VERIFIED_BY_ANNOUNCEMENT", "FETCHED"}


def user_verified_mappings(path: Path = Path("artifacts/p5/user_verified_events_v2.json")) -> set[str]:
    if not path.exists():
        return set()
    data = json.loads(path.read_text("utf-8"))
    return {str(row["mapping_id"]) for row in data.get("events", [])
            if row.get("verified") is True and row.get("mapping_id")}


def can_credit(row: dict[str, Any], user_verified: set[str] | None = None) -> bool:
    return row.get("evidence_status") in VERIFIED_STATUSES or row.get("mapping_id") in (user_verified or set())


def apply_lifecycle_rows(ledger: Ledger, rows: list[dict[str, Any]], source_symbol: str,
                         user_verified: set[str] | None = None) -> dict[str, Decimal]:
    """Apply a credited event's mappings, preserving each source's independent entitlement."""
    selected = [r for r in rows if r["source_symbol"] == source_symbol and can_credit(r, user_verified)
                and r.get("successor_symbol") and r.get("ratio")]
    if not selected:
        return {}
    event_types = {r["type"] for r in selected}
    if len(event_types) != 1:
        raise ValueError(f"mixed lifecycle operations for {source_symbol}: {event_types}")
    event_type = event_types.pop()
    credits = [(str(r["successor_symbol"]), Decimal(str(r["ratio"]))) for r in selected]
    event_id = str(selected[0]["event_id"])
    if event_type == "FORK_DISTRIBUTION":
        return ledger.distribute(source_symbol, credits, event_id)
    if len(credits) != 1:
        raise ValueError(f"{event_type} must have exactly one mapping per source")
    successor, ratio = credits[0]
    old_qty = ledger.held(source_symbol)
    new_qty = ledger.convert_ratio(source_symbol, successor, ratio, event_id)
    return {successor: new_qty} if old_qty else {}


def credited_rows(version: str = "v3", user_verified: set[str] | None = None,
                  hypothetical: bool = False) -> list[dict[str, Any]]:
    rows = load_lifecycle(version)
    return [row for row in rows if row.get("successor_symbol") and row.get("ratio")
            and (hypothetical or can_credit(row, user_verified))]


def asof_lifecycle_mark(row: dict[str, Any], now: str, source_last_price: Decimal) -> dict[str, Any]:
    """Return the lifecycle state without exposing a successor price before it trades."""
    def stamp(value: str) -> datetime | None:
        if not value or value == "UNKNOWN":
            return None
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    instant = stamp(now)
    entitlement = stamp(str(row.get("entitlement_time", "")))
    tradeable = stamp(str(row.get("successor_first_candle", "")))
    if instant is None:
        raise ValueError("as-of time must be a known timestamp")
    if entitlement is None or instant < entitlement:
        return {"state": "SOURCE", "mark": source_last_price, "can_trade": True}
    if tradeable is None or instant < tradeable:
        ratio = Decimal(str(row["ratio"]))
        return {"state": "STALE", "mark": source_last_price * ratio, "can_trade": False}
    return {"state": "TRADEABLE", "mark": None, "can_trade": True}


__all__ = ["load_lifecycle", "can_credit", "apply_lifecycle_rows", "credited_rows",
           "user_verified_mappings", "asof_lifecycle_mark"]
