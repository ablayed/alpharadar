"""Exploratory replay primitives exercised on synthetic bars only.

No data loader or network or paper-production entry point is present. A candle
open is a reference price, not a quote or evidence of an executable fill.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Iterable

HOUR = timedelta(hours=1)
BPS = Decimal(10_000)


def _utc(value: datetime) -> None:
    if value.utcoffset() != timedelta(0):
        raise ValueError("timestamps must be UTC")


@dataclass(frozen=True)
class LabelWindow:
    decision_at: datetime
    available_at: datetime

    def __post_init__(self) -> None:
        _utc(self.decision_at)
        _utc(self.available_at)
        if self.available_at <= self.decision_at:
            raise ValueError("label must become available after its decision")


def chronological_fold(
    rows: Iterable[LabelWindow],
    *,
    train_start: datetime,
    evaluation_start: datetime,
    evaluation_end: datetime,
) -> tuple[tuple[LabelWindow, ...], tuple[LabelWindow, ...]]:
    """Return train/test rows, purging labels touching either boundary."""
    for value in (train_start, evaluation_start, evaluation_end):
        _utc(value)
    if not train_start < evaluation_start < evaluation_end:
        raise ValueError("invalid fold boundaries")
    ordered = tuple(sorted(rows, key=lambda row: row.decision_at))
    train = tuple(
        row for row in ordered
        if train_start <= row.decision_at < evaluation_start
        and row.available_at < evaluation_start
    )
    evaluation = tuple(
        row for row in ordered
        if evaluation_start <= row.decision_at < evaluation_end
        and row.available_at < evaluation_end
    )
    return train, evaluation


@dataclass(frozen=True)
class HourlyOpen:
    """An hourly opening reference; it provides no depth or spread information."""

    opened_at: datetime
    price: Decimal

    def __post_init__(self) -> None:
        _utc(self.opened_at)
        if self.opened_at.minute or self.opened_at.second or self.opened_at.microsecond:
            raise ValueError("open must fall on a UTC hour")
        if not self.price.is_finite() or self.price <= 0:
            raise ValueError("open must be a finite positive price")


@dataclass(frozen=True)
class OneWayCosts:
    fee_bps: Decimal
    spread_and_impact_bps: Decimal

    def __post_init__(self) -> None:
        values = (self.fee_bps, self.spread_and_impact_bps)
        if any(not x.is_finite() or x < 0 for x in values) or sum(values) >= BPS:
            raise ValueError("invalid one-way trading costs")


@dataclass(frozen=True)
class RoundTrip:
    entry_at: datetime
    exit_at: datetime
    gross_pnl: Decimal
    net_pnl: Decimal
    modeled_cost: Decimal


def long_round_trip(
    opens: Iterable[HourlyOpen],
    *,
    decision_at: datetime,
    hold_hours: int,
    evaluation_end: datetime,
    units: Decimal,
    costs: OneWayCosts,
) -> RoundTrip | None:
    """Price one fixed-unit hypothesis, not a portfolio or a depth model.

    The first eligible open is strictly later than the decision, even if the
    signal close and the next open share a timestamp. Abstain when the first
    scheduled open or any intervening/terminal open is absent; never jump gaps.
    """
    _utc(decision_at)
    _utc(evaluation_end)
    if (type(hold_hours) is not int or hold_hours < 1
            or not units.is_finite() or units <= 0 or decision_at >= evaluation_end):
        raise ValueError("invalid hypothetical trade")
    by_time: dict[datetime, Decimal] = {}
    for bar in opens:
        if bar.opened_at in by_time:
            raise ValueError("duplicate hourly open")
        by_time[bar.opened_at] = bar.price
    entry_at = decision_at.replace(minute=0, second=0, microsecond=0) + HOUR
    exit_at = entry_at + hold_hours * HOUR
    if exit_at >= evaluation_end or any(
        entry_at + idx * HOUR not in by_time for idx in range(hold_hours + 1)
    ):
        return None

    entry, exit = by_time[entry_at], by_time[exit_at]
    friction = costs.spread_and_impact_bps / BPS
    fee = costs.fee_bps / BPS
    paid = entry * (1 + friction) * (1 + fee)
    received = exit * (1 - friction) * (1 - fee)
    gross, net = units * (exit - entry), units * (received - paid)
    return RoundTrip(entry_at, exit_at, gross, net, gross - net)
