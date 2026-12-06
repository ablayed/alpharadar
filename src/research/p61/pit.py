"""Versioned, point-in-time synthetic observations and variance baselines."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Iterable

ZERO = Decimal("0")
ONE = Decimal("1")


def utc(value: datetime) -> None:
    if not isinstance(value, datetime) or value.utcoffset() != timedelta(0):
        raise ValueError("timestamp must be aware UTC")


def number(value: Decimal, *, positive: bool = False) -> None:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError("expected finite Decimal")
    if positive and value <= ZERO:
        raise ValueError("expected positive amount")


@dataclass(frozen=True, slots=True)
class Observation:
    closed_at: datetime
    available_at: datetime
    version: int
    value: Decimal

    def __post_init__(self) -> None:
        utc(self.closed_at)
        utc(self.available_at)
        number(self.value)
        if self.available_at < self.closed_at:
            raise ValueError("observation available before its close")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("version must be a positive integer")


def snapshot(rows: Iterable[Observation], as_of: datetime) -> tuple[Observation, ...]:
    """Select highest visible version of each close; reject visible equivocation."""
    utc(as_of)
    seen: dict[tuple[datetime, int], Observation] = {}
    selected: dict[datetime, Observation] = {}
    for row in rows:
        if row.closed_at > as_of or row.available_at > as_of:
            continue
        key = (row.closed_at, row.version)
        previous = seen.setdefault(key, row)
        if previous != row:
            raise ValueError("conflicting visible observation version")
        current = selected.get(row.closed_at)
        if current is None or row.version > current.version:
            selected[row.closed_at] = row
    return tuple(selected[k] for k in sorted(selected))


@dataclass(frozen=True, slots=True)
class Forecast:
    constant: Decimal
    persistence: Decimal
    ewma: Decimal


@dataclass(frozen=True, slots=True)
class Baselines:
    calibration_as_of: datetime
    calibration_size: int
    decay: Decimal

    def __post_init__(self) -> None:
        utc(self.calibration_as_of)
        number(self.decay)
        if type(self.calibration_size) is not int or self.calibration_size < 2:
            raise ValueError("need at least two calibration observations")
        if not ZERO < self.decay < ONE:
            raise ValueError("decay must lie between zero and one")

    def forecast(self, observations: Iterable[Observation], as_of: datetime) -> Forecast | None:
        from decimal import Context, localcontext

        utc(as_of)
        if as_of < self.calibration_as_of:
            return None
        rows = tuple(observations)
        prefix = snapshot(rows, self.calibration_as_of)
        if len(prefix) < self.calibration_size:
            return None
        seed_rows = prefix[:self.calibration_size]
        last_seed = seed_rows[-1].closed_at
        visible = snapshot(rows, as_of)
        with localcontext(Context(prec=34)):
            squared = [row.value * row.value for row in seed_rows]
            constant = sum(squared, ZERO) / Decimal(len(squared))
            ewma = constant
            for row in visible:
                if row.closed_at > last_seed:
                    ewma = self.decay * ewma + (ONE - self.decay) * row.value * row.value
            last = visible[-1].value
            return Forecast(constant, last * last, ewma)
