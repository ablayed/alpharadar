"""split_protocol_v1: rolling calendar folds with purge, embargo and a protected holdout.

36 months train, 6 months selection, 3 months calibration, 3 months test, advancing one quarter.
All coins of a date stay in the same partition (partitions are date ranges). Within a partition,
rows whose label interval [t, t + 28 d] would reach the end of the partition are purged and an
embargo of 29 days is applied, i.e. the last 29 days of every partition are dropped, so no label
interval crosses a boundary. A protocol too short to purge raises ``ProtocolError``.

Holdout: decisions from 2026-03-01 to 2026-09-30 are HOLDOUT_LOCKED. A fold with any partition
whose label tail would reach the holdout is excluded, never trimmed.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from typing import Any

from ..history.store import canonical_json

TRAIN_MONTHS = 36
SELECTION_MONTHS = 6
CALIBRATION_MONTHS = 3
TEST_MONTHS = 3
STEP_MONTHS = 3
LABEL_TAIL_DAYS = 28
EMBARGO_DAYS = 29
HOLDOUT_START = date(2026, 3, 1)
HOLDOUT_END = date(2026, 9, 30)
PARTITIONS = ("train", "selection", "calibration", "test")


class ProtocolError(ValueError):
    """The split protocol cannot be applied without shortening a purge or an embargo."""


def day_index(d: date) -> int:
    return d.toordinal() - date(1970, 1, 1).toordinal()


def from_index(day: int) -> date:
    return date.fromordinal(day + date(1970, 1, 1).toordinal())


def add_months(d: date, months: int) -> date:
    total = d.year * 12 + (d.month - 1) + months
    return date(total // 12, total % 12 + 1, 1)


@dataclass(frozen=True)
class Partition:
    name: str
    start: int  # first decision day (inclusive)
    end: int    # first day after the partition (exclusive)

    @property
    def kept_end(self) -> int:
        """Exclusive end after purge and embargo: decisions at or after it are dropped."""
        return self.end - EMBARGO_DAYS

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "start": from_index(self.start).isoformat(),
                "end_exclusive": from_index(self.end).isoformat(),
                "kept_end_exclusive": from_index(self.kept_end).isoformat(),
                "kept_days": self.kept_end - self.start}


@dataclass(frozen=True)
class Fold:
    index: int
    partitions: tuple[Partition, ...]

    def part(self, name: str) -> Partition:
        return next(p for p in self.partitions if p.name == name)

    def as_dict(self) -> dict[str, Any]:
        return {"fold": self.index, "partitions": [p.as_dict() for p in self.partitions]}


def purge(days: Any, partition: Partition) -> Any:
    """Boolean mask of the decision days of ``partition`` that survive purge and embargo."""
    return (days >= partition.start) & (days < partition.kept_end)


def validate_protocol() -> None:
    if EMBARGO_DAYS <= LABEL_TAIL_DAYS:
        raise ProtocolError("embargo must exceed the 28-day label tail")
    for name, months in (("train", TRAIN_MONTHS), ("selection", SELECTION_MONTHS),
                         ("calibration", CALIBRATION_MONTHS), ("test", TEST_MONTHS)):
        if months * 28 <= 2 * EMBARGO_DAYS:
            raise ProtocolError(f"{name} partition of {months} months is too short to purge")


def overlaps_holdout(partition: Partition) -> bool:
    """True if the partition, including the 28-day label tail of its last decision, reaches the
    holdout (or lies inside it)."""
    last_label_day = partition.end - 1 + LABEL_TAIL_DAYS
    return last_label_day >= day_index(HOLDOUT_START) and partition.start <= day_index(HOLDOUT_END)


def make_folds(anchor: date, last_data_day: date) -> tuple[list[Fold], list[dict[str, Any]]]:
    """(development folds, folds excluded for the holdout). ``anchor`` is the first partition start."""
    validate_protocol()
    folds: list[Fold] = []
    excluded: list[dict[str, Any]] = []
    k = 0
    while True:
        start = add_months(anchor, k * STEP_MONTHS)
        bounds = [start]
        for months in (TRAIN_MONTHS, SELECTION_MONTHS, CALIBRATION_MONTHS, TEST_MONTHS):
            bounds.append(add_months(bounds[-1], months))
        if bounds[-1] > last_data_day:
            break
        parts = tuple(Partition(n, day_index(a), day_index(b))
                      for n, a, b in zip(PARTITIONS, bounds[:-1], bounds[1:], strict=True))
        for p in parts:
            if p.kept_end <= p.start:
                raise ProtocolError(f"partition {p.name} too short to purge")
        fold = Fold(k, parts)
        hit = [p.name for p in parts if overlaps_holdout(p)]
        if hit:
            excluded.append({**fold.as_dict(), "excluded_for_holdout": True, "overlapping_partitions": hit})
        else:
            folds.append(fold)
        k += 1
    if folds and day_index(HOLDOUT_START) - folds[-1].part("test").end < EMBARGO_DAYS:
        raise ProtocolError("the last development test quarter must end 29 days before the holdout")
    return folds, excluded


def manifest(folds: list[Fold], excluded: list[dict[str, Any]], anchor: date) -> dict[str, Any]:
    body = {
        "protocol": "split_protocol_v1", "anchor": anchor.isoformat(),
        "windows_months": {"train": TRAIN_MONTHS, "selection": SELECTION_MONTHS,
                           "calibration": CALIBRATION_MONTHS, "test": TEST_MONTHS,
                           "step": STEP_MONTHS},
        "label_tail_days": LABEL_TAIL_DAYS, "embargo_days": EMBARGO_DAYS,
        "rule": "the last 29 days of every partition are dropped (purge of the 28-day label tail "
                "plus embargo); all coins of a date share a partition",
        "holdout": {"start": HOLDOUT_START.isoformat(), "end": HOLDOUT_END.isoformat(),
                    "status": "HOLDOUT_LOCKED"},
        "folds": [f.as_dict() for f in folds], "folds_excluded_for_holdout": excluded,
    }
    return {**body, "folds_sha256": hashlib.sha256(canonical_json(body)).hexdigest()}
