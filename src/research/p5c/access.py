"""Instrumented, role-aware data-access layer and a process-wide protected-read trap.

Every value read passes ``DataAccess`` (which checks mode, role and date caps before the underlying
loader runs). ``protected_read_trap`` additionally patches the generic file/Parquet entry points so
a protected path passed by accident is refused even if it bypasses ``DataAccess``.
"""
from __future__ import annotations

import builtins
import contextlib
import glob
import pathlib
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ..economics import market as MK
from ..history.archive import CANONICAL_COLUMNS
from ..history.store import DATASET_COLUMNS, Layout, content_hash, read_parquet
from ..targets.labels import table_hash
from . import constants as K


class AccessDenied(PermissionError):
    """A protected value, an out-of-role cap or an unauthorised mode was requested."""


class Mode(str, Enum):
    REHEARSAL = "REHEARSAL"
    HOLDOUT = "HOLDOUT"


_YM = re.compile(r"year=(\d{4})[\\/]+month=(\d{2})")
_ZIP = re.compile(r"-(\d{4})-(\d{2})\.(?:zip|csv)")
_PROTECTED_NAMES = ("holdout_locked",)
_MIXED_NAMES = ("universe_membership",)   # may hold protected-period membership values
HOLDOUT_FIRST_YM = (K.HOLDOUT_START.year, K.HOLDOUT_START.month)
OUTCOME_ONLY_MONTH = (2026, 10)


def classify_path(path: str | Path) -> str:
    """'PROTECTED', 'MIXED_UNKNOWN' (protected-period content cannot be excluded) or 'DEVELOPMENT'."""
    text = str(path).replace("\\", "/")
    if any(name in text for name in _PROTECTED_NAMES):
        return "PROTECTED"
    for rx in (_YM, _ZIP):
        match = rx.search(text)
        if match and (int(match.group(1)), int(match.group(2))) >= HOLDOUT_FIRST_YM:
            return "PROTECTED"
    if any(name in text for name in _MIXED_NAMES):
        return "MIXED_UNKNOWN"
    return "DEVELOPMENT"


@dataclass
class AccessLog:
    entries: list[dict[str, Any]] = field(default_factory=list)

    def add(self, **kw: Any) -> None:
        self.entries.append(kw)

    def protected_reads(self) -> list[dict[str, Any]]:
        return [e for e in self.entries if e.get("classification") != "DEVELOPMENT"]

    def summary(self) -> dict[str, Any]:
        return {"reads": len(self.entries), "protected_value_reads": len(self.protected_reads()),
                "paths": sorted({str(e["path"]) for e in self.entries})}


def cap_slot(role: str) -> int:
    caps = {"HA_FEATURES": K.CAP_HA_FEATURES, "HB_MARKET": K.CAP_HB_MARKET, "HA_OUTCOME": K.CAP_HA_OUTCOME}
    if role not in caps:
        raise AccessDenied(f"unknown read role {role}")
    return K.slot_of(caps[role])


def check_outcome_cap(end_hour: np.ndarray[Any, Any]) -> None:
    """Every outcome endpoint bar must open before 2026-10-14 00:00 UTC (G1)."""
    if len(end_hour) and int(np.max(end_hour)) >= cap_slot("HA_OUTCOME"):
        raise AccessDenied("outcome endpoint beyond the 2026-10-14 tail cap")


class DataAccess:
    def __init__(self, mode: Mode, log: AccessLog | None = None, claim: Any = None,
                 layout: Layout | None = None, labels_locked: Path | None = None) -> None:
        self.mode, self.log, self.claim = mode, log or AccessLog(), claim
        self.layout = layout or Layout(Path("data/research"))
        self.labels_locked = labels_locked or K.LABELS_LOCKED
        if mode is Mode.HOLDOUT and claim is None:
            raise AccessDenied("HOLDOUT mode requires a durable opening claim")

    # ---- path policy -------------------------------------------------------------------
    def check_path(self, path: str | Path, role: str) -> str:
        cls = classify_path(path)
        text = str(path).replace("\\", "/")
        if cls == "DEVELOPMENT":
            return cls
        if self.mode is Mode.REHEARSAL:
            raise AccessDenied(f"REHEARSAL mode refuses {cls} path {text} (role {role})")
        # HOLDOUT: only the locked label file and 2026-03..09 hourly partitions, never October.
        match = _YM.search(text)
        if match and (int(match.group(1)), int(match.group(2))) >= OUTCOME_ONLY_MONTH:
            raise AccessDenied(f"partition {text} is outside every role cap (outcomes come from labels)")
        if cls == "MIXED_UNKNOWN":
            raise AccessDenied(f"{text} is never read by the evaluation engine")
        return cls

    # ---- hourly bars -------------------------------------------------------------------
    def load_market_series(self, symbol: str, role: str, first_slot: int, last_slot: int
                           ) -> MK.MarketSeries | None:
        """Wraps the frozen loader; ``last_slot`` is the last permitted bar-OPEN slot (inclusive)."""
        if role not in ("HB_MARKET", "HA_FEATURES"):
            raise AccessDenied(f"role {role} does not read hourly bars")
        limit = cap_slot(role) - 1
        if self.mode is Mode.REHEARSAL:
            limit = min(limit, K.PROTECTED_FIRST_DAY * 24 - 1)
        if last_slot > limit:
            raise AccessDenied(f"{role}: last bar-open slot {last_slot} exceeds cap {limit} "
                               f"in {self.mode.value} mode")
        root = self.layout.dataset_dir("candles_1h_v4") / f"symbol={symbol}"
        self.log.add(kind="hourly", role=role, symbol=symbol, path=str(root), first_slot=first_slot,
                     last_slot=last_slot, mode=self.mode.value,
                     classification="DEVELOPMENT" if last_slot < K.PROTECTED_FIRST_DAY * 24 else "PROTECTED")
        return MK.load_market_series(self.layout, symbol, last_slot, first_slot)

    # ---- labels ------------------------------------------------------------------------
    def read_labels(self, columns: list[str], horizon: int, first_day: int, last_day: int
                    ) -> dict[str, np.ndarray[Any, Any]]:
        if self.mode is Mode.REHEARSAL:
            path = K.LABELS_DEV
            if last_day + horizon >= K.PROTECTED_FIRST_DAY:
                raise AccessDenied("REHEARSAL: label maturity on or after 2026-03-01 is protected")
        else:
            path = self.labels_locked
            if last_day > K.day_idx(K.HOLDOUT_END) or first_day < K.PROTECTED_FIRST_DAY:
                raise AccessDenied("HOLDOUT labels: decision days must lie in 2026-03-01..2026-09-30")
        cls = self.check_path(path, "HA_POPULATION")
        self.log.add(kind="labels", role="HA_POPULATION", path=str(path), horizon=horizon,
                     first_day=first_day, last_day=last_day, mode=self.mode.value, classification=cls)
        table = pq.read_table(path, columns=columns, filters=[
            ("horizon", "==", horizon), ("day", ">=", first_day), ("day", "<=", last_day)])
        out = {c: table.column(c).to_numpy(zero_copy_only=False) for c in table.column_names}
        if "end_hour" in out and self.mode is Mode.HOLDOUT:
            check_outcome_cap(out["end_hour"])
        return out

    # ---- integrity-only reads (P5C-1c amendment: narrowly scoped G1/G2 exceptions) -------------
    def _require_claimed_holdout(self) -> None:
        if self.mode is not Mode.HOLDOUT or self.claim is None:
            raise AccessDenied("integrity reads exist only after a durable opening claim")

    def integrity_labels_hash(self) -> str:
        """Role HA_IDENTITY: P4a's original ``table_hash`` over the WHOLE locked label file.

        Reads every row and column (including decision days after the window and all horizons) solely
        to reproduce the registered digest. Only the digest leaves this method: no row, count or
        statistic is returned, logged or passed to the evaluator."""
        self._require_claimed_holdout()
        path = self.labels_locked
        cls = classify_path(path)
        if cls != "PROTECTED":
            raise AccessDenied(f"unexpected classification {cls} for the locked label file")
        self.log.add(kind="integrity_labels", role="HA_IDENTITY", path=str(path), mode=self.mode.value,
                     classification=cls)
        table = pq.read_table(path)
        columns = {c: table.column(c).to_numpy(zero_copy_only=False) for c in table.column_names}
        digest = table_hash(columns)
        del columns, table
        return digest

    def integrity_symbol_hash(self, symbol: str) -> str | None:
        """Role BAR_IDENTITY: the registered per-symbol content hash over every partition of the symbol.

        Includes partitions at or after 2026-10-01 because the registered hash covers them; the values
        are digested here and discarded, never passed to features, H_B or any evaluation role."""
        self._require_claimed_holdout()
        root = self.layout.dataset_dir("candles_1h_v4") / f"symbol={symbol}"
        paths = sorted(glob.glob(str(root / "year=*" / "month=*" / "part.parquet")))
        if not paths:
            return None
        classes = {classify_path(p) for p in paths}
        if "MIXED_UNKNOWN" in classes:
            raise AccessDenied(f"{symbol}: partition path is never read by the evaluation engine")
        self.log.add(kind="integrity_bars", role="BAR_IDENTITY", symbol=symbol, path=str(root),
                     n_partitions=len(paths), mode=self.mode.value,
                     classification="PROTECTED" if "PROTECTED" in classes else "DEVELOPMENT")
        rows: list[dict[str, Any]] = []
        for p in paths:
            rows.extend(read_parquet(Path(p)))
        digest = content_hash(rows, DATASET_COLUMNS.get("candles_1h_v4", CANONICAL_COLUMNS))
        del rows
        return digest


# ------------------------------------------------------------------------------------------
@contextlib.contextmanager
def protected_read_trap(mode: Mode, claim: Any = None) -> Iterator[list[str]]:
    """Refuse protected paths at the generic Parquet / file entry points while active."""
    denied: list[str] = []

    def guard(path: Any) -> None:
        try:
            text = str(path)
        except Exception:
            return
        cls = classify_path(text)
        if cls == "DEVELOPMENT":
            return
        if mode is Mode.HOLDOUT and claim is not None and cls == "PROTECTED":
            return
        denied.append(text)
        raise AccessDenied(f"protected path blocked by the read trap: {text}")

    names = ("read_table", "ParquetFile", "read_metadata", "read_schema")
    originals = {n: getattr(pq, n) for n in names}
    orig_open, orig_p_open = builtins.open, pathlib.Path.open
    orig_rb, orig_rt = pathlib.Path.read_bytes, pathlib.Path.read_text

    def wrap(fn: Any) -> Any:
        def inner(path: Any, *a: Any, **k: Any) -> Any:
            guard(path)
            return fn(path, *a, **k)
        return inner

    def p_open(self: pathlib.Path, *a: Any, **k: Any) -> Any:
        guard(self)
        return orig_p_open(self, *a, **k)

    def p_rb(self: pathlib.Path) -> bytes:
        guard(self)
        return orig_rb(self)

    def p_rt(self: pathlib.Path, *a: Any, **k: Any) -> str:
        guard(self)
        return orig_rt(self, *a, **k)

    try:
        for n in names:
            setattr(pq, n, wrap(originals[n]))
        builtins.open = wrap(orig_open)
        pathlib.Path.open = p_open  # type: ignore[method-assign]
        pathlib.Path.read_bytes = p_rb  # type: ignore[method-assign]
        pathlib.Path.read_text = p_rt  # type: ignore[method-assign]
        yield denied
    finally:
        for n in names:
            setattr(pq, n, originals[n])
        builtins.open = orig_open
        pathlib.Path.open = orig_p_open  # type: ignore[method-assign]
        pathlib.Path.read_bytes = orig_rb  # type: ignore[method-assign]
        pathlib.Path.read_text = orig_rt  # type: ignore[method-assign]
