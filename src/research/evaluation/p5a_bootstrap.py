"""Shared evaluation_v1.1 calendar-position and moving-block bootstrap helpers for P5A."""
from __future__ import annotations

from typing import Any

import numpy as np

from . import metrics as M

BLOCK_DAYS = 28
REPLICATES = 1000
SEED = 20260101


def scored_date_grid(day: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return the P4a reference axis: sorted unique scored dates, before episode filtering."""
    return np.unique(np.asarray(day, dtype=np.int64))


def date_positions(day: np.ndarray[Any, Any], grid: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Map rows to the retained scored-date axis without compacting episode rows."""
    dates = np.asarray(day, dtype=np.int64)
    axis = np.asarray(grid, dtype=np.int64)
    positions = np.searchsorted(axis, dates)
    if np.any(positions >= len(axis)) or not np.array_equal(axis[positions], dates):
        raise ValueError("date grid omits a scored date")
    return positions


def reference_weights(n_dates: int, seed: int = SEED) -> np.ndarray[Any, Any]:
    """Call the frozen evaluation_v1.1 moving-block implementation with P5A settings."""
    if n_dates < 1:
        raise ValueError("bootstrap date axis must contain at least one date")
    return M.block_weights(n_dates, BLOCK_DAYS, REPLICATES, np.random.default_rng(seed))
