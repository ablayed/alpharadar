"""The protected holdout: decisions from 2026-03-01 to 2026-09-30 (HOLDOUT_LOCKED).

Protected from predictive evaluation and model selection. This does not claim that nobody has seen
any information about 2026: the data work inspected 2026 coverage. Earlier projects also inspected
BTC daily history through 2026-02, so the development folds are not 'unseen'.

The locked file is only readable with ``open_holdout=True`` and a reason; each access is appended
to ``holdout_access_log.jsonl``. Nothing in P4a opens it.
"""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..history.store import canonical_json, write_atomic
from .folds import HOLDOUT_END, HOLDOUT_START, day_index

ACCESS_LOG = Path("artifacts/p4a/holdout_access_log.jsonl")


class HoldoutLocked(PermissionError):
    """The holdout was requested without --open-holdout and a reason."""


def load_locked(
    path: Path, *, open_holdout: bool = False, reason: str = "", log_path: Path = ACCESS_LOG
) -> dict[str, np.ndarray[Any, Any]]:
    if not open_holdout or not reason.strip():
        raise HoldoutLocked("the holdout is locked: pass --open-holdout together with a reason")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"opened_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "path": str(path),
             "reason": reason.strip()}
    with log_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    table = pq.read_table(path)
    return {c: table.column(c).to_numpy(zero_copy_only=False) for c in table.column_names}


def assert_development_only(days: np.ndarray[Any, Any]) -> None:
    """Refuse any decision day that belongs to the holdout (or lies after its start)."""
    if len(days) and int(days.max()) >= day_index(HOLDOUT_START):
        raise HoldoutLocked("decision days at or after the holdout start were supplied")


def access_count(log_path: Path = ACCESS_LOG) -> int:
    if not log_path.exists():
        return 0
    return sum(1 for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip())


def protocol(locked_file_sha256: str, folds_sha256: str) -> dict[str, Any]:
    return {
        "protocol": "holdout_protocol_v1", "status": "HOLDOUT_LOCKED",
        "holdout_decisions": {"start": HOLDOUT_START.isoformat(), "end": HOLDOUT_END.isoformat()},
        "description": "protected from predictive evaluation and model selection",
        "rules": [
            "no partition of any fold, nor any purge or embargo span, touches the holdout",
            "a fold whose last 28-day label tail reaches the holdout is excluded, never trimmed",
            "holdout labels live only in labels_v1_holdout_locked.parquet",
            "the file is readable only with --open-holdout and a reason; every access is logged",
            "holdout labels never appear in summaries, exports, diagnostics or registry metrics"],
        "locked_file": "data/research/labels/labels_v1_holdout_locked.parquet",
        "locked_file_content_sha256": locked_file_sha256, "folds_sha256": folds_sha256,
        "consulted_periods": "earlier projects inspected BTC daily history through 2026-02; the "
                             "data work inspected 2026 coverage; development folds are therefore "
                             "not unseen. The holdout and prospective logging after the freeze "
                             "are the only genuinely unseen evidence."}


def write_protocol(path: Path, locked_file_sha256: str, folds_sha256: str) -> str:
    body = canonical_json(protocol(locked_file_sha256, folds_sha256))
    write_atomic(path, body)
    return hashlib.sha256(body).hexdigest()
