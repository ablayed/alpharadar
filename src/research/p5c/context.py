"""Opening context: every path and hook the opening machinery uses (P5C-1c).

The production context is a module constant (``opening.PRODUCTION_CONTEXT``); the production entry
points take no override argument. A different context is accepted only when ``pytest`` is loaded
(``guard.assert_context``), and only the test-marked ``testing_api`` module builds one.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..history.store import Layout

Check = dict[str, Any]          # {"name": str, "status": "PASS" | "FAIL", "detail": str}


@dataclass(frozen=True)
class Context:
    root: Path
    registry: Path
    claim_path: Path
    out_dir: Path
    layout: Layout
    labels_locked: Path
    hourly_manifest: Path
    identity_record: Path
    amendment_path: Path
    environment_check: Callable[[dict[str, Any]], None]
    readiness: Callable[[Context], list[Check]] | None
    spec_path: Path | None = None            # None: resolved from the authoritative registered freeze
    manifest_path: Path | None = None        # None: resolved from the authoritative registered freeze
    enforce_repo_cwd: bool = True
