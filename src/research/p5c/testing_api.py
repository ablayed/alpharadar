"""TEST-ONLY API: builds non-production opening contexts and drives the launcher with injected I/O.

Importable only while ``pytest`` is loaded. The launcher (``open_holdout``) and the production context
(``opening``) never import this module (enforced by a static test), and ``guard.assert_context``
refuses any non-production context outside the test harness.
"""
from __future__ import annotations

import sys

if "pytest" not in sys.modules:
    raise ImportError("research.p5c.testing_api is test-only")

from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, TextIO  # noqa: E402

from ..history.store import Layout  # noqa: E402
from . import open_holdout as LAUNCHER  # noqa: E402
from .context import Check, Context  # noqa: E402
from .preclaim import run_checks  # noqa: E402


def make_context(root: Path, *, registry: Path, claim_path: Path, out_dir: Path, layout: Layout,
                 labels_locked: Path, hourly_manifest: Path, identity_record: Path, amendment_path: Path,
                 environment_check: Callable[[dict[str, Any]], None] = lambda manifest: None,
                 readiness: Callable[[Context], list[Check]] | None = run_checks,
                 spec_path: Path | None = None, manifest_path: Path | None = None) -> Context:
    return Context(root=root, registry=registry, claim_path=claim_path, out_dir=out_dir, layout=layout,
                   labels_locked=labels_locked, hourly_manifest=hourly_manifest, identity_record=identity_record,
                   amendment_path=amendment_path, environment_check=environment_check, readiness=readiness,
                   spec_path=spec_path, manifest_path=manifest_path, enforce_repo_cwd=False)


def run_launcher(ctx: Context, *, dry_run: bool, input_fn: Callable[[str], str], out: TextIO) -> int:
    return LAUNCHER.execute(ctx, dry_run=dry_run, input_fn=input_fn, out=out)

