"""The production opening context (a module constant). No production entry point takes an override."""
from __future__ import annotations

from pathlib import Path

from ..history.store import Layout
from . import constants as K
from . import guard as G
from .context import Context
from .preclaim import run_checks

PRODUCTION_CONTEXT = Context(
    root=Path("."), registry=K.REGISTRY, claim_path=K.CLAIM_PATH, out_dir=K.HOLDOUT_OUT,
    layout=Layout(Path("data/research")), labels_locked=K.LABELS_LOCKED, hourly_manifest=K.HOURLY_MANIFEST,
    identity_record=K.IDENTITY_RECORD, amendment_path=K.SPEC_AMENDMENT_PATH,
    environment_check=G.default_environment_check, readiness=run_checks)
