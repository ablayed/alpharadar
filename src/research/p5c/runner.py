"""Production runner: gates -> H_A (persist) -> H_B (persist) -> summary (persist) -> registry record.

The numerical functions are exactly those used by the shared evaluator (``evaluate.evaluate_ha``,
``evaluate_hb``, ``overall``); this module only orders them and writes each completed result durably
(temporary file, flush, fsync, atomic replace, LF JSON) before the next stage starts.

Outcome states: ``COMPLETE_TWO_HYPOTHESES``; ``INCOMPLETE_POST_CLAIM`` (at least one hypothesis file was
persisted but the attempt did not finish - never presented as a two-hypothesis confirmation);
``DEFICIENCY_POST_CLAIM`` (nothing persisted); ``RESULTS_PERSISTED_REGISTRY_RECORD_FAILED``.
On any failure (including KeyboardInterrupt) a sanitised ``deficiency_record.json`` is written and a
``HOLDOUT_DEFICIENCY`` row appended. A forced kill or power loss may prevent either write; the durable
claim file remains the final fail-closed evidence. Nothing is ever retried.
"""
from __future__ import annotations

import hashlib
import os
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..p5b import engine as E
from ..p5b import protocol as P
from . import constants as K
from . import evaluate as EV
from . import ha as HA
from .access import AccessDenied, AccessLog, DataAccess, Mode, protected_read_trap
from .context import Context
from .guard import BINARY, OpeningClaim, append_durable
from .integrity import GateFailure, run_gates

COMPLETE = "COMPLETE_TWO_HYPOTHESES"
INCOMPLETE = "INCOMPLETE_POST_CLAIM"
DEFICIENCY = "DEFICIENCY_POST_CLAIM"
REGISTRY_FAILED = "RESULTS_PERSISTED_REGISTRY_RECORD_FAILED"
V = K.FREEZE_VERSION
SAFE_MESSAGE_TYPES = (GateFailure, HA.DataDeficiency, E.IntegrityError, AccessDenied)


@dataclass
class Outcome:
    state: str
    stage: str
    outputs: dict[str, str] = field(default_factory=dict)
    interrupted: bool = False
    deficiency_record: str | None = None
    registry_recorded: bool = False
    detail: str = ""


def write_new_atomic(path: Path, body: bytes) -> str:
    """Write ``body`` to a new file atomically; never overwrites; returns its SHA-256."""
    if path.exists():
        raise FileExistsError(f"{path.name} already exists; results are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | BINARY, 0o644)
    try:
        view = memoryview(body)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    return hashlib.sha256(body).hexdigest()


def _sanitise(exc: BaseException) -> dict[str, Any]:
    frames = [f"{Path(f.filename).name}:{f.name}:{f.lineno}" for f in traceback.extract_tb(exc.__traceback__)]
    message = str(exc)[:2000] if isinstance(exc, SAFE_MESSAGE_TYPES) else f"<redacted: {type(exc).__name__}>"
    return {"exception_class": type(exc).__name__, "message": message, "frames": frames[-12:]}


def _stamp(res: dict[str, Any], win: dict[str, Any]) -> None:
    res["mode"] = Mode.HOLDOUT.value
    res["evidence_label"] = EV.EVIDENCE[Mode.HOLDOUT]
    res["window"] = {k: win[k] for k in ("start", "end")}


def record_failure(ctx: Context, claim: OpeningClaim, stage: str, exc: BaseException,
                    outputs: dict[str, str]) -> Outcome:
    interrupted = isinstance(exc, KeyboardInterrupt)
    persisted_hypotheses = [n for n in outputs if "_HA_" in n or "_HB_" in n]
    state = (REGISTRY_FAILED if stage == "result_record" else INCOMPLETE if persisted_hypotheses else DEFICIENCY)
    now = K.utc_now()
    record: dict[str, Any] = {"version": f"p5c_holdout_deficiency_{V}", "state": state, "stage": stage, "claim_id": claim.claim_id,
              "manifest_sha256": claim.manifest_sha256, "spec_sha256": claim.spec_sha256, "timestamp_utc": now,
              "interrupted": interrupted, "persisted_outputs": dict(sorted(outputs.items())),
              "error": _sanitise(exc), "retry": "NEVER: a durable claim exists; any further opening needs a new decision",
              "note": ("only aggregate gate information is recorded; no protected row or statistic"),
              "gate_failure": ({"stage": exc.stage, "report": exc.report, "completed": exc.completed}
                               if isinstance(exc, GateFailure) else None)}
    outcome = Outcome(state, stage, dict(outputs), interrupted, detail=record["error"]["message"])
    path = ctx.root / ctx.out_dir / "deficiency_record.json"
    try:
        write_new_atomic(path, P.canonical_bytes(record))
        outcome.deficiency_record = str(path)
    except Exception as write_exc:
        outcome.detail += f" | deficiency record not written: {type(write_exc).__name__}"
    try:
        append_durable({"run_id": "p5c2-holdout-deficiency", "status": "HOLDOUT_DEFICIENCY", "track": "P5C",
                        "timestamp_utc": now,
                        "config": {"claim_id": claim.claim_id, "state": state, "stage": stage,
                                   "interrupted": interrupted, "exception_class": type(exc).__name__,
                                   "output_sha256": dict(sorted(outputs.items()))}}, ctx.registry)
        outcome.registry_recorded = True
    except Exception as reg_exc:
        outcome.detail += f" | registry append failed: {type(reg_exc).__name__}"
        try:
            write_new_atomic(ctx.root / ctx.out_dir / "deficiency_registry_append_failed.json",
                             P.canonical_bytes({"claim_id": claim.claim_id, "state": state, "stage": stage,
                                                "registry_error": type(reg_exc).__name__}))
        except Exception:
            pass
    return outcome


def run_and_record(ctx: Context, claim: OpeningClaim) -> Outcome:
    """The single post-claim execution. Returns an ``Outcome``; never raises for run failures."""
    out_dir = ctx.root / ctx.out_dir
    outputs: dict[str, str] = {}
    stage = "setup"
    try:
        log = AccessLog()
        access = DataAccess(Mode.HOLDOUT, log, claim, layout=ctx.layout, labels_locked=ctx.root / ctx.labels_locked)
        win = EV.windows(Mode.HOLDOUT)
        models = HA.FrozenModels(ctx.root)
        with protected_read_trap(Mode.HOLDOUT, claim) as denied:
            stage = "gates"
            gates = run_gates(access, claim, ctx, win)
            name = f"holdout_gates_{V}.json"
            outputs[name] = write_new_atomic(out_dir / name, EV.canonical({**gates, "note": "hashes, booleans "
                                                                                            "and in-window counts only"}))
            stage = "H_A"
            ha = EV.evaluate_ha(access, models, win)
            _stamp(ha, win)
            name = f"holdout_HA_{V}.json"
            outputs[name] = write_new_atomic(out_dir / name, EV.canonical(ha))
            stage = "H_B"
            hb, _runs, _world = EV.evaluate_hb(access, win, claim)
            _stamp(hb, win)
            name = f"holdout_HB_{V}.json"
            outputs[name] = write_new_atomic(out_dir / name, EV.canonical(hb))
            stage = "summary"
            summary = EV.overall(ha, hb, Mode.HOLDOUT)
            summary["trap_denials"] = denied
            summary["access"] = log.summary()
            summary["attempt_state"] = COMPLETE
            name = f"holdout_summary_{V}.json"
            outputs[name] = write_new_atomic(out_dir / name, EV.canonical(summary))
        stage = "result_record"
        for name, digest in outputs.items():                      # verify what is on disk before recording it
            if hashlib.sha256((out_dir / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"{name} differs from the hash computed at write time")
        append_durable({"run_id": "p5c2-holdout-result", "status": "HOLDOUT_RESULT_RECORDED", "track": "P5C",
                        "timestamp_utc": K.utc_now(),
                        "config": {"claim_id": claim.claim_id, "manifest_sha256": claim.manifest_sha256,
                                   "spec_sha256": claim.spec_sha256, "state": COMPLETE,
                                   "evidence_label": EV.EVIDENCE[Mode.HOLDOUT],
                                   "output_sha256": dict(sorted(outputs.items()))}}, ctx.registry)
        return Outcome(COMPLETE, "done", dict(outputs), registry_recorded=True)
    except (Exception, KeyboardInterrupt) as exc:
        return record_failure(ctx, claim, stage, exc, outputs)
