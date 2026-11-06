"""Shared evaluator for REHEARSAL and HOLDOUT plus result serialisation and the entrypoints.

The mode only chooses the approved data source and the evaluation dates; every calculation is the
same function call in both modes. ``rehearsal_main`` hard-codes REHEARSAL. ``holdout_entrypoint`` is
implemented and unit-tested with fixtures but must never be executed during P5C-1.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..p5b import protocol as P
from . import constants as K
from . import ha as HA
from . import hb as HB
from .access import AccessLog, DataAccess, Mode, protected_read_trap

EVIDENCE = {Mode.REHEARSAL: "REHEARSAL_NOT_EVIDENCE", Mode.HOLDOUT: "HOLDOUT_CONFIRMATORY_RESULT"}


def windows(mode: Mode) -> dict[str, Any]:
    if mode is Mode.REHEARSAL:
        start, end = K.REHEARSAL_START, K.REHEARSAL_END
    else:
        start, end = K.HOLDOUT_START, K.HOLDOUT_END
    return {"start": start.isoformat(), "end": end.isoformat(), "first_day": K.day_idx(start),
            "last_day": K.day_idx(end), "episode_anchor_day": K.day_idx(start)}


def evaluate_ha(access: DataAccess, models: HA.FrozenModels, win: dict[str, Any]) -> dict[str, Any]:
    frame, info = HA.build_frame(access, models, win["first_day"], win["last_day"])
    result = HA.evaluate_cell(frame, models.thr_x, models.thr_b3, win["episode_anchor_day"])
    result["population"] = info
    return result


def evaluate_hb(access: DataAccess, win: dict[str, Any], claim: Any = None
                ) -> tuple[dict[str, Any], dict[str, Any], Any]:
    return HB.run_hb(access, win["first_day"], win["last_day"], claim)


def overall(ha: dict[str, Any], hb: dict[str, Any], mode: Mode) -> dict[str, Any]:
    ha_rej = ha["decision"] == "REJECT_NULL"
    hb_succ = hb["decision"] == "SUCCESS_BOTH_CONDITIONS"
    return {"evidence_label": EVIDENCE[mode], "mode": mode.value,
            "H_A": {"decision": ha["decision"], "p_joint": ha["p_joint"], "alpha": K.HA["alpha"]},
            "H_B": {"decision": hb["decision"], "p_one_sided": hb["p_one_sided"], "alpha": K.HB["alpha"],
                    "condition_p_below_alpha": hb["condition_p_below_alpha"],
                    "condition_observed_drawdown_not_worse": hb["condition_observed_drawdown_not_worse"]},
            "familywise": "alpha 0.025 + 0.025 split; neither alpha is transferable",
            "any_rejection": bool(ha_rej or hb_succ), "both_confirmed": bool(ha_rej and hb_succ),
            "non_rejections_retained": True}


def run_evaluation(mode: Mode, claim: Any = None, log: AccessLog | None = None,
                   root: Path = Path(".")) -> dict[str, Any]:
    """The single evaluation procedure used by both modes."""
    if mode is Mode.HOLDOUT and claim is None:
        raise PermissionError("HOLDOUT evaluation requires a durable opening claim")
    log = log or AccessLog()
    access = DataAccess(mode, log, claim)
    win = windows(mode)
    models = HA.FrozenModels(root)
    with protected_read_trap(mode, claim) as denied:
        ha = evaluate_ha(access, models, win)
        hb, _runs, _world = evaluate_hb(access, win, claim)
    for res in (ha, hb):
        res["mode"] = mode.value
        res["evidence_label"] = EVIDENCE[mode]
        res["window"] = {k: win[k] for k in ("start", "end")}
    summary = overall(ha, hb, mode)
    summary["trap_denials"] = denied
    summary["access"] = log.summary()
    return {"H_A": ha, "H_B": hb, "summary": summary, "access_log": log.entries}


def canonical(value: Any) -> bytes:
    return P.canonical_bytes(value)


def write_outputs(result: dict[str, Any], out_dir: Path, tag: str, version: str = K.FREEZE_VERSION) -> dict[str, str]:
    """Serialise H_A, H_B and the summary; returns file -> SHA-256 (LF JSON, deterministic)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name, key in ((f"{tag}_HA_{version}.json", "H_A"), (f"{tag}_HB_{version}.json", "H_B"),
                      (f"{tag}_summary_{version}.json", "summary")):
        body = canonical(result[key])
        (out_dir / name).write_bytes(body)
        hashes[name] = hashlib.sha256(body).hexdigest()
    return hashes


def rehearsal_main(out_dir: Path = K.OUT) -> dict[str, str]:
    """P5C-1 command: REHEARSAL only. There is deliberately no option that selects HOLDOUT."""
    result = run_evaluation(Mode.REHEARSAL)
    return write_outputs(result, out_dir, "rehearsal")


def holdout_entrypoint(token: str, requested: dict[str, Any], **guard_kwargs: Any) -> dict[str, Any]:
    """P5C-2 only: durable one-time claim, then the same evaluation. NEVER run in P5C-1."""
    from .guard import open_holdout
    claim = open_holdout(token, requested, **guard_kwargs)
    return run_evaluation(Mode.HOLDOUT, claim)


if __name__ == "__main__":
    print(json.dumps(rehearsal_main(), indent=2, sort_keys=True))
