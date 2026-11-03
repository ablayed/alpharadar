"""Step 0 of P4b: the P5 gate amendment ``p5_gate_v1.1`` and Holm / intersection-union logic.

v1 stays unchanged (its SHA-256 is recorded here). v1.1 is written before any simulation and
before any P5 result exists. It fixes the hypothesis family, the joint test of the two
co-primary comparisons and the planning MDE.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..evaluation import registry as R
from ..history.store import canonical_json, write_atomic

P4A = Path("artifacts/p4a")
P4B = Path("artifacts/p4b")
GATE_V1 = P4A / "p5_gate_v1.json"
GATE_V11 = P4B / "p5_gate_v1.1.json"
REGISTRY_V2 = P4B / "experiment_registry_v2.jsonl"
FAMILY_BUDGET = 20  # spec section 10.1
ALPHA = 0.05
Array = np.ndarray[Any, Any]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def holm_adjust(p: Array) -> Array:
    """Holm step-down adjusted p-values (monotone, capped at 1). Controls the family-wise error
    rate for any dependence between the tests."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p, kind="stable")
    scaled = (m - np.arange(m)) * p[order]
    adjusted = np.minimum(1.0, np.maximum.accumulate(scaled))
    out = np.empty(m)
    out[order] = adjusted
    return out


def joint_p(p_controlled: Array, p_natural: Array) -> Array:
    """Intersection-union p-value for 'X improves on B3 under BOTH comparisons': the larger of the
    two. Valid however the two tests depend on each other."""
    return np.asarray(np.maximum(np.asarray(p_controlled, dtype=float), np.asarray(p_natural, dtype=float)))


def claims(p_controlled: Array, p_natural: Array, alpha: float = ALPHA) -> dict[str, Any]:
    """Holm on ``p_joint``. A candidate is claimed only when its adjusted p_joint is <= alpha."""
    pj = joint_p(p_controlled, p_natural)
    if len(pj) > FAMILY_BUDGET:
        raise ValueError(f"the family is limited to {FAMILY_BUDGET} candidates")
    adj = holm_adjust(pj)
    return {"p_joint": pj, "holm_adjusted": adj, "claimed": adj <= alpha}


def planning_mde() -> dict[str, Any]:
    """Per cell, the larger of the injection MDE and 2.8 x the paired bootstrap SE (P4a.1)."""
    out: dict[str, Any] = {}
    with (P4A / "mde_consistency.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            inj, z = float(row["mde_injection"]), float(row["z2_8_x_se"])
            out[row["cell"]] = {"mde_injection": inj, "z2_8_x_paired_se": z,
                                "planning_mde": max(inj, z),
                                "binding": "z2_8_x_paired_se" if z > inj else "mde_injection"}
    return out


def gate_body() -> dict[str, Any]:
    reg = R.read(P4A / "experiment_registry.jsonl")
    p5_artifacts = sorted(str(p) for p in Path("artifacts").glob("p5*")) + \
        sorted(str(p) for p in Path("src/research").glob("models*"))
    return {
        "gate": "p5_gate_v1.1", "supersedes": "p5_gate_v1", "p5_gate_v1_sha256": sha256_file(GATE_V1),
        "v1_status": "unchanged and still on disk; v1.1 amends the multiplicity rule only",
        "primary_cell": {"horizon_days": 14, "N": 100, "target_coverage": 0.10},
        "hypothesis_family": {
            "definition": "the P5 candidate configurations tested on the primary cell",
            "budget_max_candidates": FAMILY_BUDGET, "budget_source": "spec section 10.1",
            "correction": "Holm step-down within the family, alpha = 0.05",
            "registry_entries_at_p4a_freeze": len(reg),
            "registry_entries_visible_but_outside_the_family":
                "all registry entries stay visible and are reported; they are not family members",
            "p4a_status": "P4a results remain EXPLORATORY: real data was examined before "
                          "evaluation_v1.1 was fixed (see the PROTOCOL_AMENDMENT in the registry)"},
        "co_primary_error_control": {
            "method": "intersection-union, then Holm",
            "step_1": "p_joint(c) = max(p_controlled(c), p_natural(c)); tests 'c improves on B3 "
                      "under BOTH comparisons'; valid however the two tests depend on each other",
            "step_2": "Holm across the candidate family on p_joint",
            "claim_rule": "X improves on B3 only if its Holm-adjusted p_joint <= 0.05",
            "ordering": "the controlled test may run first, purely to skip natural-policy work "
                        "for candidates that cannot qualify; this has no effect on the decision rule"},
        "planning_mde": {"rule": "per cell, max(injection-based MDE, 2.8 x paired SE)",
                         "cells": planning_mde()},
        "freeze": {"written_before_any_simulation": True,
                   "written_before_any_p5_result": True,
                   "p5_artifacts_present_when_written": p5_artifacts,
                   "note": "no P5 model, run or artifact existed when this file was written"},
    }


def amendment_hash(body: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(body)).hexdigest()


def write_gate() -> dict[str, Any]:
    """Write ``p5_gate_v1.1.json`` and the PROTOCOL_AMENDMENT registry entry. Refuses to
    overwrite an existing v1.1 (it is frozen once written)."""
    if GATE_V11.exists():
        return {"status": "ALREADY_WRITTEN", "sha256": sha256_file(GATE_V11)}
    body = gate_body()
    write_atomic(GATE_V11, canonical_json(body))
    sha = sha256_file(GATE_V11)
    parent = R.read(P4A / "experiment_registry.jsonl")
    inherit = R.entry(
        {"type": "REGISTRY_INHERITED", "parent_file": str(P4A / "experiment_registry.jsonl"),
         "parent_sha256": sha256_file(P4A / "experiment_registry.jsonl"), "parent_entries": len(parent),
         "note": "experiment_registry.jsonl is frozen; this v2 registry continues it"},
        metrics_sha256="inherited", versions={}, seeds={}, status="REGISTRY_INHERITED")
    amend = R.entry(
        {"type": "PROTOCOL_AMENDMENT", "from": "p5_gate_v1", "to": "p5_gate_v1.1",
         "gate_file_sha256": sha, "p5_gate_v1_sha256": body["p5_gate_v1_sha256"],
         "change": "multiplicity: Bonferroni over all registry entries -> Holm over the P5 "
                   "candidate family (<= 20) on p_joint = max(p_controlled, p_natural)",
         "trigger": "the registry count mixes exploratory baseline configurations with the "
                    "confirmatory family and ignores that the two co-primary tests are required "
                    "jointly",
         "real_data_results_consulted_for_this_change": "NO: written before any P4b simulation and "
                                                         "before any P5 result"},
        metrics_sha256=sha, versions={"p5_gate": "p5_gate_v1.1"}, seeds={}, status="PROTOCOL_AMENDMENT")
    R.append(REGISTRY_V2, [inherit, amend])
    return {"status": "WRITTEN", "sha256": sha}


def main() -> int:
    print(json.dumps(write_gate()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
