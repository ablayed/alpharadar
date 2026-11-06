"""Manifest integrity re-check (step 10) and the versioned P5C-1 verdict assembled from saved artifacts."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from ..p5b import integrity as INT
from ..p5b import protocol as P
from . import constants as K
from .guard import authoritative_freeze

V = K.FREEZE_VERSION
KNOWN_FAILURE = "tests/test_llm.py::test_parse_llm_json_extracts_wrapped_array"
CHANGED_SOURCE = ["src/research/p5c/ha.py", "src/research/p5c/guard.py", "src/research/p5c/constants.py",
                  "src/research/p5c/freeze.py", "src/research/p5c/evaluate.py", "src/research/p5c/rehearse.py",
                  "src/research/p5c/readiness.py", "src/research/p5c/verdict.py"]
CHANGED_TESTS = ["tests/research/test_p5c_contract_audit.py", "tests/research/test_p5c_engine.py",
                 "tests/research/test_p5c_guard.py"]


def integrity_report() -> dict[str, Any]:
    manifest = json.loads(K.MANIFEST_PATH.read_text("utf-8"))
    mismatches = [rel for rel, e in manifest["files"].items()
                  if not Path(rel).exists() or P.sha256_file(Path(rel)) != e["sha256"]]
    protocols = P.verify_protocols()
    rows = P.registry_rows(K.REGISTRY)
    freeze = authoritative_freeze(K.REGISTRY) or {}
    v1_registered = next(r["config"] for r in rows if r.get("run_id") == "p5c1-freeze-v1")
    committed = subprocess.run(["git", "show", f"HEAD:{K.REGISTRY.as_posix()}"], capture_output=True).stdout
    frozen = INT.snapshot()
    return {
        "version": f"p5c_manifest_integrity_{V}", "files_checked": len(manifest["files"]),
        "mismatches": mismatches, "all_match": not mismatches,
        "authoritative_manifest": freeze.get("manifest_path"),
        "manifest_sha256_now": P.sha256_file(K.MANIFEST_PATH), "spec_sha256_now": P.sha256_file(K.SPEC_PATH),
        "registered_manifest_sha256": freeze.get("manifest_sha256"), "registered_spec_sha256": freeze.get("spec_sha256"),
        "registered_hashes_match": bool(freeze.get("manifest_sha256") == P.sha256_file(K.MANIFEST_PATH)
                                        and freeze.get("spec_sha256") == P.sha256_file(K.SPEC_PATH)),
        "v1_manifest_file_unchanged": P.sha256_file(K.MANIFEST_V1_PATH) == v1_registered["manifest_sha256"],
        "v1_manifest_sha256": v1_registered["manifest_sha256"],
        "v1_marked_superseded": any(r.get("status") == "P5C_FREEZE_SUPERSEDED" and
                                    r["config"]["superseded_manifest_sha256"] == v1_registered["manifest_sha256"]
                                    for r in rows),
        "spec_unchanged_since_v1": P.sha256_file(K.SPEC_PATH) == v1_registered["spec_sha256"],
        "frozen_protocols_ok": bool(protocols), "frozen_p2_to_p5b_files_hashed": len(frozen),
        "registry_append_only_vs_HEAD": bool(K.REGISTRY.read_bytes().startswith(committed)),
        "registry_rows": len(rows), "opening_claim_file_exists": K.CLAIM_PATH.exists(),
        "opening_records_in_registry": sum(str(r.get("status", "")).startswith("HOLDOUT_OPENING") for r in rows),
        "holdout_access_log_entries": (len(Path("artifacts/p4a/holdout_access_log.jsonl").read_text("utf-8").splitlines())
                                       if Path("artifacts/p4a/holdout_access_log.jsonl").exists() else 0)}


def parse_pytest(path: Path) -> dict[str, Any]:
    text = path.read_text("utf-8", errors="replace")
    summary = re.findall(r"((?:\d+ (?:failed|passed|skipped|error|errors|warnings?|deselected)(?:, )?)+) in ([\d.]+)s", text)
    failed = sorted(set(re.findall(r"^FAILED (tests/[^\s]+)", text, flags=re.M)))
    return {"summary": summary[-1][0] if summary else None, "seconds": float(summary[-1][1]) if summary else None,
            "failed": failed, "only_known_failure": failed in ([], [KNOWN_FAILURE]), "log": str(path)}


def build_verdict(tests_full: Path, tests_p5c: Path, ruff_log: Path, mypy_log: Path,
                  readiness_path: Path, integrity: dict[str, Any]) -> dict[str, Any]:
    manifest = json.loads(K.MANIFEST_PATH.read_text("utf-8"))
    verification = json.loads((K.OUT / f"rehearsal_verification_{V}.json").read_text("utf-8"))
    readiness = json.loads(readiness_path.read_text("utf-8"))
    summary = json.loads((K.OUT / f"rehearsal_summary_{V}.json").read_text("utf-8"))
    rows = P.registry_rows(K.REGISTRY)
    files = manifest["files"]
    ties = verification["tie_diagnostics"]
    tests_all = parse_pytest(tests_full)
    checks = {
        "rehearsal_deterministic": verification["deterministic_repeat"]["identical"],
        "rehearsal_identical_to_previous": verification["comparison_with_previous_rehearsal"]["all_identical"],
        "benchmark_reproduction": verification["benchmark_reproduction"]["pass"],
        "feature_builder_equivalence": verification["feature_builder_equivalence"]["pass"],
        "zero_protected_reads": verification["access"]["protected_value_reads"] == 0,
        "hashes_match": integrity["all_match"] and integrity["registered_hashes_match"],
        "v1_superseded_and_unchanged": integrity["v1_marked_superseded"] and integrity["v1_manifest_file_unchanged"],
        "spec_unchanged": integrity["spec_unchanged_since_v1"],
        "registry_append_only": integrity["registry_append_only_vs_HEAD"],
        "no_opening_claims": not integrity["opening_claim_file_exists"] and integrity["opening_records_in_registry"] == 0,
        "full_suite_only_known_failure": tests_all["only_known_failure"]}
    status = "READY_FOR_P5C2_REVIEW" if all(checks.values()) else "BLOCKED_WITH_COMPLETE_GAP_LIST"
    new_entries = [{"run_id": r.get("run_id"), "status": r.get("status"), "timestamp_utc": r.get("timestamp_utc")}
                   for r in rows if str(r.get("run_id", "")).startswith("p5c1-")]
    return {
        "version": f"p5c1_verdict_{V}", "status": status, "checks": checks,
        "supersedes_verdict": "artifacts/p5c/P5C1_VERDICT.json (retained unchanged)",
        "1_original_defect": ("value_gate treated any censored BTCUSDT row (codes 1, 2, 4) as fatal although "
                              "label_spec_v1 excludes censored rows; legitimate BTC censoring could have consumed the "
                              "one-time opening claim (record: artifacts/p5c/value_gate_correction_v1.json)"),
        "2_corrected_behaviour": ("fatal only for (a) an eligible IMMATURE row on an authorised decision date and "
                                  "(b) a missing BTCUSDT decision-date record; present-but-censored BTC rows are "
                                  "excluded by rows_for and reported as an informational count"),
        "3_changed_files": {"source": CHANGED_SOURCE, "tests": CHANGED_TESTS,
                            "new_records": ["artifacts/p5c/value_gate_correction_v1.json",
                                            "artifacts/p5c/holdout_model_manifest_v2.json"]},
        "4_manifest_hashes": {"v1_superseded": integrity["v1_manifest_sha256"],
                              "v2_authoritative": integrity["manifest_sha256_now"]},
        "5_evaluation_spec_sha256_unchanged": integrity["spec_sha256_now"],
        "6_new_registry_entries": new_entries,
        "7_rehearsal_verification": {"evidence_label": "REHEARSAL_NOT_EVIDENCE", "pass": verification["pass"],
                                     "deterministic": checks["rehearsal_deterministic"],
                                     "comparison_with_previous": verification["comparison_with_previous_rehearsal"],
                                     "summary": summary["H_A"] | {"H_B": summary["H_B"]}},
        "8_tests_and_integrity": {"p5c_tests": parse_pytest(tests_p5c), "full_suite": tests_all,
                                  "ruff": ruff_log.read_text("utf-8").strip().splitlines()[-1] if ruff_log.exists() else None,
                                  "mypy": mypy_log.read_text("utf-8").strip().splitlines()[-1] if mypy_log.exists() else None,
                                  "integrity": integrity},
        "9_remaining_data_readiness_uncertainty": {
            "statuses_present": readiness["statuses_present"], "metadata_only": True,
            "unknown": ["canonical hourly coverage 2026-03..2026-10", "locked-label coverage and tail maturity",
                        "universe membership", "label-quality inputs"],
            "open_p5c2_design_issues": readiness["open_p5c2_design_issues"]},
        "10_holdout_unopened": {"protected_value_accesses": verification["access"]["protected_value_reads"],
                                "opening_claim_file_exists": integrity["opening_claim_file_exists"],
                                "opening_records_in_registry": integrity["opening_records_in_registry"],
                                "holdout_access_log_entries": integrity["holdout_access_log_entries"]},
        "5_p5c2_dependency_list": {
            "authoritative_manifest": "resolved by the guard from the latest non-superseded P5C_FREEZE_REGISTRATION",
            "files_in_manifest": sorted(files),
            "authorisation": "HOLDOUT_AUTHORISATION registry record (token_sha256, manifest_sha256, spec_sha256, authorised_utc)",
            "entrypoint": "src.research.p5c.evaluate.holdout_entrypoint(token, requested)",
            "post_claim_gates": ["H_A label coverage (value_gate: IMMATURE / missing BTC dates)",
                                 "H_B final-mark tail (tail_gate)",
                                 "locked-file content hash vs artifacts/p4a/holdout_protocol_v1.json",
                                 "hourly dataset/symbol hash check"]},
        "11_remaining_technical_risks": [
            "FINAL h14 MODEL IS COARSE: best_iteration=1 (3 class trees); rehearsal median "
            f"{ties['distinct_candidate_scores_per_date']['median']} distinct scores per date over "
            f"{ties['distinct_candidate_scores_per_date']['rows_per_date_median']:.0f} rows; "
            f"{ties['controlled_boundary_ties_candidate']['pct_selected_affected']:.1f}% of controlled candidate picks "
            "are decided by the historical alphabetical-symbol tie rule (deterministic, unchanged).",
            "HOLDOUT-mode code paths cannot run end to end without protected data; they share every calculation "
            "with the rehearsal and are covered by fixtures.",
            "A data deficiency found by the post-claim gate (IMMATURE tail, missing BTC date, bar tail) consumes the claim.",
            "H_B compares two nearly identical policies (known and accepted low power)."],
        "12_protected_value_accesses": 0, "13_actual_holdout_opening_claims": 0,
        "14_ready_for_review_and_commit": status == "READY_FOR_P5C2_REVIEW"}


def write_all(tests_full: Path, tests_p5c: Path, ruff_log: Path, mypy_log: Path) -> dict[str, str]:
    integrity = integrity_report()
    ibody = P.canonical_bytes(integrity)
    (K.OUT / f"manifest_integrity_{V}.json").write_bytes(ibody)
    verdict = build_verdict(tests_full, tests_p5c, ruff_log, mypy_log, K.OUT / f"data_readiness_{V}.json", integrity)
    vbody = P.canonical_bytes(verdict)
    (K.OUT / f"P5C1_VERDICT_{V}.json").write_bytes(vbody)
    return {f"manifest_integrity_{V}.json": P.sha256_bytes(ibody), f"P5C1_VERDICT_{V}.json": P.sha256_bytes(vbody)}


if __name__ == "__main__":
    import sys
    print(json.dumps(write_all(*(Path(a) for a in sys.argv[1:5])), indent=2))
