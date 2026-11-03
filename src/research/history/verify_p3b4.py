"""P3b-4 verdict."""
from __future__ import annotations

import csv
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from .cli_p3b4 import frozen_snapshot_v3
from .rowpolicy import SYSTEMIC
from .store import Layout
from .verify import KNOWN_FAILURES, git_value, parse_test_output

COMMITTED = ("artifacts/p3a", "artifacts/p3b1", "artifacts/p3b2", "artifacts/p3b3",
             "docs/research/P3A_HISTORICAL_FOUNDATION.md", "docs/research/P3B1_UNIVERSE_DAILY.md",
             "docs/research/P3B2_HOURLY.md", "docs/research/P3B3_HALT_MARKERS.md")


def _load(path: Path) -> Any:
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def compute_p3b4_verdict(
    layout: Layout, artifacts: Path, repo: Path, baseline: Path, after: Path
) -> dict[str, Any]:
    incomplete: list[str] = []
    resolution: list[dict[str, str]] = []
    if (artifacts / "systemic_resolution.csv").exists():
        with (artifacts / "systemic_resolution.csv").open(encoding="utf-8", newline="") as handle:
            resolution = list(csv.DictReader(handle))
    else:
        incomplete.append("systemic_resolution.csv missing (run validate/build)")
    recovered = [r for r in resolution if r["outcome"] == SYSTEMIC]
    still = [r for r in resolution if r["outcome"] != SYSTEMIC]
    hashes = _load(artifacts / "dataset_hashes.json") or {}
    signatures = _load(artifacts / "signatures.json") or {}
    breakdown = _load(artifacts / "systemic_breakdown.json") or {}
    mismatch = _load(artifacts / "mismatch_breakdown.json") or {}
    for name, value in (("dataset_hashes.json", hashes), ("signatures.json", signatures),
                        ("systemic_breakdown.json", breakdown), ("mismatch_breakdown.json", mismatch)):
        if not value:
            incomplete.append(f"{name} missing")
    if not (artifacts / "price_disputed_days.csv").exists():
        incomplete.append("price_disputed_days.csv missing")
    snapshot = _load(artifacts / "frozen_inputs.json")
    unchanged = bool(snapshot) and snapshot == frozen_snapshot_v3(layout)
    if snapshot is None:
        incomplete.append("frozen_inputs.json missing")
    elif not unchanged:
        incomplete.append("a frozen input changed (v3, v2, universes, manifests or exclusions)")
    git_clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *COMMITTED], cwd=repo,
                               check=False).returncode == 0
    if not git_clean:
        incomplete.append("committed earlier-block files differ from HEAD")
    before_tests, after_tests = parse_test_output(baseline), parse_test_output(after)
    if after_tests is None:
        incomplete.append("post-change test run not recorded yet")
    known = before_tests and after_tests and (
        before_tests["failed_ids"] == after_tests["failed_ids"] == sorted(KNOWN_FAILURES))
    by_year = breakdown.get("by_year", {})
    cohorts = mismatch.get("cohorts", {})
    summary = {
        c: {"days_compared": v["days_compared"], "days_with_mismatch": v["days_with_mismatch"],
            "mismatch_rate": v["mismatch_rate"],
            "by_category": {k: {"days": x["days"], "days_with_price_mismatch": x["days_with_price_mismatch"],
                                "days_volume_or_trades_only": x["days_volume_or_trades_only"]}
                            for k, x in v["by_category"].items()}}
        for c, v in cohorts.items()}
    limitations = [
        f"{len(still)} hourly files stay quarantined whole: "
        + ", ".join(f"{k}={v}" for k, v in sorted(Counter(r["reason"] for r in still).items()))
        + ". They carry idiosyncratic or multi-row defects without an exchange-wide signature.",
        "An excluded row is SYSTEMIC_INVALID_OBSERVATION: the defect may be an archive defect or a "
        "real exchange-wide disruption; the data cannot tell which. Its uncertain interval is a gap "
        "and is never filled.",
        "Days flagged PRICE_DISPUTED are unexplained by the available accounting; they are "
        "excluded from primary P4 evaluation and may enter a declared sensitivity run only.",
        "The mismatch breakdown covers the P3b-3 and P3b-4 recovered months only; the P3b-2 "
        "baseline mismatches are not reclassified.",
        "Rows are UNSCREENED; no predictive or economic claim is made.",
    ]
    return {
        "status": "BLOCKED" if incomplete else "PASSED_WITH_LIMITATIONS",
        "head_sha": git_value(repo, "rev-parse", "HEAD"),
        "branch": git_value(repo, "branch", "--show-current"),
        "policy": "systemic_row_defect_policy_v1",
        "k": signatures.get("k"),
        "signatures": {
            "total_found": len(signatures.get("signatures", [])),
            "qualifying": [s for s in signatures.get("signatures", []) if s["qualifies"]]},
        "files_re_evaluated": len(resolution),
        "files_recovered": len(recovered),
        "files_still_quarantined": {
            "total": len(still),
            "by_reason": dict(sorted(Counter(r["reason"] for r in still).items()))},
        "rows_rejected": hashes.get("rows_rejected"),
        "hours_recovered": {"total": hashes.get("rows_recovered"),
                            "by_year": {y: v["hours_recovered"] for y, v in by_year.items()}},
        "uncertain_hours": {y: v["uncertain_hours"] for y, v in by_year.items()},
        "dataset_hashes": {k: hashes.get(k) for k in ("candles_1h_v4", "candles_1h_rejected_rows")},
        "rows_v3": hashes.get("rows_v3"), "rows_v4": hashes.get("rows_v4"),
        "crosscheck_mismatch_rate_recovered": {
            "P3B4_RECOVERED": summary.get("P3B4_RECOVERED"),
            "P3B3_RECOVERED_reported_separately": summary.get("P3B3_RECOVERED"),
            "p3b2_baseline_rate": mismatch.get("p3b2_baseline_rate")},
        "mismatch_breakdown_summary": {
            "cohorts": summary,
            "accounting": mismatch.get("accounting_of_observation_and_rejected_row_days"),
            "price_disputed": mismatch.get("price_disputed")},
        "frozen_inputs_unchanged": unchanged,
        "committed_artifacts_unchanged": git_clean,
        "tests_before": {k: before_tests[k] for k in ("passed", "failed")} if before_tests
        else {"passed": 0, "failed": 0},
        "tests_after": {k: after_tests[k] for k in ("passed", "failed")} if after_tests
        else {"passed": 0, "failed": 0},
        "known_failure_unchanged": bool(known),
        "limitations": limitations,
        "incomplete_steps": incomplete,
    }
