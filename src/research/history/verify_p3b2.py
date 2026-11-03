"""P3b-2 verdict: separate download / reconciliation / universe-v2 statuses plus an overall one."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .cli_p3b2 import BLOCK, Context
from .partial import inspect_live
from .store import Layout, cumulative_bytes, is_verified_raw
from .verify import KNOWN_FAILURES, git_value, parse_test_output

CAP_BYTES = 681_574_400


def _events(layout: Layout) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if layout.run_logs.exists():
        for path in sorted(layout.run_logs.glob("*.jsonl")):
            if any(path.stem.endswith(f"-{c}") for c in BLOCK):
                out.extend(json.loads(line) for line in path.read_text("utf-8").splitlines())
    return out


def _load(path: Path) -> Any:
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def compute_p3b2_verdict(
    layout: Layout, artifacts: Path, repo: Path, baseline: Path, after: Path, ctx: Context
) -> dict[str, Any]:
    incomplete: list[str] = []
    limitations = [
        "Historical coverage and temporal-integrity claims only: the data is NOT an unbiased "
        "backtest, and no predictive or economic claim is made.",
        "Missing hours (halts, outages) are gaps, never filled; exposure through a halt is valued "
        "from real trades only.",
        "Mid-series partial candles are reconciled against finer official bars; those that are "
        "off the finer grid, contain defects (negative volume, close before open) or lack finer "
        "bars stay quarantined and are not repaired.",
        "Rows are UNSCREENED: no Shariah screening, applied forwards or backwards.",
        "Corporate-action evidence pages are often WAF-blocked; unfetched ones are tagged "
        "URL_SUPPLIED_BY_REVIEWER.",
    ]
    breakdown = _load(artifacts / "spell_quarantine_breakdown.json")
    if breakdown and breakdown["quarantined_spell_files"]:
        years = ", ".join(f"{y}: {v['share']:.0%}" for y, v in breakdown["by_year"].items()
                          if v["quarantined"])
        limitations.insert(0, (
            f"{breakdown['quarantined_spell_files']} of {breakdown['planned_spell_files']} planned "
            f"1h spell files ({breakdown['share']:.1%}, {breakdown['symbols_affected']} symbols) stay "
            "quarantined, so those symbol-months are ABSENT from candles_1h_v2 (about "
            f"{breakdown['estimated_hours_absent']} hours). Share by year: {years}. Cause: exchange "
            "halt markers - a shortened candle whose close is off the minute grid "
            f"({breakdown['of_which_close_plus_1_off_minute_grid']} of "
            f"{breakdown['shortened_rows_in_quarantined_files']} shortened rows; "
            f"{breakdown['of_which_zero_trades']} carry zero trades), which "
            "partial_session_policy_v1 cannot reconcile and which are not repaired. Decision needed "
            "before P4 treats the hourly price source as continuous (see spell_quarantine_breakdown.json)."))
    pre = _load(artifacts / "preflight.json") or {}
    repro = _load(artifacts / "plan_reproduction.json") or {}
    plan_items = [*ctx.a_items, *ctx.b_items]
    verified = sum(1 for i in plan_items if is_verified_raw(layout, i.file))
    live_names = [p.name for p in layout.quarantine.iterdir()
                  if (p / "reason.json").exists()] if layout.quarantine.exists() else []
    plan_names = {i.file.filename for i in [*plan_items, *ctx.recovery_items]}
    live = inspect_live([n for n in live_names if n in plan_names], layout.quarantine, ctx.last_months)
    quarantined_spell = [n for n in live_names if n in {i.file.filename for i in plan_items}]
    missing = len(plan_items) - verified - len(quarantined_spell)
    if not repro.get("match"):
        incomplete.append("N=100 plan reproduction does not match the committed plan")
    if pre.get("fits") is False:
        download_status = "BLOCKED_BUDGET"
        incomplete.append("pre-flight above the limit; see staged_plan.json")
    elif missing > 0:
        download_status = "BLOCKED"
        incomplete.append(f"{missing} planned 1h files are neither verified nor quarantined")
    else:
        download_status = "PASSED" if not quarantined_spell else "PASSED_WITH_LIMITATIONS"

    resolution = list(csv.DictReader((artifacts / "quarantine_resolution.csv").open(
        encoding="utf-8", newline=""))) if (artifacts / "quarantine_resolution.csv").exists() else []
    res_counts = Counter(r["outcome"] for r in resolution)
    if not resolution:
        reconciliation_status = "BLOCKED"
        incomplete.append("quarantine_resolution.csv not built")
    elif res_counts.get("STILL_QUARANTINED", 0) or res_counts.get("PARTIAL_UNVERIFIABLE", 0):
        reconciliation_status = "PASSED_WITH_LIMITATIONS"
    else:
        reconciliation_status = "PASSED"
    universe_ok = ((layout.root / "universe" / "universe_membership_v2.parquet").exists()
                   and (artifacts / "universe_v1_to_v2_diff.csv").exists())
    universe_status = "PASSED" if universe_ok else (
        "NOT_BUILT" if download_status == "BLOCKED_BUDGET" else "BLOCKED")
    if not universe_ok and download_status != "BLOCKED_BUDGET":
        incomplete.append("universe v2 not built")
    if download_status == "BLOCKED_BUDGET":
        status = "BLOCKED_BUDGET"
    elif "BLOCKED" in (download_status, reconciliation_status, universe_status):
        status = "BLOCKED"
    else:
        status = "PASSED_WITH_LIMITATIONS"

    events = _events(layout)
    changed = len({e["file"] for e in events if e["event"] == "object_changed_since_inventory"})
    cross = _load(artifacts / "hourly_daily_crosscheck.json") or {}
    coverage = _load(artifacts / "coverage.json") or {}
    corp = list(csv.DictReader((artifacts / "corporate_actions.csv").open(
        encoding="utf-8", newline=""))) if (artifacts / "corporate_actions.csv").exists() else []
    before_tests, after_tests = parse_test_output(baseline), parse_test_output(after)
    if after_tests is None:
        incomplete.append("post-change test run not recorded yet")
    unchanged = bool(before_tests and after_tests and
                     before_tests["failed_ids"] == after_tests["failed_ids"] == sorted(KNOWN_FAILURES))
    frozen = Counter(f.category for f in ctx.findings)
    return {
        "status": status,
        "download_status": download_status,
        "reconciliation_status": reconciliation_status,
        "universe_v2_status": universe_status,
        "head_sha": git_value(repo, "rev-parse", "HEAD"),
        "branch": git_value(repo, "branch", "--show-current"),
        "bytes_used": cumulative_bytes(layout, BLOCK),
        "byte_cap": CAP_BYTES,
        "requests_made": sum(1 for e in events if e["event"] in ("request", "request_error")),
        "objects_changed_since_inventory": changed,
        "plan_reproduction": {k: repro.get(k) for k in ("match", "recomputed_sha256",
                                                        "committed_sha256")},
        "preflight": {k: pre.get(k) for k in ("total_bytes", "fits", "a_spell_files",
                                              "b_reconciliation_1h_files",
                                              "c_reconciliation_1m_files", "requests")},
        "files_planned": len(plan_items),
        "files_verified": verified,
        "files_quarantined": {
            "spell_files_now": len(quarantined_spell),
            "now_by_category": dict(sorted(Counter(f.category for f in live).items())),
            "p3b1_list_by_category": dict(sorted(frozen.items()))},
        "quarantine_resolution": dict(sorted(res_counts.items())),
        "crosscheck_mismatches": {k: cross.get(k) for k in (
            "days_compared", "days_with_mismatch", "mismatch_counts_by_field")},
        "coverage_summary": {k: coverage.get(k) for k in (
            "windows", "hours_expected", "hours_present", "hours_missing", "gap_runs")},
        "crash_windows": [{k: c.get(k) for k in ("symbol", "month", "status", "hours_present",
                                                 "hours_missing_inside")}
                          for c in coverage.get("crash_windows", [])],
        "corporate_actions": [{"event_id": r["event_id"], "type": r["event_type"],
                               "evidence_status": r["evidence_status"]} for r in corp],
        "tests_before": {k: before_tests[k] for k in ("passed", "failed")} if before_tests
        else {"passed": 0, "failed": 0},
        "tests_after": {k: after_tests[k] for k in ("passed", "failed")} if after_tests
        else {"passed": 0, "failed": 0},
        "known_failure_unchanged": unchanged,
        "limitations": limitations,
        "incomplete_steps": incomplete,
    }
