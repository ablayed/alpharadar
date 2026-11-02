"""P3b-1 verdict: separate inventory / download / universe statuses plus an overall status."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .inventory import inventory_file, inventory_pages, possibly_revised, read_inventory
from .p3b1 import AVAILABILITY_ASSUMPTION, CLASSIFICATION_ASSUMPTION, eligible_symbols_by_year
from .store import Layout, cumulative_bytes, is_verified_raw
from .verify import KNOWN_FAILURES, git_value, parse_test_output

BLOCK_COMMANDS = ("inventory", "download-daily")
CAP_BYTES = 157_286_400


def _log_events(layout: Layout, commands: tuple[str, ...]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not layout.run_logs.exists():
        return events
    for path in sorted(layout.run_logs.glob("*.jsonl")):
        if any(path.stem.endswith(f"-{c}") for c in commands):
            events.extend(json.loads(line) for line in path.read_text("utf-8").splitlines())
    return events


def compute_p3b1_verdict(
    layout: Layout, artifacts: Path, repo: Path, baseline: Path, after: Path,
    plan_items: list[Any] | None,
) -> dict[str, Any]:
    incomplete: list[str] = []
    limitations = [
        "Daily candles come from the official 1d archives (BINANCE_1D_ARCHIVE) and are used for "
        "universe ranking only, never for labels.",
        "Listing age uses the conservative end of the first 1d bar (no 1h history for most symbols).",
        "Migration-known is limited to P2 lifecycle entries; every other ended series is "
        "UNVERIFIED_TERMINAL (Binance announcement pages are WAF-blocked and were not fetched).",
        "UNRESOLVED_CLASSIFICATION symbols are ineligible (fail closed); registry sources tagged "
        "URL_FROM_SEARCH_RESULT_ONLY remain unverified.",
        "Rows are UNSCREENED: no Shariah screening, applied forwards or backwards.",
    ]
    inventory_ok = inventory_file(layout).exists() and (artifacts / "inventory_summary.json").exists()
    inv_rows = read_inventory(layout) if inventory_ok else []
    preflight_path = artifacts / "preflight.json"
    preflight = json.loads(preflight_path.read_text("utf-8")) if preflight_path.exists() else {}
    fits = preflight.get("fits_cap")

    verified = quarantined = 0
    reasons: Counter[str] = Counter()
    missing = 0
    if plan_items is not None and fits:
        for item in plan_items:
            name = item.file.filename
            reason_file = layout.quarantine / name / "reason.json"
            if is_verified_raw(layout, item.file):
                verified += 1
            elif reason_file.exists():
                quarantined += 1
                reasons[json.loads(reason_file.read_text("utf-8"))["reason"]] += 1
            else:
                missing += 1
    final_month = mid_series = 0
    if quarantined:
        last_month: dict[tuple[str, str], str] = {}
        for r in inv_rows:
            key = (r["symbol"], r["interval"])
            last_month[key] = max(last_month.get(key, ""), r["month"])
        for item in plan_items or []:
            if (layout.quarantine / item.file.filename / "reason.json").exists():
                if item.file.period == last_month.get((item.file.symbol, item.file.interval)):
                    final_month += 1
                else:
                    mid_series += 1
        limitations.append(
            f"{quarantined} planned files stay quarantined under the unchanged P3a rules and are not "
            f"repaired: {final_month} are a symbol's final archive month (shortened last candle that "
            "terminal_candle_policy_v1 cannot accept, e.g. shorter than 1 hour) and "
            f"{mid_series} are mid-series months (shortened candles inside the month, or negative "
            "volumes). Months with a mid-month trading halt (e.g. LUNA 2022-05, FTT 2022-11) are "
            "therefore absent from candles_1d_archive, which makes those symbols fail the 30-day "
            "completeness rule for the following month. See quarantined_files.csv.")
    if not inventory_ok:
        inventory_status = "BLOCKED"
        incomplete.append("inventory not built")
    else:
        inventory_status = "PASSED"
    if fits is False:
        download_status = "BLOCKED_BUDGET"
        incomplete.append("pre-flight exceeds the 150 MB cap; see staged_plan.json")
    elif fits is None or plan_items is None:
        download_status = "BLOCKED"
        incomplete.append("pre-flight plan not computed")
    elif missing:
        download_status = "BLOCKED"
        incomplete.append(f"{missing} planned files neither verified nor quarantined")
    else:
        download_status = "PASSED" if not quarantined else "PASSED_WITH_LIMITATIONS"
    membership_path = layout.root / "universe" / "universe_membership_v1.parquet"
    if download_status == "BLOCKED_BUDGET":
        universe_status = "NOT_BUILT"
    elif membership_path.exists() and (artifacts / "survivorship_by_month.csv").exists():
        universe_status = "PASSED"
    else:
        universe_status = "BLOCKED"
        incomplete.append("universe not built")

    if download_status == "BLOCKED_BUDGET":
        status = "BLOCKED_BUDGET"
    elif "BLOCKED" in (inventory_status, download_status, universe_status):
        status = "BLOCKED"
    else:
        status = "PASSED_WITH_LIMITATIONS"

    events = _log_events(layout, BLOCK_COMMANDS)
    requests = sum(1 for e in events if e["event"] in ("request", "request_error"))
    changed = len({e["file"] for e in events if e["event"] == "object_changed_since_inventory"})
    revised = sum(1 for r in inv_rows if r["interval"] == "1d"
                  and possibly_revised(r["month"], r["last_modified"]))

    terminal_path = artifacts / "terminal_files.json"
    terminal = json.loads(terminal_path.read_text("utf-8")) if terminal_path.exists() else {}
    plan_path = artifacts / "p3b2_plan.json"
    p3b2 = json.loads(plan_path.read_text("utf-8")) if plan_path.exists() else {}
    by_year: dict[str, int] = {}
    if membership_path.exists():
        from .p3b1 import read_membership

        by_year = eligible_symbols_by_year(read_membership(layout))
    before_tests, after_tests = parse_test_output(baseline), parse_test_output(after)
    if after_tests is None:
        incomplete.append("post-change test run not recorded yet")
    unchanged = bool(before_tests and after_tests and
                     before_tests["failed_ids"] == after_tests["failed_ids"] == sorted(KNOWN_FAILURES))
    return {
        "status": status,
        "inventory_status": inventory_status,
        "daily_download_status": download_status,
        "universe_status": universe_status,
        "availability_assumption": AVAILABILITY_ASSUMPTION,
        "classification_assumption": CLASSIFICATION_ASSUMPTION,
        "head_sha": git_value(repo, "rev-parse", "HEAD"),
        "branch": git_value(repo, "branch", "--show-current"),
        "requests_made": requests,
        "objects_changed_since_inventory": changed,
        "possibly_revised_count": revised,
        "bytes_used": cumulative_bytes(layout, BLOCK_COMMANDS),
        "byte_cap": CAP_BYTES,
        "listing_pages": inventory_pages(layout) if inventory_ok else 0,
        "preflight": {k: preflight.get(k) for k in (
            "total_bytes_exact", "headroom_bytes", "fits_cap", "a_daily_files", "b_terminal_1h_files",
            "requests_for_downloads", "minimum_duration_hours_at_5_rps")},
        "files_planned": len(plan_items) if plan_items is not None else 0,
        "files_verified": verified,
        "files_quarantined": {"total": quarantined, "by_reason": dict(sorted(reasons.items())),
                              "final_archive_month": final_month, "mid_series": mid_series},
        "terminal_files": terminal.get("summary", {}),
        "eligible_symbols_by_year": by_year,
        "p3b2_exact_bytes": {n: v["bytes_exact"] for n, v in p3b2.get("by_n", {}).items()},
        "p3b2_recommended_cap_bytes": {n: v["recommended_cap_bytes"]
                                       for n, v in p3b2.get("by_n", {}).items()},
        "tests_before": {k: before_tests[k] for k in ("passed", "failed")} if before_tests
        else {"passed": 0, "failed": 0},
        "tests_after": {k: after_tests[k] for k in ("passed", "failed")} if after_tests
        else {"passed": 0, "failed": 0},
        "known_failure_unchanged": unchanged,
        "limitations": limitations,
        "incomplete_steps": incomplete,
    }
