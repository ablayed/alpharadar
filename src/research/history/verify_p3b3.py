"""P3b-3 verdict."""
from __future__ import annotations

import csv
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from .cli_p3b3 import frozen_snapshot
from .inventory import read_inventory
from .store import Layout, is_verified_raw
from .verify import KNOWN_FAILURES, git_value, parse_test_output

COMMITTED = ("artifacts/p3a", "artifacts/p3b1", "artifacts/p3b2", "docs/research/P3A_HISTORICAL_FOUNDATION.md",
             "docs/research/P3B1_UNIVERSE_DAILY.md", "docs/research/P3B2_HOURLY.md")


def _load(path: Path) -> Any:
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def ftt_after_2022_11(layout: Layout) -> dict[str, Any]:
    """Answered from the inventory (no network): FTTUSDT archive months after 2022-11."""
    plan = set(json.loads(Path("data/research/inventory/hourly_plan_files.json").read_text("utf-8")))
    quarantined = ({p.name for p in layout.quarantine.iterdir() if (p / "reason.json").exists()}
                   if layout.quarantine.exists() else set())
    from .archive import ArchiveFile

    out: dict[str, Any] = {}
    for interval in ("1d", "1h"):
        months = sorted(r["month"] for r in read_inventory(layout)
                        if r["symbol"] == "FTTUSDT" and r["interval"] == interval)
        after = [m for m in months if m > "2022-11"]
        status: Counter[str] = Counter()
        for m in after:
            file = ArchiveFile("FTTUSDT", interval, m)
            status["QUARANTINED" if file.filename in quarantined else
                   "VERIFIED_LOCAL" if is_verified_raw(layout, file) else "NOT_DOWNLOADED"] += 1
        out[interval] = {"first_month": months[0], "last_month": months[-1],
                         "months_after_2022_11": len(after),
                         "first_after": after[0] if after else None,
                         "absent_between": "2022-12 .. 2023-08" if after and after[0] == "2023-09" else "",
                         "status_of_those_months": dict(sorted(status.items())),
                         "in_hourly_plan": sum(1 for m in after if f"FTTUSDT-1h-{m}.zip" in plan)
                         if interval == "1h" else None}
    out["correction"] = ("The P3b-2 statement that FTTUSDT 'ends' on 2022-11-15 is wrong: the archive "
                         "has no files for 2022-12 .. 2023-08 but resumes in 2023-09 and continues "
                         "to the latest month. It was a nine-month absence, not an end.")
    return out


def compute_p3b3_verdict(
    layout: Layout, artifacts: Path, repo: Path, baseline: Path, after: Path
) -> dict[str, Any]:
    incomplete: list[str] = []
    resolution = []
    if (artifacts / "row_policy_resolution.csv").exists():
        with (artifacts / "row_policy_resolution.csv").open(encoding="utf-8", newline="") as handle:
            resolution = list(csv.DictReader(handle))
    else:
        incomplete.append("row_policy_resolution.csv missing (run validate/build)")
    recovered = [r for r in resolution if r["outcome"] == "RECOVERED_WITH_MARKERS"]
    still = [r for r in resolution if r["outcome"] == "STILL_QUARANTINED"]
    hashes = _load(artifacts / "dataset_hashes.json") or {}
    cross = _load(artifacts / "recovered_crosscheck.json") or {}
    sel = _load(artifacts / "selection_diagnostic.json") or {}
    rec_report = _load(artifacts / "recovery_report.json") or {}
    for name, value in (("dataset_hashes.json", hashes), ("selection_diagnostic.json", sel),
                        ("recovery_report.json", rec_report)):
        if not value:
            incomplete.append(f"{name} missing")
    snapshot = _load(artifacts / "frozen_inputs.json")
    current = frozen_snapshot(layout)
    unchanged = bool(snapshot) and snapshot == current
    if snapshot is None:
        incomplete.append("frozen_inputs.json missing")
    elif not unchanged:
        incomplete.append("a frozen input changed (universe, candles_1h_v2, manifests or exclusions)")
    git_clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *COMMITTED], cwd=repo,
                               check=False).returncode == 0
    if not git_clean:
        incomplete.append("committed P3a/P3b-1/P3b-2 files differ from HEAD")
    daily = []
    if (artifacts / "daily_defects_unchanged.csv").exists():
        with (artifacts / "daily_defects_unchanged.csv").open(encoding="utf-8", newline="") as handle:
            daily = list(csv.DictReader(handle))
    before_tests, after_tests = parse_test_output(baseline), parse_test_output(after)
    if after_tests is None:
        incomplete.append("post-change test run not recorded yet")
    known = before_tests and after_tests and (
        before_tests["failed_ids"] == after_tests["failed_ids"] == sorted(KNOWN_FAILURES))
    gap_hist = sel.get("gap_histogram", {})
    metrics = sel.get("comparison", {}).get("metrics", {})
    limitations = [
        f"{len(still)} hourly files stay quarantined because they violate a hard invariant "
        "(close before open, overlap, duration beyond the interval, open off the grid): "
        + ", ".join(f"{k}={v}" for k, v in sorted(Counter(r['reason'] for r in still).items()))
        + ". They are exchange-wide defects at the same rows across symbols, not halts.",
        "A partial observation is real recorded trading, not proof of a halt; halt_inference is a "
        "label only. Observations are never bars and never count toward features, completeness or "
        "ranking.",
        "Hours missing after an observation are gaps and are never filled; returns across gaps are "
        "gap_returns and must not enter contiguous-hour features.",
        f"{len(daily)} daily defects are unchanged (negative volume, close before open, off-grid "
        "terminal and mid-series candles); the hourly policy is not applied to daily archives.",
        "The selection diagnostic is informational: the recovered months are not a random sample.",
        "Rows are UNSCREENED; no predictive or economic claim is made.",
    ]
    status = "BLOCKED" if incomplete else "PASSED_WITH_LIMITATIONS"
    return {
        "status": status,
        "head_sha": git_value(repo, "rev-parse", "HEAD"),
        "branch": git_value(repo, "branch", "--show-current"),
        "policy": "row_quarantine_policy_v1",
        "files_re_evaluated": len(resolution),
        "files_recovered": len(recovered),
        "files_still_quarantined": {
            "total": len(still),
            "by_reason": dict(sorted(Counter(r["reason"] for r in still).items()))},
        "partial_observations_total": hashes.get("partial_observations"),
        "daily_defects_unchanged": len(daily),
        "rows_recovered": hashes.get("rows_recovered"),
        "rows_v2": hashes.get("rows_v2"),
        "rows_v3": hashes.get("rows_v3"),
        "recovered_by_year": rec_report.get("by_year"),
        "dataset_hashes": {k: hashes.get(k) for k in ("candles_1h_v3", "candles_1h_partial_observations")},
        "btc_2017_2018_coverage": sel.get("btc_2017_12_to_2018_02"),
        "gap_histogram": gap_hist,
        "continuity": sel.get("continuity"),
        "crosscheck_mismatch_rate_recovered": {
            "rate": cross.get("mismatch_rate"), "days_compared": cross.get("days_compared"),
            "days_with_mismatch": cross.get("days_with_mismatch"),
            "p3b2_baseline_rate": cross.get("p3b2_baseline_rate")},
        "universe_v2_unchanged": unchanged,
        "committed_artifacts_unchanged": git_clean,
        "ftt_post_2022_11": ftt_after_2022_11(layout),
        "selection_diagnostic": {
            "calendar_months_matched": sel.get("comparison", {}).get("calendar_months_matched"),
            "top_decile_drawdown_share": sel.get("comparison", {}).get("top_decile_drawdown_share"),
            "same_calendar_month_mean_difference": {
                k: v["same_calendar_month_mean_difference"] for k, v in metrics.items()}},
        "tests_before": {k: before_tests[k] for k in ("passed", "failed")} if before_tests
        else {"passed": 0, "failed": 0},
        "tests_after": {k: after_tests[k] for k in ("passed", "failed")} if after_tests
        else {"passed": 0, "failed": 0},
        "known_failure_unchanged": bool(known),
        "limitations": limitations,
        "incomplete_steps": incomplete,
    }
