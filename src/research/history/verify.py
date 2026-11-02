"""Verdict assembly and the (download-free) P3b estimate."""
from __future__ import annotations

import csv
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from .archive import TERMINAL_CANDLE_POLICY
from .catalogue import Catalogue, ExclusionRegistry, detect_candidates_v2
from .lifecycle import P2_GAP_FIELDS
from .pipeline import PlanItem
from .store import Layout, cumulative_bytes, is_verified_raw, quarantined_files

KNOWN_FAILURES = frozenset({
    "tests/test_llm.py::test_parse_llm_json_extracts_wrapped_array",
    "tests/unit/test_verdict_gate.py::test_verdict_returns_insufficient_data_below_global_floor",
    "tests/unit/test_verdict_gate.py::test_verdict_marks_thin_source_and_horizon_slices_as_insufficient_sample",
    "tests/unit/test_verdict_gate.py::test_verdict_reports_directional_bias_and_ignores_neutral_blended_accuracy",
})
P3B_START = "2018-01"


def read_text_any(path: Path) -> str:
    """Read text that may be UTF-8 or UTF-16 (PowerShell ``Tee-Object`` default)."""
    data = path.read_bytes()
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    return data.decode("utf-8-sig", errors="replace")


def parse_test_output(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    text = read_text_any(path)
    passed = re.search(r"(\d+) passed", text)
    failed = re.search(r"(\d+) failed", text)
    return {
        "passed": int(passed[1]) if passed else 0,
        "failed": int(failed[1]) if failed else 0,
        "failed_ids": sorted(set(re.findall(r"^FAILED (\S+)", text, flags=re.MULTILINE))),
    }


def git_value(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    return out.stdout.strip()


def previous_month(month: str) -> str:
    year, mon = (int(part) for part in month.split("-"))
    return f"{year - 1}-12" if mon == 1 else f"{year}-{mon - 1:02d}"


def compute_p3b_plan(catalogue: Catalogue | None, registry: ExclusionRegistry) -> dict[str, Any]:
    if catalogue is None:
        return {"status": "NOT_COMPUTABLE", "reason": "catalogue command has not been run"}
    if catalogue.status != "VERIFIED":
        return {"status": "NOT_COMPUTABLE",
                "reason": f"catalogue is {catalogue.status}: " + json.dumps(catalogue.evidence,
                                                                          sort_keys=True)}
    flagged = {f["symbol"] for f in detect_candidates_v2(catalogue.symbols, registry)}
    eligible = [s for s in catalogue.usdt_symbols
                if registry.classify_for_universe(s, flagged) is None]
    months_per_symbol: list[int] = []
    ended = 0
    sizes: list[int] = []
    latest = ""
    for listing in catalogue.sample_listings.values():
        daily = {m: z for m, z in listing["intervals"].get("1d", {}).items() if m >= P3B_START}
        months_per_symbol.append(len(daily))
        sizes.extend(daily.values())
        if daily:
            latest = max(latest, max(daily))
    h1_sizes = [z for lst in catalogue.pilot_listings.values()
                for m, z in lst.get("intervals", {}).get("1h", {}).items() if m >= P3B_START]
    if not months_per_symbol or not sizes or not h1_sizes:
        return {"status": "NOT_COMPUTABLE", "reason": "listing sample too small"}
    for listing in catalogue.sample_listings.values():
        daily_months = listing["intervals"].get("1d", {})
        if daily_months and max(daily_months) < previous_month(latest):
            ended += 1  # more than one month behind: not just publication lag
    ended_fraction = ended / len(catalogue.sample_listings)
    mean_months = statistics.mean(months_per_symbol)
    mean_1d, mean_1h = statistics.mean(sizes), statistics.mean(h1_sizes)
    files_1d = round(len(eligible) * mean_months)
    per_file_overhead = 100 + 2 * 512  # checksum body + two request headers
    plan_1d = files_1d * (mean_1d + per_file_overhead)
    scenarios = {}
    for label, top_symbols in (("low_100_symbols", 100), ("high_250_symbols", 250)):
        files = round(top_symbols * mean_months)
        scenarios[label] = {"files": files,
                            "bytes": round(files * (mean_1h + per_file_overhead))}
    terminal_files = round(len(eligible) * ended_fraction)
    terminal_bytes = round(terminal_files * (mean_1h + per_file_overhead))
    return {
        "status": "ESTIMATE",
        "window": f"{P3B_START} through {latest} (latest complete month seen in the sample)",
        "catalogue_eligible_usdt_symbols": len(eligible),
        "excluded_or_unresolved_usdt_symbols": len(catalogue.usdt_symbols) - len(eligible),
        "sampling": {
            "method": "evenly spaced sample over the sorted USDT symbol list (excluding pilot "
                      "symbols); 1d month files and sizes read from the bucket listing",
            "sampled_symbols": len(catalogue.sample_listings),
            "mean_1d_months_per_symbol": mean_months,
            "mean_1d_zip_bytes": mean_1d,
            "mean_1h_zip_bytes_from_pilot_listings": mean_1h,
        },
        "bytes_basis": "listing object sizes; no HEAD requests were issued for the estimate",
        "files_1d_for_ranking": {"files": files_1d, "bytes": round(plan_1d)},
        "files_1h_for_point_in_time_top_n": {
            "note": "which symbols ever enter the top-N is unknowable before P3b ranking; the two "
                    "scenarios assume that many distinct symbols over the whole window",
            "scenarios": scenarios,
        },
        "terminal_candle_crosscheck_1h": {
            "why": "each symbol whose last 1d archive ends in a partial candle needs the same-month"
                   " 1h file to reconcile it (terminal_candle_policy_v1)",
            "sampled_symbols_whose_1d_archive_ends_over_one_month_before_the_latest": ended,
            "fraction": ended_fraction,
            "files": terminal_files,
            "bytes": terminal_bytes,
            "note": "these symbols are also candidates for the 1h top-N set; the files may overlap"
                    " with the scenarios above, so adding them is an upper bound",
        },
        "total_estimated_bytes": {
            "low": round(plan_1d) + scenarios["low_100_symbols"]["bytes"] + terminal_bytes,
            "high": round(plan_1d) + scenarios["high_250_symbols"]["bytes"] + terminal_bytes,
        },
        "feedback_into_eligibility": "none; download-set sizing never changes point-in-time rules",
        "extra_listing_cost": "P3b must list each candidate's 1d prefix once "
                              f"(~{len(eligible)} requests) and count those pages in its own budget",
        "downloaded": False,
    }


def compute_verdict(
    layout: Layout, items: list[PlanItem], artifacts: Path, repo: Path,
    baseline: Path, after: Path,
) -> dict[str, Any]:
    required = [i for i in items if i.mode == "GET"]
    verified = [i for i in required if is_verified_raw(layout, i.file)]
    quarantined = quarantined_files(layout)
    catalogue: Catalogue | None = None
    if layout.catalogue_file.exists():
        catalogue = Catalogue.from_json(json.loads(layout.catalogue_file.read_text("utf-8")))
    incomplete: list[str] = []
    limitations = [
        "Pilot only: eight symbols, selected months; the universe demo is PILOT_NOT_SURVIVOR_COMPLETE "
        "and is not research evidence.",
        "Lifecycle table covers four verified P2 cases only; it is not a global lifecycle catalogue.",
        "Klines carry no spread, depth or price-impact data.",
        "Rows are UNSCREENED: no Shariah screening is applied or implied.",
    ]
    blocked = False
    if len(verified) != len(required):
        blocked = True
        incomplete.append(f"{len(required) - len(verified)} required pilot files are not "
                          "checksum-verified in the raw store")
    if quarantined:
        blocked = True
        incomplete.append(f"{len(quarantined)} file(s) quarantined: " + ", ".join(quarantined))
    for name in ("gap_ledger.csv", "lifecycle_events.csv", "resample_crosscheck.json",
                 "pilot_content_manifest.json", "universe_membership_pilot.csv"):
        if not (artifacts / name).exists():
            incomplete.append(f"artifact missing: {name}")
            blocked = True
    cross = artifacts / "resample_crosscheck.json"
    if cross.exists():
        status = json.loads(cross.read_text("utf-8")).get("status")
        if status != "MATCH":
            blocked = True
            incomplete.append(f"resample cross-check status is {status}")
    lifecycle = artifacts / "lifecycle_events.csv"
    if lifecycle.exists():
        with lifecycle.open(encoding="utf-8", newline="") as handle:
            seen = {r["exchange_symbol"]: r for r in csv.DictReader(handle)}
        for (pred, succ), expected in P2_GAP_FIELDS.items():
            row = seen.get(succ, {})
            actual = {k: int(row[k]) if row.get(k) else None for k in expected}
            if actual != expected:
                blocked = True
                incomplete.append(f"{pred}->{succ} gap fields {actual} differ from P2 {expected}")
    head_file = layout.content_manifests / "head_observations.json"
    if head_file.exists():
        for obs in json.loads(head_file.read_text("utf-8"))["observations"]:
            if obs["status"] != 404:
                limitations.append(f"HEAD {obs['url']} returned {obs['status']}, expected 404")
    else:
        incomplete.append("HEAD-only observations not recorded")
        blocked = True
    manifest_path = artifacts / "pilot_content_manifest.json"
    if manifest_path.exists():
        not_official = sorted(f["file"] for f in json.loads(manifest_path.read_text("utf-8"))["files"]
                              if f.get("checksum_provenance") != "OFFICIAL_FETCH")
        if not_official:
            blocked = True
            incomplete.append("checksum provenance is not OFFICIAL_FETCH for: " + ", ".join(not_official))
    cat_status = catalogue.status if catalogue else "BLOCKED"
    if catalogue is None:
        incomplete.append("catalogue command has not been run")
    elif cat_status == "BLOCKED":
        limitations.append("Catalogue BLOCKED: listing age is UNKNOWN; survivor-aware P3b blocked.")
    before_tests, after_tests = parse_test_output(baseline), parse_test_output(after)
    if after_tests is None:
        incomplete.append("post-change test run not recorded yet (.tmp/p3a1_after_tests.txt)")
    # --- P3a.1: terminal candle policy, registry, fail-closed, T12-T18
    terminal_path = artifacts / "terminal_candle_crosscheck.json"
    terminal_files: dict[str, Any] = {}
    if terminal_path.exists():
        for entry in json.loads(terminal_path.read_text("utf-8"))["files"]:
            terminal_files[entry["file"]] = {
                "decision": entry["decision"], "result": entry["result"],
                "terminal_event_status": entry.get("terminal_event_status", ""),
            }
    expected_terminal = {"AMBUSDT-1d-2025-02.zip", "ALPACAUSDT-1d-2025-05.zip",
                         "RNDRUSDT-1d-2024-07.zip"}
    terminal_ok = (set(terminal_files) == expected_terminal and all(
        v["decision"] == "ACCEPTED" and v["terminal_event_status"] == "VERIFIED_BY_ANNOUNCEMENT"
        for v in terminal_files.values()))
    if not terminal_ok:
        blocked = True
        incomplete.append("not all three terminal files are ACCEPTED with VERIFIED_BY_ANNOUNCEMENT")
    registry = ExclusionRegistry.load()
    fail_closed = False
    unresolved = 0
    if catalogue is not None and catalogue.status == "VERIFIED":
        flagged = {f["symbol"] for f in detect_candidates_v2(catalogue.symbols, registry)}
        verdicts = {s: registry.classify_for_universe(s, flagged) for s in flagged}
        unresolved = sum(1 for v in verdicts.values()
                         if v is not None and v.category == "UNRESOLVED_CLASSIFICATION")
        fail_closed = unresolved > 0 and all(
            registry.classify_for_universe(s, flagged) is not None
            for s in flagged if s not in registry.cleared)
    pilot_catalogue_ok = bool(catalogue and catalogue.status == "VERIFIED" and all(
        catalogue.pilot_listings.get(s, {}).get("present_in_listing") for s in
        ("BTCUSDT", "ETHUSDT", "AMBUSDT", "ALPACAUSDT", "RNDRUSDT", "RENDERUSDT", "FRONTUSDT",
         "SLFUSDT")))
    t_run = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/research", "-q", "-p", "no:cacheprovider", "-k",
         "t12 or t13 or t14 or t15 or t16 or t17 or t18"],
        cwd=repo, capture_output=True, text=True, check=False)
    t_passed = re.search(r"(\d+) passed", t_run.stdout)
    t_ok = t_run.returncode == 0 and bool(t_passed) and int(t_passed[1]) >= 7  # type: ignore[index]
    if not t_ok:
        incomplete.append("T12-T18 did not all pass")
    reconstructed = sorted(p.name for p in layout.root.rglob("*.RECONSTRUCTED"))
    if reconstructed:
        limitations.append(
            "Checksum companions of three quarantined files were lost locally; they were "
            "reconstructed from download-time verification (run-log 'stored' event + unchanged "
            "SHA-256), not re-fetched: " + ", ".join(reconstructed))
    evidence_path = artifacts / "registry_evidence.json"
    if evidence_path.exists():
        not_retrieved = sorted({e["url"] for e in json.loads(evidence_path.read_text("utf-8"))[
            "evidence"] if e["status"] != 200 or not e["needles_found"]})
        if not_retrieved:
            limitations.append(
                f"{len(not_retrieved)} registry evidence pages could not be retrieved (Binance WAF "
                "HTTP 202, size cap or HTTP 403); those entries cite URLs found by search only.")
    if unresolved:
        limitations.append(f"{unresolved} detector-flagged symbols are UNRESOLVED_CLASSIFICATION "
                           "and ineligible (fail closed) until a human promotes or clears them.")
    if blocked:
        data_status = "BLOCKED"
    elif cat_status != "VERIFIED" or len(limitations) > 4:
        data_status = "PASSED_WITH_LIMITATIONS"
    else:
        data_status = "PASSED"
    known = sorted(KNOWN_FAILURES)
    unchanged = bool(before_tests and after_tests and
                     before_tests["failed_ids"] == after_tests["failed_ids"] == known)
    if data_status == "BLOCKED":
        readiness = "BLOCKED_BY_DATA"
    elif cat_status != "VERIFIED" or not pilot_catalogue_ok:
        readiness = "BLOCKED_BY_CATALOGUE"
    elif not (t_ok and terminal_ok and fail_closed and unchanged):
        readiness = "BLOCKED_BY_DATA"
        incomplete.append("P3b readiness conditions unmet (tests, terminal files, fail-closed or "
                          "failing-test set)")
    else:
        readiness = "READY"
    limitations.append("The 4 known test failures are technical debt and do not block: "
                       + ", ".join(known))
    pages = catalogue.pages if catalogue else 0
    return {
        "data_pilot_status": data_status,
        "catalogue_status": cat_status,
        "p3b_readiness": readiness,
        "head_sha": git_value(repo, "rev-parse", "HEAD"),
        "branch": git_value(repo, "branch", "--show-current"),
        "bytes_downloaded_total": cumulative_bytes(layout),
        "bytes_used_p3a1_registry_cap": cumulative_bytes(layout, "registry"),
        "listing_pages": pages,
        "files_verified": len(verified),
        "files_quarantined": len(quarantined),
        "terminal_candle_policy": {"version": TERMINAL_CANDLE_POLICY, "files": terminal_files},
        "exclusion_registry_version": registry.version,
        "fail_closed_in_force": fail_closed,
        "unresolved_classification_count": unresolved,
        "t12_t18_pass": t_ok,
        "tests_before": {k: before_tests[k] for k in ("passed", "failed")} if before_tests
        else {"passed": 0, "failed": 0},
        "tests_after": {k: after_tests[k] for k in ("passed", "failed")} if after_tests
        else {"passed": 0, "failed": 0},
        "known_failure_unchanged": unchanged,
        "limitations": limitations,
        "incomplete_steps": incomplete,
    }
