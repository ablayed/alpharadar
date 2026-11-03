"""P3b-3 handlers (``--scope p3b3``): validate | build | diagnose | verify. Fully offline: every
affected file is already in quarantine, and nothing is downloaded."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .catalogue import Catalogue
from .halt_build import (
    build_v3,
    daily_defects_csv,
    evaluate_all,
    resolution_csv,
    select_targets,
)
from .inventory import read_inventory
from .rowpolicy import RECOVERED, RowOutcome
from .selection import diagnose
from .store import Layout, canonical_json, write_atomic

FROZEN_FILES = (
    "data/research/universe/universe_membership_v1.parquet",
    "data/research/universe/universe_membership_v2.parquet",
    "data/research/manifests/content/dataset_candles_1h_v2.json",
    "data/research/manifests/content/dataset_candles_1d_archive.json",
    "src/research/history/exclusions_v2.json",
)
HOURLY_PLAN = Path("data/research/inventory/hourly_plan_files.json")
P3B1_QUARANTINE = Path("artifacts/p3b1/quarantined_files.csv")
P3B2_CATEGORIES = Path("artifacts/p3b2/quarantine_categories.csv")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frozen_snapshot(layout: Layout) -> dict[str, Any]:
    """Hashes of everything that must not change: universes, v2 manifest, exclusions, v2 files."""
    files = {p: _sha(Path(p)) for p in FROZEN_FILES if Path(p).exists()}
    v2_root = layout.dataset_dir("candles_1h_v2")
    listing = sorted((str(p.relative_to(v2_root)), p.stat().st_size) for p in
                     v2_root.glob("symbol=*/year=*/month=*/part.parquet"))
    return {"files": files, "candles_1h_v2_partitions": len(listing),
            "candles_1h_v2_listing_sha256": hashlib.sha256(json.dumps(listing).encode()).hexdigest()}


def _inputs(layout: Layout) -> tuple[list[str], list[str], dict[tuple[str, str], str]]:
    plan = set(json.loads(HOURLY_PLAN.read_text("utf-8"))) if HOURLY_PLAN.exists() else set()
    with P3B1_QUARANTINE.open(encoding="utf-8", newline="") as handle:
        frozen = {row["file"] for row in csv.DictReader(handle)}
    hourly, daily = select_targets(layout, plan, frozen)
    last: dict[tuple[str, str], str] = {}
    for r in read_inventory(layout):
        key = (r["symbol"], r["interval"])
        last[key] = max(last.get(key, ""), r["month"])
    return hourly, daily, last


def cmd_validate(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    snapshot = artifacts / "frozen_inputs.json"
    if not snapshot.exists():  # taken before anything is built
        write_atomic(snapshot, canonical_json(frozen_snapshot(layout)))
    hourly, daily, last = _inputs(layout)
    outcomes = evaluate_all(layout, hourly)
    write_atomic(artifacts / "row_policy_resolution.csv", resolution_csv(outcomes, last))
    categories: dict[str, str] = {}
    if P3B2_CATEGORIES.exists():
        with P3B2_CATEGORIES.open(encoding="utf-8", newline="") as handle:
            categories = {r["file"]: r["category"] for r in csv.DictReader(handle)}
    write_atomic(artifacts / "daily_defects_unchanged.csv", daily_defects_csv(layout, daily, categories))
    counts = Counter(o.outcome for o in outcomes)
    reasons = Counter(o.reason for o in outcomes if o.outcome != RECOVERED)
    print(f"hourly re-evaluated={len(outcomes)} {dict(counts)} still_quarantined_reasons="
          f"{dict(reasons)} markers={sum(o.markers for o in outcomes)} daily_unchanged={len(daily)}")
    return 0


def cmd_build(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    from .pipeline import gap_ledger_csv

    hourly, _, last = _inputs(layout)
    outcomes = evaluate_all(layout, hourly)
    write_atomic(artifacts / "row_policy_resolution.csv", resolution_csv(outcomes, last))
    result = build_v3(layout, outcomes)
    write_atomic(artifacts / "gap_ledger_v3.csv", gap_ledger_csv(result.ledger))
    rate = result.cross_mismatch_days / result.cross_compared if result.cross_compared else None
    write_atomic(artifacts / "recovered_crosscheck.json", canonical_json({
        "scope": "complete UTC days inside recovered months vs the official 1d row",
        "days_compared": result.cross_compared, "days_with_mismatch": result.cross_mismatch_days,
        "mismatch_rate": rate, "p3b2_baseline_rate": 337 / 418661,
        "mismatch_counts_by_field": dict(sorted(result.cross_fields.items())),
        "ohlc_and_trade_count": "exact", "volume_relative_tolerance": 1e-9,
        "first_50_examples": result.cross_examples, "note": "reported, never fixed"}))
    write_atomic(artifacts / "dataset_hashes.json", canonical_json({
        "candles_1h_v3": result.dataset_hash_v3,
        "candles_1h_partial_observations": result.dataset_hash_obs,
        "rows_v2": result.rows_v2, "rows_recovered": result.rows_recovered,
        "rows_v3": result.rows_v2 + result.rows_recovered,
        "partial_observations": result.observations}))
    print(json.dumps({"candles_1h_v3": result.dataset_hash_v3,
                      "candles_1h_partial_observations": result.dataset_hash_obs,
                      "rows_recovered": result.rows_recovered, "observations": result.observations,
                      "rows_v3": result.rows_v2 + result.rows_recovered}, indent=2))
    print(f"recovered_months={len(result.recovered_months)} copied_partitions={result.copied_partitions} "
          f"crosscheck_days={result.cross_compared} mismatch_days={result.cross_mismatch_days}")
    return 0


def _resolution(artifacts: Path) -> list[dict[str, str]]:
    with (artifacts / "row_policy_resolution.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def cmd_diagnose(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    rows = _resolution(artifacts)
    recovered = {(r["symbol"], r["period"]) for r in rows if r["outcome"] == RECOVERED}
    report = diagnose(layout, recovered)
    write_atomic(artifacts / "selection_diagnostic.json", canonical_json(report))
    by_year: dict[str, dict[str, int]] = defaultdict(lambda: {"recovered": 0, "residual": 0,
                                                              "rows_recovered": 0})
    for r in rows:
        year = r["period"][:4]
        if r["outcome"] == RECOVERED:
            by_year[year]["recovered"] += 1
            by_year[year]["rows_recovered"] += int(r["rows_kept"])
        else:
            by_year[year]["residual"] += 1
    residual_symbols = Counter(r["symbol"] for r in rows if r["outcome"] != RECOVERED)
    recovered_symbols = Counter(r["symbol"] for r in rows if r["outcome"] == RECOVERED)
    obs_manifest = json.loads((layout.content_manifests / "dataset_candles_1h_partial_observations.json"
                               ).read_text("utf-8"))
    write_atomic(artifacts / "recovery_report.json", canonical_json({
        "by_year": dict(sorted(by_year.items())),
        "residual_by_reason": dict(sorted(Counter(r["reason"] for r in rows
                                                   if r["outcome"] != RECOVERED).items())),
        "residual_by_symbol_top20": residual_symbols.most_common(20),
        "recovered_by_symbol_top20": recovered_symbols.most_common(20),
        "recovered_symbol_months": len(recovered),
        "partial_observations": obs_manifest["row_count"],
        "complete_hours_recovered": sum(int(r["rows_kept"]) for r in rows),
        "note": "residual files violate a hard invariant (close before open, overlap, duration, "
                "open off grid) and stay quarantined"}))
    cmp = report["comparison"]
    print(f"symbol_months={report['symbol_months_total']} recovered={cmp['recovered_symbol_months']} "
          f"calendar_months_matched={cmp['calendar_months_matched']}")
    return 0


def cmd_verify(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    from .verify_p3b3 import compute_p3b3_verdict

    repo = Path.cwd()
    verdict = compute_p3b3_verdict(layout, artifacts, repo, repo / ".tmp" / "p3b3_baseline_tests.txt",
                                   repo / ".tmp" / "p3b3_after_tests.txt")
    out = Path(args.out) if args.out else artifacts / "P3B3_VERDICT.json"
    write_atomic(out, canonical_json(verdict))
    print(json.dumps({"status": verdict["status"], "universe_v2_unchanged":
                      verdict["universe_v2_unchanged"]}, sort_keys=True))
    return 0 if verdict["status"] in ("PASSED", "PASSED_WITH_LIMITATIONS") else 1


__all__ = ["RowOutcome", "cmd_build", "cmd_diagnose", "cmd_validate", "cmd_verify", "sys",
           "Catalogue"]
