"""P3b-4 handlers (``--scope p3b4``): validate | build | diagnose | verify. Fully offline: every
affected file is already in quarantine, and nothing is downloaded."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .cli_p3b3 import frozen_snapshot
from .halt_build import (
    PRICE_FIELDS,
    accounting_summary,
    analyse_symbol,
    build_v4,
    disputed_rows,
    evaluate_systemic,
    mismatch_summary,
    residual_files,
    scan_context,
    signatures_report,
    systemic_breakdown,
    systemic_resolution_csv,
)
from .hourly_build import read_symbol_rows
from .lifecycle import iso_ms
from .pipeline import gap_ledger_csv
from .rowpolicy import DEFAULT_K, SYSTEMIC
from .store import Layout, canonical_json, write_atomic, write_partitions

P3B3_RESOLUTION = Path("artifacts/p3b3/row_policy_resolution.csv")
PRICE_DISPUTED_COLUMNS = ("symbol", "utc_day", "field", "hourly_value", "official_value",
                          "abs_diff", "rel_diff", "category", "cohort", "quality_flag")


def _k(args: argparse.Namespace) -> int:
    return int(args.k) if getattr(args, "k", 0) else DEFAULT_K


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_snapshot_v3(layout: Layout) -> dict[str, Any]:
    """P3b-3 frozen inputs plus candles_1h_v3 (partition listing and manifest)."""
    base = frozen_snapshot(layout)
    v3_root = layout.dataset_dir("candles_1h_v3")
    listing = sorted((str(p.relative_to(v3_root)), p.stat().st_size) for p in
                     v3_root.glob("symbol=*/year=*/month=*/part.parquet"))
    base["candles_1h_v3_partitions"] = len(listing)
    base["candles_1h_v3_listing_sha256"] = hashlib.sha256(json.dumps(listing).encode()).hexdigest()
    base["files"]["data/research/manifests/content/dataset_candles_1h_v3.json"] = _sha_file(
        layout.content_manifests / "dataset_candles_1h_v3.json")
    base["files"]["data/research/manifests/content/dataset_candles_1h_partial_observations.json"] = \
        _sha_file(layout.content_manifests / "dataset_candles_1h_partial_observations.json")
    return base


def cmd_validate(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    snapshot = artifacts / "frozen_inputs.json"
    if not snapshot.exists():  # taken before anything is built
        write_atomic(snapshot, canonical_json(frozen_snapshot_v3(layout)))
    names = residual_files(P3B3_RESOLUTION)
    context = scan_context(layout, names, _k(args))
    outcomes = evaluate_systemic(layout, names, context)
    write_atomic(artifacts / "signatures.json", canonical_json({
        "k": context.k, "files_scanned": len(names), "signatures": signatures_report(context)}))
    write_atomic(artifacts / "systemic_resolution.csv", systemic_resolution_csv(outcomes))
    write_atomic(artifacts / "systemic_breakdown.json", canonical_json(systemic_breakdown(outcomes)))
    recovered = [o for o in outcomes if o.outcome == SYSTEMIC]
    print(f"residual files={len(outcomes)} recovered_systemic={len(recovered)} "
          f"still={len(outcomes) - len(recovered)} "
          f"rows_rejected={sum(len(o.rejected) for o in outcomes)}")
    return 0


def cmd_build(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    names = residual_files(P3B3_RESOLUTION)
    context = scan_context(layout, names, _k(args))
    outcomes = evaluate_systemic(layout, names, context)
    write_atomic(artifacts / "systemic_resolution.csv", systemic_resolution_csv(outcomes))
    result = build_v4(layout, outcomes)
    write_atomic(artifacts / "gap_ledger_v4.csv", gap_ledger_csv(result.ledger))
    write_atomic(artifacts / "dataset_hashes.json", canonical_json({
        "candles_1h_v4": result.dataset_hash_v4,
        "candles_1h_rejected_rows": result.dataset_hash_rejected,
        "rows_v3": result.rows_v3, "rows_recovered": result.rows_recovered,
        "rows_v4": result.rows_v3 + result.rows_recovered, "rows_rejected": result.rows_rejected}))
    print(json.dumps({"candles_1h_v4": result.dataset_hash_v4,
                      "candles_1h_rejected_rows": result.dataset_hash_rejected,
                      "rows_recovered": result.rows_recovered, "rows_rejected": result.rows_rejected,
                      "rows_v4": result.rows_v3 + result.rows_recovered}, indent=2))
    print(f"recovered_months={len(result.recovered_months)} "
          f"copied_partitions={result.copied_partitions}")
    return 0


def _months(path: Path, outcome: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["outcome"] == outcome:
                out[r["symbol"]].add(r["period"])
    return out


def _disputed_csv(rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=PRICE_DISPUTED_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({
            "symbol": r["exchange_symbol"], "utc_day": iso_ms(r["open_time_utc"])[:10],
            "field": r["field"], "hourly_value": repr(r["hourly_value"]),
            "official_value": repr(r["official_value"]), "abs_diff": repr(r["abs_diff"]),
            "rel_diff": repr(r["rel_diff"]), "category": r["category"], "cohort": r["cohort"],
            "quality_flag": r["quality_flag"]})
    return buffer.getvalue().encode("utf-8")


def _count(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for r in rows:
        out[str(r[key])] += 1
    return dict(sorted(out.items()))


MISMATCH_COLUMNS = ("cohort", "symbol", "utc_day", "category", "price_fields", "volume_fields",
                    "explained_exactly", "contains_partial_session_candle")


def _mismatch_days_csv(days: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=MISMATCH_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for d in sorted(days, key=lambda x: (x["cohort"], x["symbol"], x["day"])):
        writer.writerow({
            "cohort": d["cohort"], "symbol": d["symbol"], "utc_day": iso_ms(d["day"])[:10],
            "category": d["category"],
            "price_fields": ";".join(f for f in PRICE_FIELDS if f in d["diffs"]),
            "volume_fields": ";".join(f for f in d["diffs"] if f not in PRICE_FIELDS),
            "explained_exactly": d["explained_exactly"],
            "contains_partial_session_candle": d["contains_partial_session_candle"]})
    return buffer.getvalue().encode("utf-8")


def _by_date(days: list[dict[str, Any]], top: int = 12) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for cohort in sorted({d["cohort"] for d in days}):
        counts: dict[str, int] = defaultdict(int)
        for d in days:
            if d["cohort"] == cohort:
                counts[iso_ms(d["day"])[:10]] += 1
        out[cohort] = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top])
    return out


def cmd_diagnose(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    """Cross-check the P3b-3 and P3b-4 recovered days against the official 1d rows and classify
    every mismatching day (diagnostic only; nothing is fixed)."""
    p3b3 = _months(P3B3_RESOLUTION, "RECOVERED_WITH_MARKERS")
    p3b4 = _months(artifacts / "systemic_resolution.csv", SYSTEMIC)
    compared: dict[str, int] = defaultdict(int)
    days: list[dict[str, Any]] = []
    accounting: list[dict[str, Any]] = []
    for symbol in sorted(set(p3b3) | set(p3b4)):
        cohorts = {c: m[symbol] for c, m in (("P3B3_RECOVERED", p3b3), ("P3B4_RECOVERED", p3b4))
                   if symbol in m}
        observations = read_symbol_rows(layout, "candles_1h_partial_observations", symbol)
        rejected = read_symbol_rows(layout, "candles_1h_rejected_rows", symbol)
        res = analyse_symbol(layout, symbol, cohorts, observations, rejected)
        for cohort, n in res["compared"].items():
            compared[cohort] += n
        days.extend(res["mismatch_days"])
        accounting.extend(res["accounting"])
    summary = mismatch_summary(days, dict(compared))
    acct = accounting_summary(accounting)
    unexplained = [d for d in days if d["category"] != "a" or d["explained_exactly"] is not True]
    unexplained += [{"cohort": a["cohort"], "symbol": a["symbol"], "day": a["day"],
                     "diffs": a["unexplained"], "unexplained": a["unexplained"], "category": "a"}
                    for a in accounting if a["testable"] and not a["explained_exactly"]]
    disputed = disputed_rows(unexplained)
    write_atomic(artifacts / "price_disputed_days.csv", _disputed_csv(disputed))
    write_atomic(artifacts / "mismatch_days.csv", _mismatch_days_csv(days))
    table = write_partitions(layout, "price_disputed_days", disputed, prune=True)
    write_atomic(artifacts / "mismatch_breakdown.json", canonical_json({
        "scope": "complete UTC days inside recovered months vs the official 1d row; categories: "
                 "a = same UTC day as a partial observation or rejected row, b = a missing hour "
                 "in the previous or next UTC day, c = neither; reported, never fixed",
        "cohorts": summary, "top_utc_dates_by_mismatching_days": _by_date(days),
        "accounting_of_observation_and_rejected_row_days": acct,
        "price_disputed": {
            "rows": len(disputed),
            "days": len({(r["exchange_symbol"], r["open_time_utc"]) for r in disputed}),
            "by_category": _count(disputed, "category"), "by_field": _count(disputed, "field"),
            "by_cohort": _count(disputed, "cohort"), "dataset_hash": table["dataset_hash"]},
        "p3b2_baseline_rate": 337 / 418661}))
    print(json.dumps({"cohorts": {c: (summary[c]["days_compared"], summary[c]["days_with_mismatch"])
                                  for c in summary}, "price_disputed_rows": len(disputed)}))
    return 0


def cmd_verify(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    from .verify_p3b4 import compute_p3b4_verdict

    repo = Path.cwd()
    verdict = compute_p3b4_verdict(layout, artifacts, repo, repo / ".tmp" / "p3b4_baseline_tests.txt",
                                   repo / ".tmp" / "p3b4_after_tests.txt")
    out = Path(args.out) if args.out else artifacts / "P3B4_VERDICT.json"
    write_atomic(out, canonical_json(verdict))
    print(json.dumps({"status": verdict["status"],
                      "frozen_inputs_unchanged": verdict["frozen_inputs_unchanged"]}, sort_keys=True))
    return 0 if verdict["status"] in ("PASSED", "PASSED_WITH_LIMITATIONS") else 1
