"""P3b-2 command handlers: plan-hourly | download-hourly | reconcile, and validate / build /
universe / verify with ``--scope p3b2``. Network commands are dry-runs unless ``--execute``."""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .archive import (
    MAX_REQUESTS_PER_SECOND,
    ArchiveFile,
    BodyCapExceeded,
    BudgetedClient,
    BudgetExceeded,
    TransferError,
    Transport,
)
from .catalogue import Catalogue, ExclusionRegistry
from .corporate import (
    candidates,
    candidates_csv,
    corporate_csv,
    corporate_rows,
    evidence_json,
    evidence_sources,
)
from .evidence import fetch_evidence
from .hourly_build import HourlyBuild, resolution_rows, run_build_hourly
from .hourly_plan import (
    hourly_items,
    preflight,
    reconciliation_items,
    reproduce_plan,
    spell_files,
    staged_plan,
)
from .inventory import LATEST_COMPLETE_MONTH, classify_symbols, read_inventory
from .p3b1 import (
    DEFAULT_NS,
    infos_from_inventory,
    membership,
    membership_parquet,
    read_membership,
    with_inventory,
)
from .partial import (
    Finding,
    categories_csv,
    inspect_live,
    inspect_quarantine,
)
from .pipeline import PlanItem, run_download
from .plans import p3b2_plan
from .store import Layout, RunLog, canonical_json, cumulative_bytes, write_atomic
from .universe_v2 import (
    UNIVERSE_V2_PARQUET,
    bars_v2,
    diff_csv,
    extra_spells,
    recovered_months,
    universe_diff,
)

TransportFactory = Callable[[], Transport]
BLOCK = ("download-hourly", "reconcile")
FROZEN_CSV = Path("artifacts/p3b1/quarantined_files.csv")
COMMITTED_PLAN = Path("artifacts/p3b1/p3b2_plan.json")
MIN_INTERVAL = 1.0 / MAX_REQUESTS_PER_SECOND
RESERVE_CAP_BYTES = 12 * 1024 * 1024
WORKERS = 4
RESOLUTION_COLUMNS = ("file", "outcome", "evidence", "reconciled_against", "retrospective_label")


@dataclass
class Context:
    layout: Layout
    inventory: list[dict[str, Any]]
    membership_v1: list[dict[str, Any]]
    files: dict[str, list[str]]
    a_items: list[PlanItem]
    meta: dict[str, dict[str, Any]]
    findings: list[Finding]
    b_items: list[PlanItem]
    c_items: list[PlanItem]
    c_fetches: list[dict[str, str]]
    recovery_items: list[PlanItem]
    last_months: dict[tuple[str, str], str]
    windows: dict[str, list[tuple[str, str]]]
    frozen: list[str] = field(default_factory=list)


def _client(layout: Layout, command: str, max_bytes: int, factory: TransportFactory,
            ) -> tuple[BudgetedClient, RunLog]:
    log = RunLog(layout, command)
    client = BudgetedClient(factory(), max_bytes, spent_before=cumulative_bytes(layout, BLOCK),
                            sink=log, retries=5, min_interval=MIN_INTERVAL,
                            reserve_cap=RESERVE_CAP_BYTES)
    return client, log


def _catalogue(layout: Layout, inventory: list[dict[str, Any]]) -> Catalogue:
    catalogue = Catalogue.from_json(json.loads(layout.catalogue_file.read_text("utf-8")))
    return with_inventory(catalogue, inventory)


def _context(layout: Layout) -> Context:
    inventory = read_inventory(layout)
    membership_v1 = read_membership(layout)
    files = spell_files(membership_v1, inventory, 100)
    a_items, meta = hourly_items(files, inventory)
    last: dict[tuple[str, str], str] = {}
    for r in inventory:
        key = (r["symbol"], r["interval"])
        last[key] = max(last.get(key, ""), r["month"])
    raw_dir = layout.root / "raw" / "binance" / "spot" / "monthly" / "klines"
    findings = inspect_quarantine(FROZEN_CSV, layout.quarantine, last, raw_dir)
    existing = {i.file.filename for i in a_items}
    b_items, b_meta, c_items, fetches = reconciliation_items(findings, inventory, existing)
    meta.update(b_meta)
    by_key = {(r["symbol"], r["interval"], r["month"]): r for r in inventory}
    frozen = [f.file for f in findings]
    recovery = []
    for f in findings:
        item = PlanItem(ArchiveFile(f.symbol, f.interval, f.period), "GET",
                        "re-examine a previously quarantined file")
        recovery.append(item)
        row = by_key.get((f.symbol, f.interval, f.period))
        if row is not None:
            meta.setdefault(item.file.filename, row)
    plan = p3b2_plan(membership_v1, inventory, (100,))["by_n"]["100"]["window_list"]
    windows: dict[str, list[tuple[str, str]]] = {}
    for w in plan:
        windows.setdefault(w["symbol"], []).append((w["first_month"], w["last_month"]))
    return Context(layout, inventory, membership_v1, files, a_items, meta, findings, b_items,
                   c_items, fetches, recovery, last, windows, frozen)


def _build_items(ctx: Context) -> list[PlanItem]:
    seen: dict[str, PlanItem] = {}
    for item in [*ctx.a_items, *ctx.b_items, *ctx.recovery_items]:
        seen.setdefault(item.file.filename, item)
    for item in ctx.c_items:
        if ctx.layout.raw_zip(item.file).exists():
            seen.setdefault(item.file.filename, item)
    for name in _live_1m(ctx):
        seen.setdefault(name.file.filename, name)
    return sorted(seen.values(), key=lambda i: i.sort_key)


def _live_1m(ctx: Context) -> list[PlanItem]:
    """1m months already present locally (from earlier reconcile runs), for any symbol."""
    root = ctx.layout.root / "raw" / "binance" / "spot" / "monthly" / "klines"
    out: list[PlanItem] = []
    for path in sorted(root.glob("*/1m/*.zip")):
        stem = path.name[:-4]
        out.append(PlanItem(ArchiveFile(stem.split("-")[0], "1m", stem[-7:]), "GET", "1m"))
    return out


def _gate(ctx: Context, args: argparse.Namespace, artifacts: Path) -> dict[str, Any]:
    gate = preflight(ctx.a_items, ctx.b_items, ctx.c_items, ctx.meta,
                     spent=cumulative_bytes(ctx.layout, BLOCK), cap_bytes=args.max_bytes)
    write_atomic(artifacts / "preflight.json", canonical_json(gate))
    return gate


def cmd_plan_hourly(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    ctx = _context(layout)
    repro = reproduce_plan(ctx.membership_v1, ctx.inventory, COMMITTED_PLAN, n=100)
    write_atomic(artifacts / "plan_reproduction.json", canonical_json(repro))
    if not repro["match"]:
        print("STOP: the recomputed N=100 plan does not equal the committed plan "
              f"({repro['recomputed_sha256']} != {repro['committed_sha256']})", file=sys.stderr)
        return 4
    write_atomic(artifacts / "quarantine_categories.csv", categories_csv(ctx.findings))
    gate = _gate(ctx, args, artifacts)
    out = Path(args.out) if args.out else artifacts / "download_plan_hourly.json"
    write_atomic(out, canonical_json({
        "n": 100, "plan_reproduction": repro, "preflight": gate,
        "categories": dict(sorted(Counter(f.category for f in ctx.findings).items())),
        "reconciliation_1m_fetches": ctx.c_fetches,
        "files": {"spell_1h": len(ctx.a_items), "reconciliation_1h": len(ctx.b_items),
                  "reconciliation_1m": len(ctx.c_items)}}))
    write_atomic(layout.root / "inventory" / "hourly_plan_files.json", canonical_json(
        [i.file.filename for i in [*ctx.a_items, *ctx.b_items]]))
    if not gate["fits"]:
        write_atomic(artifacts / "staged_plan.json", canonical_json(
            staged_plan(ctx.a_items, ctx.b_items, ctx.c_items, ctx.meta,
                        spent=gate["bytes_already_spent_in_block"], limit=gate["preflight_limit_bytes"])))
    print(json.dumps({k: gate[k] for k in (
        "a_spell_files", "a_spell_bytes_exact", "b_reconciliation_1h_files",
        "b_reconciliation_1h_bytes_exact", "c_reconciliation_1m_files",
        "c_reconciliation_1m_bytes_upper_bound", "total_bytes", "fits", "requests",
        "minimum_duration_hours_at_5_rps")}, indent=2))
    print(f"plan reproduction: match={repro['match']} sha256={repro['recomputed_sha256']}")
    print("categories:", dict(sorted(Counter(f.category for f in ctx.findings).items())))
    return 0 if gate["fits"] else 3


def cmd_download_hourly(args: argparse.Namespace, layout: Layout, artifacts: Path,
                        factory: TransportFactory) -> int:
    ctx = _context(layout)
    repro = reproduce_plan(ctx.membership_v1, ctx.inventory, COMMITTED_PLAN, n=100)
    if not repro["match"]:
        print("STOP: plan reproduction mismatch", file=sys.stderr)
        return 4
    gate = _gate(ctx, args, artifacts)
    if not gate["fits"]:
        write_atomic(artifacts / "staged_plan.json", canonical_json(
            staged_plan(ctx.a_items, ctx.b_items, ctx.c_items, ctx.meta,
                        spent=gate["bytes_already_spent_in_block"], limit=gate["preflight_limit_bytes"])))
        print("BLOCKED_BUDGET: pre-flight exceeds the limit; nothing is downloaded. "
              "See staged_plan.json.", file=sys.stderr)
        return 3
    items = [*ctx.a_items, *ctx.b_items]
    if not args.execute:
        print("DRY RUN (no network). First URLs:")
        for item in items[:4]:
            print(f"  GET {item.file.url}\n  GET {item.file.checksum_url}")
        print(f"... {len(items)} objects, {2 * len(items)} requests, exact bytes "
              f"{gate['a_spell_bytes_exact'] + gate['b_reconciliation_1h_bytes_exact']} "
              f"of cap {args.max_bytes}; min {gate['minimum_duration_hours_at_5_rps']} h at 5 req/s")
        return 0
    expected = {n: (m["etag"], m["size_bytes"]) for n, m in ctx.meta.items()
                if m["interval"] != "1d"}
    client, log = _client(layout, "download-hourly", args.max_bytes, factory)
    try:
        report = run_download(layout, client, items, log, expected, progress_every=500,
                              workers=args.workers or WORKERS)
    except (BudgetExceeded, TransferError) as exc:
        print(f"ABORTED: {exc} (verified files are kept; rerun the same command to resume)",
              file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("INTERRUPTED: rerun the same command to resume", file=sys.stderr)
        return 130
    log.log("download_done", session_bytes=client.session_spent, requests=client.requests)
    print(f"downloaded={len(report.downloaded)} skipped_verified={len(report.skipped_verified)} "
          f"skipped_quarantined={len(report.skipped_quarantined)} quarantined={len(report.quarantined)} "
          f"missing={len(report.missing)} changed={len(report.changed)} "
          f"bytes_this_run={client.session_spent} cumulative={cumulative_bytes(layout, BLOCK)}")
    return 1 if report.quarantined or report.missing else 0


def _live_names(ctx: Context) -> list[str]:
    wanted = {i.file.filename for i in [*ctx.a_items, *ctx.b_items, *ctx.recovery_items]}
    if not ctx.layout.quarantine.exists():
        return []
    return sorted(p.name for p in ctx.layout.quarantine.iterdir()
                  if (p / "reason.json").exists() and p.name in wanted)


def cmd_reconcile(args: argparse.Namespace, layout: Layout, artifacts: Path,
                  factory: TransportFactory) -> int:
    ctx = _context(layout)
    live = inspect_live(_live_names(ctx), layout.quarantine, ctx.last_months)
    _, _, c_items, fetches = reconciliation_items(live, ctx.inventory, set())
    c_items = [i for i in c_items if not layout.raw_zip(i.file).exists()]
    spent = cumulative_bytes(layout, BLOCK)
    upper = len(c_items) * (8 * 1024 * 1024 + 128 + 1024) + 3 * 200_000
    if not args.execute:
        print("DRY RUN (no network). 1m months allowed by partial_session_policy_v1 "
              "(a shortened 1h candle, or a 1d candle shorter than 1h):")
        for item in c_items:
            print(f"  GET {item.file.url}  [{next((f['reason'] for f in fetches if f['file'] == item.file.filename), '')}]")
        print("  + 3 corporate-action evidence pages (200 kB cap each)")
        print(f"upper-bound bytes {upper}; block bytes already spent {spent}; cap {args.max_bytes}")
        return 0
    if spent + upper > args.max_bytes:
        print("BLOCKED_BUDGET: reconciliation fetches would exceed the cap", file=sys.stderr)
        return 3
    client, log = _client(layout, "reconcile", args.max_bytes, factory)
    results: list[dict[str, Any]] = []
    try:
        report = run_download(layout, client, c_items, log, None, workers=args.workers or WORKERS)
        by_file = {f["file"]: f for f in fetches}
        for item in c_items:
            name = item.file.filename
            status = ("DOWNLOADED" if name in report.downloaded else
                      "MISSING" if name in report.missing else
                      "QUARANTINED" if name in report.quarantined else "ALREADY_PRESENT")
            size = layout.raw_zip(item.file).stat().st_size if layout.raw_zip(item.file).exists() else 0
            results.append({**by_file.get(name, {"file": name}), "status": status, "zip_bytes": size})
        fetched = fetch_evidence(client, evidence_sources())
    except (BudgetExceeded, BodyCapExceeded, TransferError) as exc:
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 2
    write_atomic(artifacts / "reconcile_1m_fetches.json", canonical_json(results))
    write_atomic(layout.root / "catalogue" / "p3b2_corporate_evidence.json", evidence_json(fetched))
    write_atomic(artifacts / "corporate_actions_evidence.json", evidence_json(fetched))
    log.log("reconcile_done", session_bytes=client.session_spent, fetches=len(results))
    print(f"1m fetches: {[(r['file'], r['status']) for r in results]}; evidence pages "
          f"{[(e['subject'], e['status']) for e in fetched]}; bytes_this_run={client.session_spent} "
          f"cumulative={cumulative_bytes(layout, BLOCK)}")
    return 0


def _validated(layout: Layout, write: bool) -> tuple[HourlyBuild, Context]:
    ctx = _context(layout)
    catalogue = _catalogue(layout, ctx.inventory)
    items = _build_items(ctx)
    result = run_build_hourly(layout, items, ctx.meta, catalogue, ctx.windows, ctx.frozen,
                              write=write)
    return result, ctx


def cmd_validate(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    result, ctx = _validated(layout, write=False)
    rep = result.report
    live = Counter(f.category for f in inspect_live(_live_names(ctx), layout.quarantine,
                                                    ctx.last_months))
    print(f"verified={len(rep.verified)} quarantined={len(rep.quarantined)} missing={len(rep.missing)} "
          f"restored={len(rep.restored)} live_quarantine_categories={dict(sorted(live.items()))}")
    return 0 if not rep.missing else 1


def _series_bounds(layout: Layout) -> dict[str, tuple[int, int]]:
    import pyarrow.dataset as pds  # type: ignore[import-untyped]

    bounds: dict[str, tuple[int, int]] = {}
    for name in ("candles_1d_archive", "candles_1d_recovered"):
        root = layout.dataset_dir(name)
        if not root.exists():
            continue
        data = pds.dataset(root, format="parquet", partitioning="hive").to_table(
            columns=["exchange_symbol", "open_time_utc", "close_time_utc"]).to_pydict()
        for sym, o, c in zip(data["exchange_symbol"], data["open_time_utc"], data["close_time_utc"],
                             strict=True):
            lo, hi = bounds.get(sym, (o, c))
            bounds[sym] = (min(lo, o), max(hi, c))
    return bounds


def _csv_bytes(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def write_corporate(layout: Layout, ctx: Context, artifacts: Path) -> None:
    """Corporate actions and the candidate review list (derived, cheap, deterministic)."""
    ev_path = layout.root / "catalogue" / "p3b2_corporate_evidence.json"
    fetched = json.loads(ev_path.read_text("utf-8")) if ev_path.exists() else []
    corp = corporate_rows(layout, fetched)
    write_atomic(artifacts / "corporate_actions.csv", corporate_csv(corp))
    ended = {s for (s, iv), m in ctx.last_months.items() if iv == "1d" and m < LATEST_COMPLETE_MONTH}
    write_atomic(artifacts / "corporate_action_candidates.csv",
                 candidates_csv(candidates(_series_bounds(layout), ended)))


def cmd_build(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    from .pipeline import gap_ledger_csv

    result, ctx = _validated(layout, write=True)
    rep = result.report
    write_atomic(artifacts / "gap_ledger_hourly.csv", gap_ledger_csv(result.ledger))
    resolution = resolution_rows(layout, ctx.frozen, result, ctx.last_months)
    write_atomic(artifacts / "quarantine_resolution.csv", _csv_bytes(RESOLUTION_COLUMNS, resolution))
    cross = {"days_compared": result.cross_compared, "days_with_mismatch": result.cross_mismatch_days,
             "mismatch_counts_by_field": dict(sorted(result.cross_fields.items())),
             "resampled_days_without_official_row": result.cross_missing_official,
             "volume_relative_tolerance": 1e-9, "ohlc_and_trade_count": "exact",
             "first_50_examples": result.cross_examples,
             "note": "mismatches are reported, never fixed"}
    write_atomic(artifacts / "hourly_daily_crosscheck.json", canonical_json(cross))
    hours_expected = sum(w["hours_expected"] for w in result.windows)
    hours_present = sum(w["hours_present"] for w in result.windows)
    largest = sorted(result.gap_runs, key=lambda r: (-r["hours"], r["symbol"],
                                                    r["first_missing_open"]))[:25]
    write_atomic(artifacts / "coverage.json", canonical_json({
        "windows": len(result.windows), "hours_expected": hours_expected,
        "hours_present": hours_present, "hours_missing": hours_expected - hours_present,
        "gap_runs": len(result.gap_runs), "largest_gaps": largest, "crash_windows": result.crash,
        "by_window": result.windows,
        "note": "expected hours run from the first to the last candle present inside each window; "
                "missing hours are absent in the official archive and were not filled"}))
    write_corporate(layout, ctx, artifacts)
    write_atomic(artifacts / "dataset_hashes.json", canonical_json({
        "candles_1h_v2": result.dataset_hash_1h, "candles_1d_recovered": result.dataset_hash_recovered,
        "rows_1h": result.rows_1h, "rows_1d_recovered": result.rows_recovered}))
    outcome = Counter(r["outcome"] for r in resolution)
    print(json.dumps({"candles_1h_v2": result.dataset_hash_1h,
                      "candles_1d_recovered": result.dataset_hash_recovered,
                      "rows_1h": result.rows_1h, "rows_recovered": result.rows_recovered},
                     indent=2))
    print(f"verified={len(rep.verified)} quarantined={len(rep.quarantined)} missing={len(rep.missing)} "
          f"resolution={dict(sorted(outcome.items()))} crosscheck_days={result.cross_compared} "
          f"mismatch_days={result.cross_mismatch_days}")
    return 0 if not rep.missing else 1


def cmd_universe(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    ns = tuple(int(x) for x in str(args.n).split(",")) if args.n else DEFAULT_NS
    inventory = read_inventory(layout)
    catalogue = Catalogue.from_json(json.loads(layout.catalogue_file.read_text("utf-8")))
    registry = ExclusionRegistry.load()
    statuses = classify_symbols(catalogue, registry)
    infos = infos_from_inventory(inventory, statuses)
    rows = membership(infos, bars_v2(layout), registry.version, ns, scope="P3B2_POINT_IN_TIME")
    path = membership_parquet(layout, rows, ns, UNIVERSE_V2_PARQUET)
    v1 = read_membership(layout)
    diff = universe_diff(v1, rows, recovered_months(layout), ns)
    write_atomic(artifacts / "universe_v1_to_v2_diff.csv", diff_csv(diff))
    covered = spell_files(v1, inventory, 100)
    extra = extra_spells(rows, covered, inventory, ns)
    write_atomic(artifacts / "v2_extra_spells.json", canonical_json(extra))
    write_atomic(artifacts / "universe_v2_summary.json", canonical_json({
        "rows": len(rows), "version": "universe_membership_v2", "registry_version": registry.version,
        "changes_vs_v1": len(diff), "changes_by_cause": dict(sorted(
            Counter(d["cause"] for d in diff).items())),
        "changes_by_type": dict(sorted(Counter(d["change"] for d in diff).items())),
        "extra_spell_bytes": {n: v["extra_bytes_exact"] for n, v in extra["by_n"].items()}}))
    print(f"wrote {path}: {len(rows)} rows; changes vs v1: {len(diff)}")
    return 0


def spell_quarantine_breakdown(ctx: Context) -> dict[str, Any]:
    """What the files still quarantined among the planned 1h spell files look like, from their rows.

    Most carry an exchange halt marker: a shortened candle whose close is off the minute grid,
    often with zero trades. Under the brief's rule (close+1 on the finer grid) they cannot be
    reconciled and stay quarantined, so whole symbol-months are absent from candles_1h_v2.
    """
    layout = ctx.layout
    names = {i.file.filename for i in ctx.a_items}
    live = (sorted(p.name for p in layout.quarantine.iterdir()
                   if (p / "reason.json").exists() and p.name in names)
            if layout.quarantine.exists() else [])
    findings = inspect_live(live, layout.quarantine, ctx.last_months)
    by_year: Counter[str] = Counter()
    total_by_year: Counter[str] = Counter(i.file.period[:4] for i in ctx.a_items)
    rows_short = zero_trade = off_minute = on_minute = 0
    reasons: Counter[str] = Counter()
    hours_lost = 0
    categories: Counter[str] = Counter()
    for f in findings:
        by_year[f.period[:4]] += 1
        categories[f.category] += 1
        year, month = int(f.period[:4]), int(f.period[5:])
        days = (31 if month in (1, 3, 5, 7, 8, 10, 12) else 30 if month != 2
                else 29 if year % 4 == 0 else 28)
        hours_lost += days * 24
        for s in f.shortened:
            rows_short += 1
            zero_trade += int(s["trades"] == 0)
            if s["close_plus_1_on_minute"]:
                on_minute += 1
            else:
                off_minute += 1
        reason_file = layout.quarantine / f.file / "reason.json"
        reasons[json.loads(reason_file.read_text("utf-8"))["reason"]] += 1
    return {
        "planned_spell_files": len(ctx.a_items),
        "quarantined_spell_files": len(findings),
        "share": round(len(findings) / max(1, len(ctx.a_items)), 4),
        "by_year": {y: {"quarantined": by_year.get(y, 0), "planned": total_by_year[y],
                        "share": round(by_year.get(y, 0) / total_by_year[y], 4)}
                    for y in sorted(total_by_year)},
        "by_category": dict(sorted(categories.items())),
        "by_reason": dict(sorted(reasons.items())),
        "symbols_affected": len({f.symbol for f in findings}),
        "estimated_hours_absent": hours_lost,
        "shortened_rows_in_quarantined_files": rows_short,
        "of_which_zero_trades": zero_trade,
        "of_which_close_plus_1_on_minute_grid": on_minute,
        "of_which_close_plus_1_off_minute_grid": off_minute,
        "reading": "off-grid shortened candles mark exchange halts (zero-trade placeholders or "
                   "candles closed a fraction of a second early before missing hours); the files "
                   "stay quarantined under the unchanged rule and are not repaired",
    }


def cmd_verify(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    from .verify_p3b2 import compute_p3b2_verdict

    repo = Path.cwd()
    ctx = _context(layout)
    write_atomic(artifacts / "spell_quarantine_breakdown.json",
                 canonical_json(spell_quarantine_breakdown(ctx)))
    write_corporate(layout, ctx, artifacts)
    verdict = compute_p3b2_verdict(layout, artifacts, repo, repo / ".tmp" / "p3b2_baseline_tests.txt",
                                   repo / ".tmp" / "p3b2_after_tests.txt", ctx)
    out = Path(args.out) if args.out else artifacts / "P3B2_VERDICT.json"
    write_atomic(out, canonical_json(verdict))
    print(json.dumps({k: verdict[k] for k in ("status", "download_status", "reconciliation_status",
                                              "universe_v2_status")}, sort_keys=True))
    return 0 if verdict["status"] in ("PASSED", "PASSED_WITH_LIMITATIONS") else 1
