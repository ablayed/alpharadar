"""P3b-1 command handlers: inventory | plan-daily | download-daily | validate/build/universe/verify
with ``--scope p3b1``. Network commands are dry-runs unless ``--execute`` is passed."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .archive import (
    LISTING_ENDPOINT,
    MAX_REQUESTS_PER_SECOND,
    BudgetedClient,
    BudgetExceeded,
    Transport,
    TransferError,
)
from .catalogue import Catalogue, ExclusionRegistry, Lister, ListingBlocked, ListingPageCap
from .inventory import (
    assemble_inventory,
    classify_symbols,
    inventory_file,
    inventory_pages,
    inventory_summary,
    read_inventory,
    run_inventory,
)
from .p3b1 import (
    DEFAULT_NS,
    daily_gap_csv,
    infos_from_inventory,
    membership,
    membership_parquet,
    read_daily_bars,
    read_membership,
    run_build_daily,
    survivorship,
    with_inventory,
)
from .pipeline import PlanItem, run_download
from .plans import daily_plan, p3b2_plan, preflight, staged_plan, terminal_followups
from .store import Layout, RunLog, canonical_json, cumulative_bytes, write_atomic
from .verify_p3b1 import BLOCK_COMMANDS, compute_p3b1_verdict

TransportFactory = Callable[[], Transport]
MIN_INTERVAL = 1.0 / MAX_REQUESTS_PER_SECOND
INVENTORY_MAX_PAGES = 5000
RESERVE_CAP_BYTES = 8 * 1024 * 1024  # per in-flight request
DEFAULT_WORKERS = 4


def _client(layout: Layout, command: str, max_bytes: int, factory: TransportFactory,
            ) -> tuple[BudgetedClient, RunLog]:
    """Polite client: <=5 requests/s, exponential backoff on 429/5xx, cumulative byte budget."""
    log = RunLog(layout, command)
    client = BudgetedClient(factory(), max_bytes, spent_before=cumulative_bytes(layout, BLOCK_COMMANDS),
                            sink=log, retries=5, min_interval=MIN_INTERVAL,
                            reserve_cap=RESERVE_CAP_BYTES)
    return client, log


def _catalogue(layout: Layout) -> Catalogue:
    if not layout.catalogue_file.exists():
        raise SystemExit("catalogue missing: run the P3a catalogue first")
    return Catalogue.from_json(json.loads(layout.catalogue_file.read_text("utf-8")))


def _ns(args: argparse.Namespace) -> tuple[int, ...]:
    return tuple(int(x) for x in str(args.n).split(",")) if args.n else DEFAULT_NS


def _plan(layout: Layout) -> tuple[list[PlanItem], dict[str, dict[str, Any]], list[str],
                                    list[dict[str, Any]], dict[str, tuple[str, str]]]:
    catalogue = _catalogue(layout)
    registry = ExclusionRegistry.load()
    rows = read_inventory(layout)
    statuses = classify_symbols(catalogue, registry)
    eligible = {s for s, (st, _) in statuses.items() if st == "eligible"}
    items, meta, missing_terminal = daily_plan(rows, eligible)
    extra, extra_meta = terminal_followups(
        layout.quarantine, rows, {i.file.filename for i in items},
        layout.root / "inventory" / "terminal_followups.json")
    return [*items, *extra], {**meta, **extra_meta}, missing_terminal, rows, statuses


def cmd_inventory(args: argparse.Namespace, layout: Layout, artifacts: Path,
                  factory: TransportFactory) -> int:
    catalogue = _catalogue(layout)
    symbols = catalogue.usdt_symbols
    spent = cumulative_bytes(layout, BLOCK_COMMANDS)
    if not args.execute:
        print("DRY RUN (no network). For every USDT symbol in the catalogue, list (paginated, "
              "1000 keys/page):")
        print(f"  {LISTING_ENDPOINT}?list-type=2&delimiter=%2F&prefix=data/spot/monthly/klines/<SYMBOL>/1d/")
        print("  and the same for /1h/")
        print(f"symbols: {len(symbols)}; listing requests >= {2 * len(symbols)}; at 5 req/s "
              f"~{2 * len(symbols) / 5 / 60:.1f} min; estimated bytes ~25,000,000 of cap "
              f"{args.max_bytes} (already spent {spent})")
        return 0
    client, log = _client(layout, "inventory", args.max_bytes, factory)
    lister = Lister(client, max_pages=args.max_pages_raw or INVENTORY_MAX_PAGES)
    try:
        stats = run_inventory(layout, lister, symbols, log)
    except (BudgetExceeded, TransferError, ListingPageCap, ListingBlocked) as exc:
        log.log("aborted", error=str(exc))
        print(f"ABORTED: {exc} (partial parts are kept; rerun to resume)", file=sys.stderr)
        return 2
    rows = assemble_inventory(layout)
    statuses = classify_symbols(catalogue, ExclusionRegistry.load())
    summary = inventory_summary(rows, statuses, inventory_pages(layout))
    write_atomic(artifacts / "inventory_summary.json", canonical_json(summary))
    print(f"inventory: {stats} rows={len(rows)} bytes_this_run={client.session_spent} "
          f"cumulative={cumulative_bytes(layout, BLOCK_COMMANDS)}")
    return 0


def cmd_plan_daily(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    items, meta, missing_terminal, _, statuses = _plan(layout)
    spent = cumulative_bytes(layout, "inventory")
    gate = preflight(items, meta, listing_bytes_spent=spent, cap_bytes=args.max_bytes,
                     missing_terminal=missing_terminal)
    gate["eligible_symbols"] = sum(1 for st, _ in statuses.values() if st == "eligible")
    write_atomic(artifacts / "preflight.json", canonical_json(gate))
    out = Path(args.out) if args.out else artifacts / "download_plan_daily.json"
    stages = staged_plan(items, meta, args.max_bytes, spent)
    write_atomic(out, canonical_json({"preflight": gate, "stages": stages["stages"]}))
    write_atomic(layout.root / "inventory" / "daily_plan_files.json", canonical_json(
        [{"file": i.file.filename, "url": i.file.url} for i in items]))
    if not gate["fits_cap"]:
        write_atomic(artifacts / "staged_plan.json", canonical_json(stages))
    print(json.dumps({k: gate[k] for k in (
        "a_daily_files", "a_daily_bytes_exact", "b_terminal_1h_files", "b_terminal_1h_bytes_exact",
        "listing_bytes_already_spent", "total_bytes_exact", "headroom_bytes", "fits_cap",
        "requests_for_downloads", "minimum_duration_hours_at_5_rps")}, indent=2))
    return 0 if gate["fits_cap"] else 3


def cmd_download_daily(args: argparse.Namespace, layout: Layout, artifacts: Path,
                       factory: TransportFactory) -> int:
    items, meta, missing_terminal, _, _ = _plan(layout)
    spent = cumulative_bytes(layout, "inventory")
    gate = preflight(items, meta, listing_bytes_spent=spent, cap_bytes=args.max_bytes,
                     missing_terminal=missing_terminal)
    write_atomic(artifacts / "preflight.json", canonical_json(gate))
    if not gate["fits_cap"]:
        write_atomic(artifacts / "staged_plan.json",
                     canonical_json(staged_plan(items, meta, args.max_bytes, spent)))
        print("BLOCKED_BUDGET: exact pre-flight bytes exceed the cap; no ZIP will be downloaded. "
              "See staged_plan.json.", file=sys.stderr)
        return 3
    if not args.execute:
        print("DRY RUN (no network). First URLs:")
        for item in items[:5]:
            print(f"  GET {item.file.url}\n  GET {item.file.checksum_url}")
        print(f"... {len(items)} objects, {gate['requests_for_downloads']} requests, "
              f"exact bytes {gate['total_bytes_exact']} of cap {args.max_bytes}, "
              f"min {gate['minimum_duration_hours_at_5_rps']} h at 5 req/s")
        return 0
    expected = {name: (m["etag"], m["size_bytes"]) for name, m in meta.items()}
    client, log = _client(layout, "download-daily", args.max_bytes, factory)
    try:
        report = run_download(layout, client, items, log, expected, progress_every=500,
                              workers=args.workers or DEFAULT_WORKERS)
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
          f"bytes_this_run={client.session_spent} cumulative={cumulative_bytes(layout, BLOCK_COMMANDS)}")
    return 1 if report.quarantined or report.missing else 0


def _validated(layout: Layout, write: bool) -> tuple[Any, list[PlanItem], list[dict[str, Any]],
                                                      dict[str, tuple[str, str]]]:
    items, meta, _, rows, statuses = _plan(layout)
    catalogue = with_inventory(_catalogue(layout), rows)
    return run_build_daily(layout, items, meta, catalogue, rows, write=write), items, rows, statuses


def cmd_validate(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    result, items, _, _ = _validated(layout, write=False)
    rep = result.report
    print(f"planned={len(items)} verified={len(rep.verified)} quarantined={len(rep.quarantined)} "
          f"missing={len(rep.missing)} by_reason={result.quarantine_reasons}")
    return 0 if not rep.missing else 1


def _terminal_summary(result: Any) -> dict[str, Any]:
    entries = sorted(result.report.terminal, key=lambda t: t["file"])
    decisions = Counter(t["decision"] for t in entries)
    reasons = Counter(t.get("reason", "") for t in entries if t["decision"] != "ACCEPTED")
    status = Counter(t.get("terminal_event_status", "") for t in entries if t["decision"] == "ACCEPTED")
    return {
        "summary": {"accepted": decisions.get("ACCEPTED", 0),
                    "unverifiable": reasons.get("PARTIAL_TERMINAL_UNVERIFIABLE", 0),
                    "quarantined": decisions.get("QUARANTINED", 0),
                    "by_terminal_event_status": dict(sorted(status.items())),
                    "quarantine_reasons": dict(sorted(reasons.items()))},
        "files": [{"file": t["file"], "decision": t["decision"], "result": t["result"],
                   "terminal_event_status": t.get("terminal_event_status", ""),
                   "reason": t.get("reason", "")} for t in entries],
    }


def cmd_build(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    result, items, rows, _ = _validated(layout, write=True)
    write_atomic(artifacts / "gap_ledger_daily.csv", daily_gap_csv(result.ledger))
    write_atomic(artifacts / "terminal_files.json", canonical_json(_terminal_summary(result)))
    print(json.dumps({"candles_1d_archive": result.dataset_hash, "rows": result.rows,
                      "symbols": len(result.symbol_hashes)}, indent=2))
    rep = result.report
    print(f"planned={len(items)} verified={len(rep.verified)} quarantined={len(rep.quarantined)} "
          f"missing={len(rep.missing)} by_reason={result.quarantine_reasons}")
    return 0 if not rep.missing else 1


def cmd_universe(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    ns = _ns(args)
    rows = read_inventory(layout)
    catalogue = _catalogue(layout)
    registry = ExclusionRegistry.load()
    statuses = classify_symbols(catalogue, registry)
    infos = infos_from_inventory(rows, statuses)
    bars = read_daily_bars(layout)
    members = membership(infos, bars, registry.version, ns)
    path = membership_parquet(layout, members, ns)
    csv_bytes, summary = survivorship(members, rows, infos, bars, registry.version, ns)
    write_atomic(artifacts / "survivorship_by_month.csv", csv_bytes)
    write_atomic(artifacts / "survivorship_summary.json", canonical_json(summary))
    write_atomic(artifacts / "p3b2_plan.json", canonical_json(p3b2_plan(members, rows, ns)))
    print(f"wrote {path}: {len(members)} rows; eligible-ever symbols "
          f"{len({m['symbol'] for m in members if m['eligible']})}")
    return 0


def _quarantine_report(layout: Layout, artifacts: Path, plan_names: set[str]) -> None:
    """Every quarantined planned file with its reason, for review (nothing is repaired)."""
    import csv as _csv
    import io as _io

    buffer = _io.StringIO(newline="")
    writer = _csv.writer(buffer, lineterminator="\n")
    writer.writerow(["file", "reason", "detail", "companion_missing"])
    if layout.quarantine.exists():
        for folder in sorted(layout.quarantine.iterdir()):
            reason_file = folder / "reason.json"
            if folder.name in plan_names and reason_file.exists():
                r = json.loads(reason_file.read_text("utf-8"))
                writer.writerow([folder.name, r["reason"], r["detail"], r.get("companion_missing", "")])
    write_atomic(artifacts / "quarantined_files.csv", buffer.getvalue().encode("utf-8"))


def cmd_verify(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    repo = Path.cwd()
    plan_items: list[PlanItem] | None = None
    if inventory_file(layout).exists():
        plan_items = _plan(layout)[0]
        _quarantine_report(layout, artifacts, {i.file.filename for i in plan_items})
    verdict = compute_p3b1_verdict(layout, artifacts, repo, repo / ".tmp" / "p3b1_baseline_tests.txt",
                                   repo / ".tmp" / "p3b1_after_tests.txt", plan_items)
    out = Path(args.out) if args.out else artifacts / "P3B1_VERDICT.json"
    write_atomic(out, canonical_json(verdict))
    print(json.dumps({k: verdict[k] for k in ("status", "inventory_status", "daily_download_status",
                                              "universe_status")}, sort_keys=True))
    return 0 if verdict["status"] in ("PASSED", "PASSED_WITH_LIMITATIONS") else 1


__all__ = ["cmd_build", "cmd_download_daily", "cmd_inventory", "cmd_plan_daily", "cmd_universe",
           "cmd_validate", "cmd_verify", "read_membership"]
