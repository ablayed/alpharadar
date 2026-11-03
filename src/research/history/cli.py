"""P3a command line: plan | catalogue | download | validate | build | universe | verify.

Network-touching commands are dry-runs unless ``--execute`` is passed. The 50 MB budget is
shared across ``catalogue`` and ``download`` through the run logs.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .archive import (
    LISTING_ENDPOINT,
    TERMINAL_CANDLE_POLICY,
    BudgetedClient,
    BodyCapExceeded,
    BudgetExceeded,
    KLINES_PREFIX,
    HttpxTransport,
    Transport,
    TransferError,
)
from .catalogue import (
    REGISTRY_PATH,
    REGISTRY_V1_PATH,
    Catalogue,
    ExclusionRegistry,
    ListingPageCap,
    ListingBlocked,
    Lister,
    build_catalogue,
    detect_candidates_v2,
    parse_archive_objects,
    registry_diff_csv,
    review_csv_v2,
    MAX_LISTING_PAGES,
)
from .pipeline import (
    DELISTED_SYMBOLS,
    PILOT_SYMBOLS,
    gap_ledger_csv,
    lifecycle_csv,
    pilot_plan,
    plan_document,
    run_build,
    run_download,
    run_refetch_checksums,
    run_universe,
    run_validate,
)
from .evidence import EVIDENCE_SOURCES, fetch_evidence
from .store import Layout, RunLog, canonical_json, cumulative_bytes, write_atomic
from .verify import compute_p3b_plan, compute_verdict

DEFAULT_MAX_BYTES = 52_428_800
TransportFactory = Callable[[], Transport]


def _client(layout: Layout, command: str, max_bytes: int, factory: TransportFactory,
            ) -> tuple[BudgetedClient, RunLog]:
    log = RunLog(layout, command)
    before = cumulative_bytes(layout, command if command in ("registry", "checksums") else None)
    client = BudgetedClient(factory(), max_bytes, spent_before=before, sink=log)
    return client, log


def _load_catalogue(layout: Layout) -> Catalogue | None:
    if not layout.catalogue_file.exists():
        return None
    return Catalogue.from_json(json.loads(layout.catalogue_file.read_text("utf-8")))


def _require_pilot(args: argparse.Namespace) -> None:
    if not args.pilot:
        raise SystemExit("only --pilot scope is implemented in P3a (full universe is P3b)")


def _cmd_plan(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    _require_pilot(args)
    document = plan_document(pilot_plan())
    out = Path(args.out) if args.out else artifacts / "download_plan.json"
    write_atomic(out, canonical_json(document))
    print(f"wrote {out}: {document['get_file_count']} GET + {document['head_file_count']} HEAD, "
          f"~{document['estimated_bytes_total']} bytes")
    return 0


def _registry_months(layout: Layout) -> dict[str, tuple[str, str]]:
    path = layout.root / "catalogue" / "registry_evidence.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text("utf-8"))
    return {k: (v[0], v[1]) for k, v in data.get("archive_months", {}).items()}


def _refresh_exclusion_review(
    catalogue: Catalogue, artifacts: Path, layout: Layout
) -> list[dict[str, Any]]:
    registry = ExclusionRegistry.load()
    flagged: list[dict[str, Any]] = detect_candidates_v2(
        catalogue.symbols, registry, _registry_months(layout))
    write_atomic(artifacts / "exclusion_review.csv", review_csv_v2(flagged))
    v1 = json.loads(REGISTRY_V1_PATH.read_text("utf-8"))
    v2 = json.loads(REGISTRY_PATH.read_text("utf-8"))
    write_atomic(artifacts / "exclusions_v1_to_v2_diff.csv", registry_diff_csv(v1, v2, flagged))
    return flagged


def _cmd_catalogue(args: argparse.Namespace, layout: Layout, artifacts: Path,
                   factory: TransportFactory) -> int:
    spent = cumulative_bytes(layout)
    if not args.execute:
        print("DRY RUN (no network). Would list, with pagination (1000 keys/page):")
        print(f"  {LISTING_ENDPOINT}?list-type=2&delimiter=%2F&prefix=data/spot/monthly/klines/")
        print(f"  + per-symbol interval/month listings for {', '.join(PILOT_SYMBOLS)} and a "
              "20-symbol sample")
        print(f"estimated bytes: ~3,000,000 of budget {args.max_bytes}; already spent {spent}")
        return 0
    client, log = _client(layout, "catalogue", args.max_bytes, factory)
    try:
        catalogue = build_catalogue(client, pilot_symbols=PILOT_SYMBOLS,
                                    delisted_symbols=DELISTED_SYMBOLS, max_pages=args.max_pages)
    except (BudgetExceeded, TransferError, ListingPageCap) as exc:
        log.log("aborted", error=str(exc))
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 2
    log.log("catalogue_done", status=catalogue.status, pages=catalogue.pages,
            symbols=len(catalogue.symbols), session_bytes=client.session_spent)
    write_atomic(layout.catalogue_file, canonical_json(catalogue.to_json()))
    flagged = _refresh_exclusion_review(catalogue, artifacts, layout)
    summary = catalogue.to_json()
    for key in ("symbols", "sample_listings"):
        summary.pop(key)
    summary["pilot_earliest_archive_month"] = {
        s: catalogue.earliest_month(s) for s in PILOT_SYMBOLS}
    summary["pilot_listings"] = {
        s: {"present_in_listing": v.get("present_in_listing"),
            "available_intervals": v.get("available_intervals", [])}
        for s, v in catalogue.pilot_listings.items()}
    summary["detector_flagged_count"] = len(flagged)
    write_atomic(artifacts / "catalogue_summary.json", canonical_json(summary))
    print(f"catalogue {catalogue.status}: {len(catalogue.symbols)} symbols, "
          f"{len(catalogue.usdt_symbols)} USDT, {catalogue.pages} pages, "
          f"{client.session_spent} bytes this run")
    return 0


def _cmd_registry(args: argparse.Namespace, layout: Layout, artifacts: Path,
                  factory: TransportFactory) -> int:
    catalogue = _load_catalogue(layout)
    if catalogue is None or catalogue.status != "VERIFIED":
        print("registry sweep needs a VERIFIED persisted catalogue (no root re-listing required)",
              file=sys.stderr)
        return 1
    flagged = detect_candidates_v2(catalogue.symbols, ExclusionRegistry.load())
    symbols = sorted({f["symbol"] for f in flagged})
    spent = cumulative_bytes(layout, "registry")
    if not args.execute:
        print("DRY RUN (no network). Evidence pages (cap 200 kB each):")
        for source in EVIDENCE_SOURCES:
            print(f"  GET {source.url}")
        print(f"and {len(symbols)} single-page 1d archive listings, e.g. "
              f"{LISTING_ENDPOINT}?list-type=2&delimiter=%2F&prefix={KLINES_PREFIX}{symbols[0]}/1d/")
        print(f"estimated bytes: ~2,500,000 of cap {args.max_bytes}; registry runs spent {spent}")
        return 0
    client, log = _client(layout, "registry", args.max_bytes, factory)
    try:
        evidence = fetch_evidence(client, EVIDENCE_SOURCES)
        lister = Lister(client, max_pages=args.max_pages)
        months: dict[str, list[str]] = {}
        errors: dict[str, str] = {}
        for symbol in symbols:
            try:
                listing = lister.list(f"{KLINES_PREFIX}{symbol}/1d/")
            except ListingBlocked as exc:
                errors[symbol] = f"HTTP {exc.status}"
                continue
            found = sorted(parse_archive_objects(listing.objects).get("1d", {}))
            if found:
                months[symbol] = [found[0], found[-1]]
    except (BudgetExceeded, BodyCapExceeded, TransferError) as exc:
        log.log("aborted", error=str(exc))
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 2
    payload = {"archive_months": months, "evidence": evidence, "listing_errors": errors,
               "pages": lister.pages}
    write_atomic(layout.root / "catalogue" / "registry_evidence.json", canonical_json(payload))
    write_atomic(artifacts / "registry_evidence.json", canonical_json(payload))
    log.log("registry_done", session_bytes=client.session_spent, symbols=len(symbols))
    print(f"registry sweep: {len(symbols)} symbols, {len(evidence)} evidence pages, "
          f"{client.session_spent} bytes this run (cumulative registry bytes "
          f"{cumulative_bytes(layout, 'registry')} of {args.max_bytes})")
    return 0


def _cmd_checksums(args: argparse.Namespace, layout: Layout, factory: TransportFactory) -> int:
    _require_pilot(args)
    from .pipeline import reconstructed_files

    pending = reconstructed_files(layout, pilot_plan())
    if not args.execute:
        print("DRY RUN (no network). Would fetch the official companions of:")
        for item in pending:
            print(f"  GET {item.file.checksum_url}")
        print(f"estimated bytes: {len(pending) * 700} of cap {args.max_bytes}")
        return 0
    client, log = _client(layout, "checksums", args.max_bytes, factory)
    try:
        report = run_refetch_checksums(layout, client, pilot_plan(), log)
    except (BudgetExceeded, TransferError) as exc:
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 2
    print(f"replaced={report.replaced} failed={report.failed} bytes={client.session_spent}")
    return 1 if report.failed else 0


def _cmd_download(args: argparse.Namespace, layout: Layout, factory: TransportFactory) -> int:
    _require_pilot(args)
    items = pilot_plan()
    if not args.execute:
        document = plan_document(items)
        print("DRY RUN (no network). URLs:")
        for entry in document["files"]:
            for url in entry["urls"]:
                print(f"  {entry['mode']} {url}")
        print(f"estimated bytes: {document['estimated_bytes_total']} "
              f"(budget {args.max_bytes}, already spent {cumulative_bytes(layout)})")
        return 0
    client, log = _client(layout, "download", args.max_bytes, factory)
    try:
        report = run_download(layout, client, items, log)
    except (BudgetExceeded, TransferError) as exc:
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 2
    log.log("download_done", session_bytes=client.session_spent)
    print(f"downloaded={len(report.downloaded)} skipped_verified={len(report.skipped_verified)} "
          f"quarantined={len(report.quarantined)} missing={len(report.missing)} "
          f"bytes={client.session_spent}")
    return 1 if report.quarantined or report.missing else 0


def _head_observations(layout: Layout) -> dict[str, int]:
    path = layout.content_manifests / "head_observations.json"
    if not path.exists():
        return {}
    return {o["url"]: o["status"] for o in json.loads(path.read_text("utf-8"))["observations"]}


def _cmd_validate(args: argparse.Namespace, layout: Layout) -> int:
    _require_pilot(args)
    log = RunLog(layout, "validate")
    report = run_validate(layout, pilot_plan(), log, _load_catalogue(layout))
    print(f"verified={len(report.verified)} quarantined={len(report.quarantined)} "
          f"missing={len(report.missing)} restored={report.restored}")
    return 0 if report.ok else 1


def _cmd_build(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    _require_pilot(args)
    catalogue = _load_catalogue(layout)
    if catalogue is not None and catalogue.status == "VERIFIED":
        _refresh_exclusion_review(catalogue, artifacts, layout)  # offline; registry may change
    result = run_build(layout, pilot_plan(), catalogue, _head_observations(layout))
    write_atomic(artifacts / "gap_ledger.csv", gap_ledger_csv(result.ledger))
    write_atomic(artifacts / "lifecycle_events.csv", lifecycle_csv(result.lifecycle))
    write_atomic(artifacts / "resample_crosscheck.json", canonical_json(result.crosscheck))
    write_atomic(artifacts / "terminal_candle_crosscheck.json", canonical_json({
        "policy": TERMINAL_CANDLE_POLICY, "files": result.terminal}))
    write_atomic(artifacts / "pilot_content_manifest.json", canonical_json({
        "datasets": result.dataset_hashes,
        "files": sorted(result.file_manifests, key=lambda m: m["file"]),
        "head_observations": [{"status": s, "url": u} for u, s in sorted(result.head.items())],
        "missing": result.missing,
        "quarantined": result.quarantined,
    }))
    print(json.dumps(result.dataset_hashes, indent=2, sort_keys=True))
    print(f"crosscheck={result.crosscheck['status']} gap_mismatches={result.gap_mismatches} "
          f"missing={len(result.missing)} quarantined={len(result.quarantined)}")
    return 1 if (result.missing or result.quarantined or result.gap_mismatches) else 0


def _cmd_universe(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    _require_pilot(args)
    data = run_universe(layout, _load_catalogue(layout), ExclusionRegistry.load(), top_n=args.top_n)
    out = Path(args.out) if args.out else artifacts / "universe_membership_pilot.csv"
    write_atomic(out, data)
    print(f"wrote {out} (PILOT_NOT_SURVIVOR_COMPLETE)")
    return 0


def _cmd_verify(args: argparse.Namespace, layout: Layout, artifacts: Path) -> int:
    _require_pilot(args)
    repo = Path.cwd()
    write_atomic(artifacts / "p3b_plan.json",
                 canonical_json(compute_p3b_plan(_load_catalogue(layout), ExclusionRegistry.load())))
    verdict = compute_verdict(layout, pilot_plan(), artifacts, repo,
                              repo / ".tmp" / "p3a2_baseline_tests.txt",
                              repo / ".tmp" / "p3a2_after_tests.txt")
    out = Path(args.out) if args.out else artifacts / "P3A_VERDICT.json"
    write_atomic(out, canonical_json(verdict))
    print(json.dumps({k: verdict[k] for k in ("data_pilot_status", "catalogue_status",
                                              "p3b_readiness")}, sort_keys=True))
    return 0 if verdict["data_pilot_status"] != "BLOCKED" else 1


def main(argv: list[str] | None = None, *, transport_factory: TransportFactory | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.research.history.cli")
    parser.add_argument("command", choices=["plan", "catalogue", "registry", "checksums", "download", "validate",
                                            "build", "universe", "verify", "inventory",
                                            "plan-daily", "download-daily", "plan-hourly",
                                            "download-hourly", "reconcile", "diagnose"])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--scope", choices=["pilot", "p3b1", "p3b2", "p3b3", "p3b4"], default=None)
    parser.add_argument("--version", type=str, default="")
    parser.add_argument("--n", type=str, default="")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--execute", action="store_true",
                        help="perform network calls (default is a dry run)")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument("--max-pages", type=int, default=0)
    parser.add_argument("--root", type=Path, default=Path("data/research"))
    parser.add_argument("--artifacts", type=Path, default=None)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--k", type=int, default=0, help="P3b-4 signature threshold (default 20)")
    args = parser.parse_args(argv)
    scope = args.scope or ("pilot" if args.pilot else None)
    if scope == "pilot":
        args.pilot = True
    p3b4_command = scope == "p3b4"
    p3b3_command = scope == "p3b3"
    p3b2_command = (args.command in ("plan-hourly", "download-hourly", "reconcile")
                    or scope == "p3b2")
    p3b1_command = (args.command in ("inventory", "plan-daily", "download-daily")
                    or scope == "p3b1")
    layout = Layout(args.root)
    artifacts = args.artifacts or Path(
        "artifacts/p3b4" if p3b4_command else "artifacts/p3b3" if p3b3_command else "artifacts/p3b2" if p3b2_command else "artifacts/p3b1" if p3b1_command else "artifacts/p3a")
    args.max_pages_raw = args.max_pages
    args.max_pages = args.max_pages or MAX_LISTING_PAGES
    factory: TransportFactory = transport_factory or HttpxTransport
    handlers: dict[str, Callable[[], int]] = {
        "plan": lambda: _cmd_plan(args, layout, artifacts),
        "catalogue": lambda: _cmd_catalogue(args, layout, artifacts, factory),
        "registry": lambda: _cmd_registry(args, layout, artifacts, factory),
        "checksums": lambda: _cmd_checksums(args, layout, factory),
        "download": lambda: _cmd_download(args, layout, factory),
        "validate": lambda: _cmd_validate(args, layout),
        "build": lambda: _cmd_build(args, layout, artifacts),
        "universe": lambda: _cmd_universe(args, layout, artifacts),
        "verify": lambda: _cmd_verify(args, layout, artifacts),
    }
    if p3b4_command:
        from . import cli_p3b4 as s4

        p34_handlers: dict[str, Callable[[], int]] = {
            "validate": lambda: s4.cmd_validate(args, layout, artifacts),
            "build": lambda: s4.cmd_build(args, layout, artifacts),
            "diagnose": lambda: s4.cmd_diagnose(args, layout, artifacts),
            "verify": lambda: s4.cmd_verify(args, layout, artifacts),
        }
        if args.command not in p34_handlers:
            raise SystemExit(f"{args.command} does not support --scope p3b4")
        return p34_handlers[args.command]()
    if p3b3_command:
        from . import cli_p3b3 as r

        p33_handlers: dict[str, Callable[[], int]] = {
            "validate": lambda: r.cmd_validate(args, layout, artifacts),
            "build": lambda: r.cmd_build(args, layout, artifacts),
            "diagnose": lambda: r.cmd_diagnose(args, layout, artifacts),
            "verify": lambda: r.cmd_verify(args, layout, artifacts),
        }
        if args.command not in p33_handlers:
            raise SystemExit(f"{args.command} does not support --scope p3b3")
        return p33_handlers[args.command]()
    if p3b2_command:
        from . import cli_p3b2 as q

        p32_handlers: dict[str, Callable[[], int]] = {
            "plan-hourly": lambda: q.cmd_plan_hourly(args, layout, artifacts),
            "download-hourly": lambda: q.cmd_download_hourly(args, layout, artifacts, factory),
            "reconcile": lambda: q.cmd_reconcile(args, layout, artifacts, factory),
            "validate": lambda: q.cmd_validate(args, layout, artifacts),
            "build": lambda: q.cmd_build(args, layout, artifacts),
            "universe": lambda: q.cmd_universe(args, layout, artifacts),
            "verify": lambda: q.cmd_verify(args, layout, artifacts),
        }
        if args.command not in p32_handlers:
            raise SystemExit(f"{args.command} does not support --scope p3b2")
        return p32_handlers[args.command]()
    if p3b1_command:
        from . import cli_p3b1 as p

        p3_handlers: dict[str, Callable[[], int]] = {
            "inventory": lambda: p.cmd_inventory(args, layout, artifacts, factory),
            "plan-daily": lambda: p.cmd_plan_daily(args, layout, artifacts),
            "download-daily": lambda: p.cmd_download_daily(args, layout, artifacts, factory),
            "validate": lambda: p.cmd_validate(args, layout, artifacts),
            "build": lambda: p.cmd_build(args, layout, artifacts),
            "universe": lambda: p.cmd_universe(args, layout, artifacts),
            "verify": lambda: p.cmd_verify(args, layout, artifacts),
        }
        if args.command not in p3_handlers:
            raise SystemExit(f"{args.command} does not support --scope p3b1")
        return p3_handlers[args.command]()
    return handlers[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())
