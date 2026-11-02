"""P3b-1 tests: T26-T35 plus inventory, politeness and revision-flag checks. No network."""
from __future__ import annotations

import csv
import io
import json
import random
from pathlib import Path
from typing import Any

import pytest
from _p3a_helpers import (
    DAY,
    HOUR,
    FakeTransport,
    archive_payload,
    checksum_for,
    client_for,
    csv_bytes,
    kline_row,
    layout_at,
    make_zip,
    ms,
    plan,
)
from test_p3a_terminal import Fixture

from src.research.history import cli, inventory, p3b1, plans
from src.research.history import lifecycle as lc
from src.research.history import universe as un
from src.research.history.archive import (
    ArchiveFile,
    BudgetedClient,
    TransportResponse,
)
from src.research.history.catalogue import Catalogue, ExclusionRegistry, Lister
from src.research.history.pipeline import PlanItem, run_build, run_download
from src.research.history.store import Layout, RunLog, canonical_json, write_atomic

REG_VERSION = "exclusions_v2"


def inv_row(symbol: str, interval: str, month: str, *, size: int = 1000, checksum: int = 100,
            etag: str = "e", modified: str = "2025-01-01T00:00:00.000Z") -> dict[str, Any]:
    return {"symbol": symbol, "interval": interval, "month": month,
            "key": f"data/spot/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{month}.zip",
            "size_bytes": size, "etag": etag, "last_modified": modified, "has_checksum": True,
            "checksum_size_bytes": checksum, "inventory_run_id": "r1"}


def months(first: str, last: str) -> list[str]:
    return un.decision_months(first, last)


def daily_bars(first: str, last: str, volume: float) -> list[un.DailyBar]:
    out, t = [], ms(f"{first}T00:00:00")
    while t <= ms(f"{last}T00:00:00"):
        out.append(un.DailyBar(t, t + DAY - 1, volume))
        t += DAY
    return out


# --- T26: information boundary -------------------------------------------------------------

def _universe(rows: list[dict[str, Any]], statuses: dict[str, tuple[str, str]],
              bars: dict[str, list[un.DailyBar]], first: str, last: str) -> list[dict[str, Any]]:
    infos = p3b1.infos_from_inventory(rows, statuses)
    return p3b1.membership(infos, bars, REG_VERSION, (2, 3), first, last)


def _frozen(rows: list[dict[str, Any]], cutoff: str) -> str:
    return json.dumps([r for r in rows if r["decision_month"] <= cutoff], sort_keys=True)


def test_t26_nothing_after_m_changes_membership_up_to_m(monkeypatch: pytest.MonkeyPatch) -> None:
    syms = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"]
    base_inv = [inv_row(s, "1d", m) for s in syms for m in months("2023-01", "2024-12")]
    statuses = {s: ("eligible", "") for s in syms}
    statuses["DDDUSDT"] = ("unresolved", "UNRESOLVED_CLASSIFICATION")
    bars = {s: daily_bars("2023-01-01", "2024-12-31", 100.0 * (i + 1)) for i, s in enumerate(syms)}
    cutoff = "2024-06"
    baseline = _universe(base_inv, statuses, bars, "2024-01", "2024-12")
    assert len([r for r in baseline if r["decision_month"] <= cutoff]) > 0

    cut = un.month_start_ms(cutoff)
    # (a) later inventory / catalogue entries: new months, a brand-new symbol, a new last month
    inv_a = base_inv + [inv_row("AAAUSDT", "1d", m) for m in months("2025-01", "2026-10")]
    inv_a += [inv_row("NEWUSDT", "1d", m) for m in months("2024-09", "2024-12")]
    statuses_a = {**statuses, "NEWUSDT": ("eligible", "")}
    bars_a = {**bars, "NEWUSDT": daily_bars("2024-09-01", "2024-12-31", 1e9)}
    # (b) later candles: huge volume, deleted symbol months
    bars_b = {s: [un.DailyBar(b.open_time_ms, b.close_time_ms,
                              b.quote_volume * (1e6 if b.open_time_ms >= cut else 1))
                  for b in series if not (s == "CCCUSDT" and b.open_time_ms >= cut)]
              for s, series in bars.items()}
    # (c) later terminal events: a partial terminal candle after M, a new lifecycle event
    bars_c = {**bars, "BBBUSDT": [b for b in bars["BBBUSDT"] if b.open_time_ms < cut + 40 * DAY]
              + [un.DailyBar(cut + 40 * DAY, cut + 40 * DAY + 3 * HOUR - 1, 5.0, partial=True)]}
    extra = lc.SeedEvent("CCCUSDT", "FULL_SPOT_DELISTING", "CCC", "2024-09-01T00:00:00+00:00",
                         "2024-09-02T03:00:00+00:00", "https://example.invalid/x")
    monkeypatch.setattr(lc, "SEED_EVENTS", (*lc.SEED_EVENTS, extra))
    monkeypatch.setattr(p3b1, "SEED_EVENTS", (*lc.SEED_EVENTS, extra))
    # (d) later LastModified revisions of earlier files (row content unchanged)
    inv_d = [{**r, "last_modified": "2026-11-01T00:00:00.000Z", "etag": "revised"} for r in base_inv]

    expected = _frozen(baseline, cutoff)
    for label, (inv, st, bs) in {
        "a": (inv_a, statuses_a, bars_a), "b": (base_inv, statuses, bars_b),
        "c": (base_inv, statuses, bars_c), "d": (inv_d, statuses, bars),
    }.items():
        assert _frozen(_universe(inv, st, bs, "2024-01", "2024-12"), cutoff) == expected, label
    # sanity: later months do react to later data, so the test can fail
    assert _frozen(_universe(base_inv, statuses, bars_b, "2024-01", "2024-12"), "2024-12") != \
        _frozen(baseline, "2024-12")


def test_t26_last_archive_month_never_reaches_eligibility() -> None:
    inv = [inv_row("AAAUSDT", "1d", m) for m in months("2023-01", "2024-12")]
    st = {"AAAUSDT": ("eligible", "")}
    bars = {"AAAUSDT": daily_bars("2023-01-01", "2024-12-31", 10.0)}
    short = [r for r in inv if r["month"] <= "2024-03"]
    a = _universe(inv, st, bars, "2024-01", "2024-03")
    b = _universe(short, st, bars, "2024-01", "2024-03")  # the "last archive month" differs
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_t26_availability_lag_hides_the_last_day_before_the_decision() -> None:
    bars = {"AAAUSDT": daily_bars("2023-01-01", "2024-12-31", 10.0)}
    info = [un.SymbolInfo("AAAUSDT", "2023-01")]
    lagged = un.compute_membership(info, bars, ["2024-06"], availability_lag_ms=15 * 60_000)
    plain = un.compute_membership(info, bars, ["2024-06"])
    # the last daily bar closes at 23:59:59.999 and is known only 15 min later (after the
    # decision instant), so the window ends one slot earlier
    assert plain[0]["completeness_30d"] == repr(1.0) and lagged[0]["completeness_30d"] == repr(1.0)
    short = {"AAAUSDT": daily_bars("2023-01-01", "2024-05-30", 10.0)}  # 2024-05-31 absent
    assert un.compute_membership(info, short, ["2024-06"])[0]["completeness_30d"] == repr(29 / 30)
    assert un.compute_membership(info, short, ["2024-06"], availability_lag_ms=900_000)[0][
        "completeness_30d"] == repr(1.0)  # that day is not yet knowable under availability_v1


# --- T33 / T31: spell windows ---------------------------------------------------------------

def _members(symbol: str, spans: list[tuple[str, str]], n: int = 50) -> list[dict[str, Any]]:
    out = []
    for first, last in spans:
        for m in months(first, last):
            out.append({"symbol": symbol, "decision_month": m, f"in_top_{n}": True})
    return out


def _h1(symbol: str, first: str, last: str) -> list[dict[str, Any]]:
    return [inv_row(symbol, "1h", m, size=1000, checksum=100) for m in months(first, last)]


def test_t33_two_spells_give_two_windows_and_the_gap_is_not_downloaded() -> None:
    member_rows = _members("XUSDT", [("2020-01", "2020-03"), ("2022-01", "2022-02")])
    result = plans.p3b2_plan(member_rows, _h1("XUSDT", "2019-01", "2023-12"), (50,))["by_n"]["50"]
    windows = [(w["first_month"], w["last_month"]) for w in result["window_list"]]
    assert windows == [("2019-05", "2020-05"), ("2021-05", "2022-04")]
    assert result["spells"] == 2 and result["windows"] == 2 and result["files_1h"] == 13 + 12
    assert result["bytes_exact"] == 25 * (1000 + 100 + 1024)
    assert result["recommended_cap_bytes"] == int(result["bytes_exact"] * 1.25) + (
        1 if result["bytes_exact"] * 1.25 % 1 else 0)
    short = plans.p3b2_plan(member_rows, _h1("XUSDT", "2019-01", "2023-12"), (50,),
                            max_lookback_days=30, availability_buffer_days=30)["by_n"]["50"]
    assert short["window_list"][0]["first_month"] == "2019-11"  # lookback parameter respected


def test_t31_windows_merge_only_on_overlap_or_touch_and_clip_to_the_archive() -> None:
    assert plans.merge_windows([("2020-01", "2020-06"), ("2020-04", "2020-09")]) == [
        ("2020-01", "2020-09")]
    assert plans.merge_windows([("2020-01", "2020-03"), ("2020-04", "2020-06")]) == [
        ("2020-01", "2020-06")]  # touching
    assert plans.merge_windows([("2020-01", "2020-03"), ("2020-06", "2020-08")]) == [
        ("2020-01", "2020-03"), ("2020-06", "2020-08")]  # gap kept
    assert plans.spells(["2020-01", "2020-02", "2020-04"]) == [("2020-01", "2020-02"),
                                                               ("2020-04", "2020-04")]
    assert plans.clip_window(("2019-01", "2020-12"), ["2019-06", "2019-07", "2021-01"]) == (
        "2019-06", "2019-07")
    # fixture inventory: archive starts 2020-03; the window (2020-06 +/- lookback/pad) is clipped
    rows = _h1("XUSDT", "2020-03", "2020-12")
    out = plans.p3b2_plan(_members("XUSDT", [("2020-06", "2020-06")]), rows, (50,))["by_n"]["50"]
    assert out["window_list"] == [{"symbol": "XUSDT", "first_month": "2020-03",
                                   "last_month": "2020-08", "files": 6}]
    assert out["bytes_exact"] == 6 * 2124


# --- T27 / T34: pre-flight gate ---------------------------------------------------------------

def _fixture_root(tmp_path: Path, symbols: dict[str, tuple[str, str]]) -> Layout:
    """A catalogue plus a part-file inventory for tiny fake symbols (1d months first..last)."""
    layout = layout_at(tmp_path)
    cat = Catalogue("VERIFIED", "x", symbols=sorted(symbols), usdt_symbols=sorted(symbols))
    write_atomic(layout.catalogue_file, canonical_json(cat.to_json()))
    for symbol, (first, last) in symbols.items():
        parts = {"symbol": symbol, "inventory_run_id": "r1", "pages": 2, "intervals": {
            "1d": [{k: v for k, v in inv_row(symbol, "1d", m, size=40_000).items()
                    if k not in ("symbol", "interval", "inventory_run_id")}
                   for m in months(first, last)],
            "1h": [{k: v for k, v in inv_row(symbol, "1h", m, size=40_000).items()
                    if k not in ("symbol", "interval", "inventory_run_id")}
                   for m in months(first, last)]}}
        write_atomic(layout.root / "inventory" / "parts" / f"{symbol}.json", canonical_json(parts))
    rows = inventory.assemble_inventory(layout)
    summary = inventory.inventory_summary(rows, inventory.classify_symbols(
        cat, ExclusionRegistry.load()), 4)
    write_atomic(tmp_path / "art" / "inventory_summary.json", canonical_json(summary))
    return layout


def test_t27_and_t34_budget_stop_before_any_zip_and_status_split(tmp_path: Path) -> None:
    layout = _fixture_root(tmp_path, {"AAAUSDT": ("2024-01", "2024-12"),
                                      "BBBUSDT": ("2024-01", "2024-06")})
    art = tmp_path / "art"

    def boom() -> FakeTransport:
        raise AssertionError("no transport may be created when the pre-flight gate fails")

    argv = ["--scope", "p3b1", "--root", str(layout.root), "--artifacts", str(art),
            "--max-bytes", "100000"]
    assert cli.main(["plan-daily", *argv]) == 3
    assert cli.main(["download-daily", *argv, "--execute"], transport_factory=boom) == 3
    staged = json.loads((art / "staged_plan.json").read_text())
    assert staged["stages"][0]["stage"] == "1d_2024" and staged["stages"][0]["files"] == 18
    pre = json.loads((art / "preflight.json").read_text())
    assert pre["fits_cap"] is False and pre["a_daily_files"] == 18
    # 18 daily files + the final-month 1h file of each of the two ended series
    assert pre["b_terminal_1h_files"] == 2
    assert pre["total_bytes_exact"] == 20 * (40_000 + 100 + 1024) + pre["listing_bytes_already_spent"]
    assert pre["requests_for_downloads"] == 40

    from src.research.history.verify_p3b1 import compute_p3b1_verdict

    verdict = compute_p3b1_verdict(layout, art, Path.cwd(), tmp_path / "none", tmp_path / "none", None)
    assert (verdict["inventory_status"], verdict["daily_download_status"],
            verdict["universe_status"], verdict["status"]) == (
        "PASSED", "BLOCKED_BUDGET", "NOT_BUILT", "BLOCKED_BUDGET")
    assert not list(layout.root.rglob("*.zip"))  # nothing downloaded


def test_t27_a_fitting_plan_passes_the_gate(tmp_path: Path) -> None:
    layout = _fixture_root(tmp_path, {"AAAUSDT": ("2024-01", "2024-03")})
    argv = ["--scope", "p3b1", "--root", str(layout.root), "--artifacts", str(tmp_path / "art"),
            "--max-bytes", "10000000"]
    assert cli.main(["plan-daily", *argv]) == 0
    assert not (tmp_path / "art" / "staged_plan.json").exists()


def test_terminal_1h_months_are_planned_only_for_series_that_ended_early() -> None:
    rows = ([inv_row("ENDEDUSDT", "1d", m) for m in months("2024-01", "2025-03")]
            + [inv_row("ENDEDUSDT", "1h", m) for m in months("2024-01", "2025-03")]
            + [inv_row("LIVEUSDT", "1d", m) for m in months("2024-01", "2026-10")]
            + [inv_row("LIVEUSDT", "1h", m) for m in months("2024-01", "2026-10")])
    items, _, missing = plans.daily_plan(rows, {"ENDEDUSDT", "LIVEUSDT"})
    h1 = [i.file.filename for i in items if i.file.interval == "1h"]
    assert h1 == ["ENDEDUSDT-1h-2025-03.zip"] and missing == []
    assert sum(1 for i in items if i.file.interval == "1d") == 15 + 34


# --- T35 -------------------------------------------------------------------------------------------

def test_t35_changed_object_is_flagged_and_still_checksum_verified(tmp_path: Path) -> None:
    items = plan(("AAAUSDT", "1d", "2024-02"), ("AAAUSDT", "1d", "2024-03"))
    files = {}
    for item in items:
        zip_bytes, checksum = archive_payload(item.file)
        files[item.file.url] = zip_bytes
        files[item.file.checksum_url] = checksum.encode()
    bad_item = items[1]  # the changed object also fails its own checksum
    files[bad_item.file.checksum_url] = checksum_for(b"other").encode()
    layout = layout_at(tmp_path)
    expected = {i.file.filename: ("old-etag", 123) for i in items}
    transport = FakeTransport(files, etags={i.file.url: "new-etag" for i in items})
    log = RunLog(layout, "download-daily")
    report = run_download(layout, client_for(transport), items, log, expected)
    assert sorted(report.changed) == sorted(i.file.filename for i in items)
    assert report.downloaded == [items[0].file.filename]  # changed but genuine: stored
    assert report.quarantined == [bad_item.file.filename]  # changed and wrong: quarantined
    events = [json.loads(line) for line in log.path.read_text().splitlines()]
    flags = [e["flag"] for e in events if e["event"] == "object_changed_since_inventory"]
    assert flags == ["OBJECT_CHANGED_SINCE_INVENTORY"] * 2


def test_unchanged_objects_are_not_flagged(tmp_path: Path) -> None:
    items = plan(("AAAUSDT", "1d", "2024-02"))
    zip_bytes, checksum = archive_payload(items[0].file)
    files = {items[0].file.url: zip_bytes, items[0].file.checksum_url: checksum.encode()}
    layout = layout_at(tmp_path)
    expected = {items[0].file.filename: ("same", len(zip_bytes))}
    report = run_download(layout, client_for(FakeTransport(files, etags={items[0].file.url: "same"})),
                          items, RunLog(layout, "d"), expected)
    assert report.changed == [] and report.downloaded == [items[0].file.filename]


# --- T28: resume ---------------------------------------------------------------------------------

def _p3b1_world(tmp_path: Path, name: str) -> tuple[Layout, list[PlanItem], dict[str, dict[str, Any]],
                                                    Catalogue, list[dict[str, Any]]]:
    specs = [(s, "1d", m) for s in ("AAAUSDT", "BBBUSDT") for m in months("2024-01", "2024-04")]
    items = plan(*specs)
    meta = {i.file.filename: inv_row(i.file.symbol, "1d", i.file.period, modified="2025-01-05T00:00:00.000Z")
            for i in items}
    cat = Catalogue("VERIFIED", "x")
    cat.inventory_last = {"AAAUSDT": {"1d": "2024-04"}, "BBBUSDT": {"1d": "2024-04"}}
    return layout_at(tmp_path, name), items, meta, cat, list(meta.values())


def _manifests(layout: Layout) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(layout.content_manifests.glob("*.json"))}


def test_t28_resume_after_a_random_interruption_matches_an_uninterrupted_run(tmp_path: Path) -> None:
    clean, items, meta, cat, inv = _p3b1_world(tmp_path, "clean")
    files: dict[str, bytes] = {}
    for item in items:
        zip_bytes, checksum = archive_payload(item.file)
        files[item.file.url] = zip_bytes
        files[item.file.checksum_url] = checksum.encode()
    run_download(clean, client_for(FakeTransport(files)), items, RunLog(clean, "download-daily"))
    reference = p3b1.run_build_daily(clean, items, meta, cat, inv)

    k = random.Random(2024).randrange(1, 2 * len(items) - 1)
    broken = layout_at(tmp_path, "broken")
    flaky = FakeTransport(files, fail_after_gets=k)
    with pytest.raises(Exception, match="transfer failed"):
        run_download(broken, client_for(flaky), items, RunLog(broken, "download-daily"))
    done = sum(1 for i in items if broken.raw_zip(i.file).exists())
    healthy = FakeTransport(files)
    report = run_download(broken, client_for(healthy), items, RunLog(broken, "download-daily"))
    assert len(report.skipped_verified) == done
    assert healthy.gets == 2 * (len(items) - done)  # verified files were not fetched again
    resumed = p3b1.run_build_daily(broken, items, meta, cat, inv)

    assert resumed.dataset_hash == reference.dataset_hash and resumed.symbol_hashes == reference.symbol_hashes
    assert _manifests(clean) == _manifests(broken)
    again = p3b1.run_build_daily(broken, items, meta, cat, inv)  # idempotent rebuild
    assert again.dataset_hash == reference.dataset_hash and _manifests(clean) == _manifests(broken)


# --- T29 -------------------------------------------------------------------------------------------

def test_t29_partial_terminal_candle_is_not_a_day_and_the_rest_of_the_month_counts(
    tmp_path: Path,
) -> None:
    fx = Fixture(tmp_path)
    meta = {i.file.filename: inv_row(i.file.symbol, i.file.interval, i.file.period) for i in fx.items}
    cat = Catalogue("VERIFIED", "x")
    cat.inventory_last = {"AMBUSDT": {"1d": "2025-02", "1h": "2025-02"}}
    result = p3b1.run_build_daily(fx.layout, fx.items, meta, cat, list(meta.values()))
    assert result.report.quarantined == [] and result.report.terminal[0]["decision"] == "ACCEPTED"
    bars = p3b1.read_daily_bars(fx.layout)["AMBUSDT"]
    assert len(bars) == 24 and sum(b.partial for b in bars) == 1
    info = [un.SymbolInfo("AMBUSDT", "2020-01")]
    kw = {"availability_lag_ms": p3b1.AVAILABILITY_LAG_MS}
    with_partial = un.compute_membership(info, {"AMBUSDT": bars}, ["2025-03"], **kw)  # type: ignore[arg-type]
    without = un.compute_membership(info, {"AMBUSDT": [b for b in bars if not b.partial]},
                                    ["2025-03"], **kw)  # type: ignore[arg-type]
    as_day = un.compute_membership(
        info, {"AMBUSDT": [un.DailyBar(b.open_time_ms, b.close_time_ms, b.quote_volume) for b in bars]},
        ["2025-03"], **kw)  # type: ignore[arg-type]
    assert with_partial == without
    assert with_partial[0]["completeness_30d"] == repr(23 / 30)  # the 23 full days count normally
    assert as_day[0]["completeness_30d"] == repr(24 / 30)  # counting the partial would differ


# --- T30 -------------------------------------------------------------------------------------------

def test_t30_unresolved_and_excluded_are_not_members_but_appear_in_the_selection_report() -> None:
    syms = ["AAAUSDT", "BBBUSDT", "UNRUSDT", "LEVUSDT"]
    inv = [inv_row(s, "1d", m) for s in syms for m in months("2023-01", "2024-12")]
    st = {"AAAUSDT": ("eligible", ""), "BBBUSDT": ("eligible", ""),
          "UNRUSDT": ("unresolved", "UNRESOLVED_CLASSIFICATION"),
          "LEVUSDT": ("excluded", "LEVERAGED_TOKEN")}
    bars = {"AAAUSDT": daily_bars("2023-01-01", "2024-12-31", 50.0),
            "BBBUSDT": daily_bars("2023-01-01", "2024-12-31", 20.0),
            "UNRUSDT": daily_bars("2023-01-01", "2024-12-31", 900.0),
            "LEVUSDT": daily_bars("2023-01-01", "2024-12-31", 800.0)}
    infos = p3b1.infos_from_inventory(inv, st)
    rows = p3b1.membership(infos, bars, REG_VERSION, (1, 2), "2024-06", "2024-08")
    for r in rows:
        if r["symbol"] in ("UNRUSDT", "LEVUSDT"):
            assert not r["eligible"] and not r["in_top_1"] and not r["in_top_2"]
    assert {r["reason"] for r in rows if r["symbol"] == "UNRUSDT"} == {"UNRESOLVED_CLASSIFICATION"}
    assert {r["reason"] for r in rows if r["symbol"] == "LEVUSDT"} == {"EXCLUDED_LEVERAGED_TOKEN"}
    csv_bytes_, summary = p3b1.survivorship(rows, inv, infos, bars, REG_VERSION, (1, 2))
    report = list(csv.DictReader(io.StringIO(csv_bytes_.decode())))
    assert len(report) == 3
    assert all(int(r["unresolved_listed"]) == 1 and int(r["excluded_listed"]) == 1 for r in report)
    assert all(int(r["top1_unresolved_would_rank"]) == 1 for r in report)  # it would have ranked #1
    assert summary["unresolved_symbols"] == ["UNRUSDT"]


def test_survivorship_splits_later_ending_members_and_survivor_only_comparison() -> None:
    syms = ["LIVEUSDT", "DEADUSDT", "RNDRUSDT", "AMBUSDT"]
    inv = []
    for s in syms:
        last = "2026-10" if s == "LIVEUSDT" else "2024-12"
        inv += [inv_row(s, "1d", m) for m in months("2023-01", last)]
    st = {s: ("eligible", "") for s in syms}
    bars = {"LIVEUSDT": daily_bars("2023-01-01", "2024-12-31", 10.0),
            "DEADUSDT": daily_bars("2023-01-01", "2024-12-31", 40.0),
            "RNDRUSDT": daily_bars("2023-01-01", "2024-12-31", 30.0),
            "AMBUSDT": daily_bars("2023-01-01", "2024-12-31", 20.0)}
    infos = p3b1.infos_from_inventory(inv, st)
    rows = p3b1.membership(infos, bars, REG_VERSION, (3,), "2024-06", "2024-06")
    text, summary = p3b1.survivorship(rows, inv, infos, bars, REG_VERSION, (3,))
    [line] = list(csv.DictReader(io.StringIO(text.decode())))
    assert (line["top3_later_end_unverified_terminal"], line["top3_later_end_verified_by_announcement"],
            line["top3_later_end_migration_known"]) == ("1", "1", "1")
    assert line["top3_survivor_only_members_replaced"] == "3"  # only LIVE survives
    assert summary["series_ended_before_latest_month"] == 3 and summary["ended_ever_in_top_n"] == {"3": 3}


# --- T32 -------------------------------------------------------------------------------------------

def test_t32_archive_daily_and_resampled_daily_are_separate_tables(tmp_path: Path) -> None:
    items = plan(("BTCUSDT", "1h", "2024-12"), ("BTCUSDT", "1d", "2024-12"))
    files = {}
    for item in items:
        zip_bytes, checksum = archive_payload(item.file)
        files[item.file.url] = zip_bytes
        files[item.file.checksum_url] = checksum.encode()
    layout = layout_at(tmp_path)
    run_download(layout, client_for(FakeTransport(files)), items, RunLog(layout, "download-daily"))
    run_build(layout, items, None)  # P3a: candles_1d_official + candles_1d_resampled
    meta = {i.file.filename: inv_row("BTCUSDT", i.file.interval, "2024-12") for i in items}
    cat = Catalogue("VERIFIED", "x")
    cat.inventory_last = {"BTCUSDT": {"1d": "2024-12", "1h": "2024-12"}}
    p3b1.run_build_daily(layout, [i for i in items if i.file.interval == "1d"], meta, cat,
                         list(meta.values()))
    archive_dir, resampled_dir = (layout.dataset_dir("candles_1d_archive"),
                                  layout.dataset_dir("candles_1d_resampled"))
    assert archive_dir.exists() and resampled_dir.exists() and archive_dir != resampled_dir
    from src.research.history.store import read_dataset

    archive, resampled = read_dataset(layout, "candles_1d_archive"), read_dataset(
        layout, "candles_1d_resampled")
    assert {r["source"] for r in archive} == {"BINANCE_1D_ARCHIVE"}
    assert all("source" not in r for r in resampled)
    assert {r["quality_flags"] for r in resampled} == {"RESAMPLED_FROM_1H"}
    row = archive[0]
    assert row["market_observation_time"] == row["close_time_utc"]
    assert row["available_at_utc"] == row["close_time_utc"] + 15 * 60 * 1000
    assert row["source_publication_time"] == "2025-01-01T00:00:00.000Z"


# --- inventory, politeness, revision flag ---------------------------------------------------------

NS = 'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'


class FakeListing:
    def __init__(self, catalogue: dict[str, list[str]]) -> None:
        self.catalogue, self.calls = catalogue, 0

    def request(self, method: str, url: str, max_bytes: int) -> TransportResponse:
        from urllib.parse import parse_qs, urlparse

        self.calls += 1
        prefix = parse_qs(urlparse(url).query)["prefix"][0]
        symbol, interval = prefix.rstrip("/").split("/")[-2:]
        months_ = self.catalogue.get(symbol, [])
        parts = [f"<ListBucketResult {NS}><IsTruncated>false</IsTruncated>"]
        for m in months_:
            name = f"{symbol}-{interval}-{m}.zip"
            key = f"{prefix}{name}"
            parts.append(f"<Contents><Key>{key}</Key><LastModified>2025-02-03T04:05:06.000Z"
                         f"</LastModified><ETag>&quot;etag-{m}&quot;</ETag><Size>2048</Size></Contents>")
            parts.append(f"<Contents><Key>{key}.CHECKSUM</Key><LastModified>2025-02-03T04:05:06.000Z"
                         f"</LastModified><ETag>&quot;c&quot;</ETag><Size>105</Size></Contents>")
        parts.append("</ListBucketResult>")
        body = "".join(parts).encode()
        return TransportResponse(200, body, len(body))


def test_inventory_records_etag_size_modified_and_resumes_by_symbol(tmp_path: Path) -> None:
    layout = layout_at(tmp_path)
    fake = FakeListing({"AAAUSDT": ["2024-01", "2024-02"], "BBBUSDT": ["2024-03"]})
    log = RunLog(layout, "inventory")
    lister = Lister(BudgetedClient(fake, 10_000_000), max_pages=100)
    inventory.run_inventory(layout, lister, ["AAAUSDT", "BBBUSDT"], log)
    assert fake.calls == 4  # 2 symbols x (1d, 1h)
    rows = inventory.assemble_inventory(layout)
    assert [c for c in inventory.INVENTORY_COLUMNS if c not in rows[0]] == []
    first = next(r for r in rows if r["symbol"] == "AAAUSDT" and r["interval"] == "1d")
    assert (first["month"], first["size_bytes"], first["etag"], first["has_checksum"],
            first["checksum_size_bytes"], first["last_modified"]) == (
        "2024-01", 2048, "etag-2024-01", True, 105, "2025-02-03T04:05:06.000Z")
    again = Lister(BudgetedClient(fake, 10_000_000), max_pages=100)
    stats = inventory.run_inventory(layout, again, ["AAAUSDT", "BBBUSDT"], RunLog(layout, "inventory"))
    assert stats["resumed"] == 2 and fake.calls == 4  # nothing listed twice
    assert inventory.read_inventory(layout) == rows


def test_possibly_revised_flag_is_informational_and_exact() -> None:
    # first Monday after 2024-01 is 2024-02-05; revised if modified after 2024-02-19
    assert inventory.first_monday_of_next_month("2024-01").isoformat() == "2024-02-05"
    assert not inventory.possibly_revised("2024-01", "2024-02-19T00:00:00.000Z")
    assert inventory.possibly_revised("2024-01", "2024-02-19T00:00:01.000Z")
    assert inventory.possibly_revised("2024-12", "2025-06-01T00:00:00.000Z")
    assert not inventory.possibly_revised("2024-12", "")
    assert inventory.first_monday_of_next_month("2024-12").isoformat() == "2025-01-06"


def test_client_is_polite_rate_limited_and_backs_off_exponentially() -> None:
    sleeps: list[float] = []
    now = [0.0]

    def clock() -> float:
        return now[0]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    url = "https://x/a"
    transport = FakeTransport({url: b"ok"}, statuses={url: 429})
    client = BudgetedClient(transport, 1_000_000, retries=3, sleep=sleep, min_interval=0.2, clock=clock)
    assert client.request("GET", url).status == 429
    assert [s for s in sleeps if s >= 1] == [1.0, 2.0, 4.0]  # exponential backoff on 429
    ok = FakeTransport({"https://x/b": b"ok"})
    fast = BudgetedClient(ok, 1_000_000, sleep=sleep, min_interval=0.2, clock=clock)
    start = now[0]
    for _ in range(5):
        fast.request("GET", "https://x/b")
    assert now[0] - start >= 4 * 0.2 - 1e-9  # at most 5 requests per second
    from src.research.history.archive import USER_AGENT

    assert "AlphaRadar" in USER_AGENT and "research" in USER_AGENT


def test_csv_and_zip_helpers_are_importable() -> None:
    # guards the shared fixtures used above
    assert csv_bytes([kline_row(ms("2024-01-01T00:00:00"), HOUR)]) and make_zip(b"x")
    assert ArchiveFile("A", "1d", "2024-01").filename == "A-1d-2024-01.zip"


# --- concurrency ---------------------------------------------------------------------------------

def test_parallel_download_matches_sequential_and_never_exceeds_the_cap(tmp_path: Path) -> None:
    _, items, _, _, _ = _p3b1_world(tmp_path, "w")
    files: dict[str, bytes] = {}
    for item in items:
        zip_bytes, checksum = archive_payload(item.file)
        files[item.file.url] = zip_bytes
        files[item.file.checksum_url] = checksum.encode()
    seq, par = layout_at(tmp_path, "seq"), layout_at(tmp_path, "par")
    run_download(seq, client_for(FakeTransport(files)), items, RunLog(seq, "download-daily"))
    report = run_download(par, client_for(FakeTransport(files)), items, RunLog(par, "download-daily"),
                          workers=4)
    assert len(report.downloaded) == len(items) and not report.quarantined
    for item in items:
        assert seq.raw_zip(item.file).read_bytes() == par.raw_zip(item.file).read_bytes()
        assert seq.raw_checksum(item.file).read_bytes() == par.raw_checksum(item.file).read_bytes()

    capped = layout_at(tmp_path, "capped")
    client = BudgetedClient(FakeTransport(files), 6_000, sleep=lambda _s: None, reserve_cap=3_000)
    with pytest.raises(Exception, match="budget"):
        run_download(capped, client, items, RunLog(capped, "download-daily"), workers=4)
    assert client.spent <= client.limit  # reservations keep concurrent requests inside the cap


def test_parallel_client_spaces_request_starts_across_threads() -> None:
    import threading

    starts: list[float] = []
    now = [0.0]
    lock = threading.Lock()

    def clock() -> float:
        with lock:
            return now[0]

    def sleep(seconds: float) -> None:
        with lock:
            now[0] += seconds

    class Recorder(FakeTransport):
        def request(self, method: str, url: str, max_bytes: int) -> TransportResponse:
            with lock:
                starts.append(now[0])
            return super().request(method, url, max_bytes)

    client = BudgetedClient(Recorder({"https://x/a": b"ok"}), 10_000_000, sleep=sleep,
                            min_interval=0.2, clock=clock)
    threads = [threading.Thread(target=client.request, args=("GET", "https://x/a")) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(starts) == 8 and client.requests == 8
    gaps = sorted(b - a for a, b in zip(sorted(starts), sorted(starts)[1:], strict=False))
    assert min(gaps) >= 0.2 - 1e-9 or max(starts) - min(starts) >= 7 * 0.2 - 1e-6
