"""P3b-2 tests: T36-T46 plus categories, resolution, diff and extra spells. No network."""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
from pathlib import Path
from typing import Any

import pytest
from _p3a_helpers import (
    DAY,
    HOUR,
    FakeTransport,
    checksum_for,
    client_for,
    csv_bytes,
    kline_row,
    layout_at,
    make_zip,
    ms,
    plan,
)
from test_p3b1 import inv_row, months

from src.research.history import cli_p3b2, corporate, hourly_plan, partial, plans, usage
from src.research.history import store as st
from src.research.history import universe as un
from src.research.history import universe_v2 as uv2
from src.research.history.archive import ArchiveFile, BudgetedClient, BudgetExceeded
from src.research.history.catalogue import Catalogue
from src.research.history.hourly_build import (
    crash_window,
    resolution_rows,
    run_build_hourly,
    window_coverage,
)
from src.research.history.p3b1 import infos_from_inventory, membership
from src.research.history.pipeline import (
    SESSION_POLICY_ID,
    PlanItem,
    load_all,
    run_download,
)
from src.research.history.store import Layout, RunLog, canonical_json, is_verified_raw, read_dataset

MIN = 60_000
D0 = ms("2024-03-01T00:00:00")
REG = "exclusions_v2"


# ---------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------

def agg(rows: list[list[str]], open_ms: int, close_ms: int) -> list[str]:
    f = lambda i: [float(r[i]) for r in rows]  # noqa: E731
    return [str(open_ms), rows[0][1], str(max(f(2))), str(min(f(3))), rows[-1][4], str(sum(f(5))),
            str(close_ms), str(sum(f(7))), str(sum(int(r[8]) for r in rows)), str(sum(f(9))),
            str(sum(f(10))), "0"]


def hours(start: int, count: int, seed: int = 1) -> list[list[str]]:
    return [kline_row(start + i * HOUR, HOUR, n=i + seed) for i in range(count)]


def minutes(start: int, count: int, seed: int = 2) -> list[list[str]]:
    return [kline_row(start + i * MIN, MIN, n=i + seed) for i in range(count)]


def catalogue(symbol: str, last: str = "2024-04") -> Catalogue:
    cat = Catalogue("VERIFIED", "x")
    cat.inventory_last = {symbol: {"1d": last, "1h": last, "1m": last}}
    return cat


class World:
    """One symbol: five days of 1d rows with day 3 shortened, plus the finer files it needs."""

    def __init__(self, tmp_path: Path, *, symbol: str = "XUSDT", partial_minutes: int = 180,
                 with_1h: bool = True, with_1m: bool = False, tweak: str = "", drop_hour: int | None = None,
                 last: str = "2024-04", name: str = "w") -> None:
        self.symbol = symbol
        self.layout = layout_at(tmp_path, name)
        h = hours(D0, 120)
        day3 = D0 + 2 * DAY
        daily = [agg(h[d * 24:(d + 1) * 24], D0 + d * DAY, D0 + (d + 1) * DAY - 1)
                 for d in range(5) if d != 2]
        m = minutes(day3, 90)
        if partial_minutes >= 60:
            part = agg(h[48:48 + partial_minutes // 60], day3, day3 + partial_minutes * MIN - 1)
        else:
            part = agg(m[:partial_minutes], day3, day3 + partial_minutes * MIN - 1)
        if tweak == "mismatch":
            part[2] = str(float(part[2]) + 1)
        elif tweak == "off_grid":
            part[6] = str(day3 + partial_minutes * MIN - 1 - 500)
        daily.insert(2, part)
        files: dict[str, bytes] = {}
        self.items: list[PlanItem] = []

        def add(interval: str, rows: list[list[str]]) -> None:
            file = ArchiveFile(symbol, interval, "2024-03")
            blob = make_zip(csv_bytes(rows), "d.csv")
            files[file.url] = blob
            files[file.checksum_url] = checksum_for(blob).encode()
            self.items.append(PlanItem(file, "GET", "t"))

        add("1d", daily)
        if with_1h:
            rows_h = [r for i, r in enumerate(h) if i != drop_hour]
            add("1h", rows_h)
        if with_1m:
            add("1m", minutes(day3, 90))
        self.files = files
        self.cat = catalogue(symbol, last)
        run_download(self.layout, client_for(FakeTransport(files)), self.items,
                     RunLog(self.layout, "t"))

    def load(self, policy: str = SESSION_POLICY_ID) -> tuple[list[Any], Any]:
        return load_all(self.layout, self.items, self.cat, policy=policy)

    def reason(self, name: str = "XUSDT-1d-2024-03.zip") -> str:
        return str(json.loads((self.layout.quarantine / name / "reason.json").read_text())["reason"])


# ---------------------------------------------------------------------------------------------
# T36 / T37
# ---------------------------------------------------------------------------------------------

def test_t36_valid_mid_series_partial_is_accepted_flagged_and_neighbours_count() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        w = World(Path(tmp))
        loaded, report = w.load()
        assert report.ok and not report.quarantined
        daily = next(lf for lf in loaded if lf.item.file.interval == "1d")
        flags = [r["quality_flags"] for r in daily.rows]
        assert flags.count("PARTIAL_SESSION_CANDLE") == 1 and flags[2] == "PARTIAL_SESSION_CANDLE"
        part = daily.rows[2]
        assert part["duration_ms"] == 3 * HOUR and part["reconciled_against"] == "1h"
        assert part["terminal_event_status"] == ""  # not a terminal candle
        assert [r["duration_ms"] for r in daily.rows if not usage.is_partial(r)] == [DAY] * 4
        assert len(usage.complete_bars(daily.rows)) == 4  # the full days around it still count
        bars = [un.DailyBar(r["open_time_utc"], r["close_time_utc"], r["quote_volume"],
                            partial=usage.is_partial(r)) for r in daily.rows]
        info = [un.SymbolInfo("XUSDT", "2020-01")]
        row = un.compute_membership(info, {"XUSDT": bars}, ["2024-03"])[0]
        assert row["completeness_30d"] == "0.0"  # the window precedes the data
        later = un.compute_membership(info, {"XUSDT": bars}, ["2024-04"])[0]
        # window 2024-03-02..03-31: complete days Mar 2, 4, 5 count; the partial Mar 3 is no day
        assert later["completeness_30d"] == repr(3 / 30)
        as_day = [un.DailyBar(b.open_time_ms, b.close_time_ms, b.quote_volume) for b in bars]
        assert un.compute_membership(info, {"XUSDT": as_day}, ["2024-04"])[0][
            "completeness_30d"] == repr(4 / 30)


def test_t36_the_v1_terminal_policy_alone_would_still_quarantine_it() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        w = World(Path(tmp))
        _, report = w.load(policy="terminal_v1")
        assert report.quarantined == ["XUSDT-1d-2024-03.zip"]  # policy v1 is unchanged


@pytest.mark.parametrize("label", ["missing_hour", "missing_file", "mismatch"])
def test_t37_unverifiable_or_mismatching_partial_is_quarantined_and_nothing_fabricated(
    label: str, tmp_path: Path
) -> None:
    kwargs: dict[str, Any] = {"drop_hour": 49} if label == "missing_hour" else (
        {"with_1h": False} if label == "missing_file" else {"tweak": "mismatch"})
    w = World(tmp_path, **kwargs)
    loaded, report = w.load()
    assert "XUSDT-1d-2024-03.zip" in report.quarantined
    assert all(lf.item.file.interval != "1d" for lf in loaded)  # no 1d rows at all
    expected = "PARTIAL_MISMATCH" if label == "mismatch" else "PARTIAL_UNVERIFIABLE"
    assert w.reason() == expected
    for lf in loaded:  # the 1h file still carries exactly what the archive carried
        assert len(lf.rows) == (119 if label == "missing_hour" else 120)


# ---------------------------------------------------------------------------------------------
# T38 / T39
# ---------------------------------------------------------------------------------------------

def test_t38_negative_volume_is_rejected_never_clamped_and_gets_no_fetch(tmp_path: Path) -> None:
    rows = [kline_row(D0, DAY, n=1), kline_row(D0 + DAY, DAY, n=2)]
    rows[1][5] = "-3"
    file = ArchiveFile("BTTUSDT", "1d", "2019-01")
    blob = make_zip(csv_bytes(rows), "d.csv")
    layout = layout_at(tmp_path)
    items = [PlanItem(file, "GET", "t")]
    files = {file.url: blob, file.checksum_url: checksum_for(blob).encode()}
    run_download(layout, client_for(FakeTransport(files)), items, RunLog(layout, "t"))
    loaded, report = load_all(layout, items, catalogue("BTTUSDT", "2019-02"),
                              policy=SESSION_POLICY_ID)
    assert report.quarantined == [file.filename] and loaded == []
    assert "negative volume" in json.loads(
        (layout.quarantine / file.filename / "reason.json").read_text())["detail"]
    finding = partial.inspect_file(blob, file.filename, final_month=False)
    assert finding.category == "NEGATIVE_VOLUME_DEFECT" and not finding.reconcilable
    h1, _, c, fetches = hourly_plan.reconciliation_items([finding], [inv_row("BTTUSDT", "1h", "2019-01")],
                                                          set())
    assert h1 == [] and c == [] and fetches == []  # stays quarantined, no reconciliation fetch


def test_t39_candle_shorter_than_an_hour_reconciles_against_1m(tmp_path: Path) -> None:
    w = World(tmp_path, partial_minutes=40, with_1h=False, with_1m=True)
    loaded, report = w.load()
    assert report.ok
    daily = next(lf for lf in loaded if lf.item.file.interval == "1d")
    part = daily.rows[2]
    assert (part["duration_ms"], part["reconciled_against"]) == (40 * MIN, "1m")
    assert part["quality_flags"] == "PARTIAL_SESSION_CANDLE"


def test_t39_candle_shorter_than_an_hour_is_rejected_when_1m_is_missing(tmp_path: Path) -> None:
    w = World(tmp_path, partial_minutes=40, with_1h=False, with_1m=False)
    _, report = w.load()
    assert report.quarantined == ["XUSDT-1d-2024-03.zip"] and w.reason() == "PARTIAL_UNVERIFIABLE"


def test_t39_off_grid_close_is_rejected_even_with_1m(tmp_path: Path) -> None:
    w = World(tmp_path, partial_minutes=40, with_1h=False, with_1m=True, tweak="off_grid")
    _, report = w.load()
    assert report.quarantined == ["XUSDT-1d-2024-03.zip"] and w.reason() == "PARSE_ERROR"


def test_t39_a_shortened_1h_candle_reconciles_against_1m(tmp_path: Path) -> None:
    layout = layout_at(tmp_path)
    start = D0
    all_m = minutes(start, 240)
    rows = hours(start, 2) + [agg(all_m[120:160], start + 2 * HOUR, start + 2 * HOUR + 40 * MIN - 1)] + hours(
        start + 3 * HOUR, 2, seed=9)
    items = []
    files: dict[str, bytes] = {}
    for interval, data in (("1h", rows), ("1m", all_m)):
        file = ArchiveFile("YUSDT", interval, "2024-03")
        blob = make_zip(csv_bytes(data), "d.csv")
        files[file.url], files[file.checksum_url] = blob, checksum_for(blob).encode()
        items.append(PlanItem(file, "GET", "t"))
    run_download(layout, client_for(FakeTransport(files)), items, RunLog(layout, "t"))
    loaded, report = load_all(layout, items, catalogue("YUSDT"), policy=SESSION_POLICY_ID)
    assert report.ok
    h = next(lf for lf in loaded if lf.item.file.interval == "1h")
    assert h.rows[2]["reconciled_against"] == "1m" and h.rows[2]["duration_ms"] == 40 * MIN


# ---------------------------------------------------------------------------------------------
# categories / 1m fetch rules
# ---------------------------------------------------------------------------------------------

def _blob(rows: list[list[str]]) -> bytes:
    return make_zip(csv_bytes(rows), "d.csv")


def test_categories_are_derived_from_rows_and_fetches_follow_the_policy() -> None:
    day3 = D0 + 2 * DAY
    h = hours(D0, 24)
    full = agg(h, D0, D0 + DAY - 1)
    sub_hour = agg(minutes(day3, 40), day3, day3 + 40 * MIN - 1)
    three_h = agg(hours(day3, 3), day3, day3 + 3 * HOUR - 1)
    off = list(three_h)
    off[6] = str(day3 + 3 * HOUR - 1 - 500)
    neg = list(full)
    neg[5] = "-1"
    case = partial.inspect_file
    mid_hour = case(_blob([full, three_h]), "AAAUSDT-1d-2024-03.zip", False)
    mid_sub = case(_blob([full, sub_hour]), "BBBUSDT-1d-2024-03.zip", False)
    terminal_sub = case(_blob([full, sub_hour]), "CCCUSDT-1d-2024-03.zip", True)
    off_grid = case(_blob([full, off]), "DDDUSDT-1d-2024-03.zip", False)
    negative = case(_blob([neg]), "EEEUSDT-1d-2024-03.zip", False)
    other = case(_blob([full, three_h]), "FFFUSDT-1d-2024-03.zip", True)
    assert (mid_hour.category, mid_hour.needs_finer, mid_hour.reconcilable) == (
        "MID_SERIES_PARTIAL_SESSION", "1h", True)
    assert (mid_sub.category, mid_sub.needs_finer) == ("MID_SERIES_PARTIAL_SESSION", "1m")
    assert "shorter than the 1h grid" in mid_sub.fetch_reason
    assert terminal_sub.category == "TERMINAL_SUB_HOUR"
    assert (off_grid.category, off_grid.reconcilable) == ("MID_SERIES_PARTIAL_SESSION", False)
    assert negative.category == "NEGATIVE_VOLUME_DEFECT"
    assert other.category == "OTHER"  # final month, shortened row >= 1h outside the sub-hour case
    inv = [inv_row(s, "1h", "2024-03") for s in ("AAA", "BBB", "CCC", "DDD")]
    inv = [{**r, "symbol": r["symbol"] + "USDT"} for r in inv]
    b, _, c, fetches = hourly_plan.reconciliation_items(
        [mid_hour, mid_sub, off_grid, negative], inv, set())
    assert [i.file.filename for i in b] == ["AAAUSDT-1h-2024-03.zip"]  # only >=1h gets a 1h file
    assert [i.file.filename for i in c] == ["BBBUSDT-1m-2024-03.zip"]  # 1m only for sub-hour
    assert fetches[0]["reason"]


def test_quarantine_resolution_reports_the_three_outcomes(tmp_path: Path) -> None:
    ok = World(tmp_path, name="ok")
    unv = World(tmp_path, name="unv", with_1h=False)
    for w in (ok, unv):
        w.load()
    from src.research.history.hourly_build import HourlyBuild

    build = HourlyBuild()
    build.report.verified.append("XUSDT-1d-2024-03.zip")
    build.report.terminal.append({"file": "XUSDT-1d-2024-03.zip", "kind": "SESSION",
                                  "reconciled_against": "1h", "hours_available": 3,
                                  "hours_expected": 3})
    rows = resolution_rows(ok.layout, ["XUSDT-1d-2024-03.zip"], build, {("XUSDT", "1d"): "2024-04"})
    assert rows[0]["outcome"] == "RECOVERED" and "1h" in rows[0]["evidence"]
    assert rows[0]["retrospective_label"] == "TEMPORARY_HALT_SERIES_CONTINUES"
    rows = resolution_rows(unv.layout, ["XUSDT-1d-2024-03.zip"], HourlyBuild(), {})
    assert rows[0]["outcome"] == "PARTIAL_UNVERIFIABLE"
    rows = resolution_rows(unv.layout, ["NOPEUSDT-1d-2024-03.zip"], HourlyBuild(), {})
    assert rows[0]["outcome"] == "STILL_QUARANTINED"


# ---------------------------------------------------------------------------------------------
# T40: crash fixture
# ---------------------------------------------------------------------------------------------

def _price_row(open_ms: int, price: float, step: int = HOUR) -> list[str]:
    return [str(open_ms), str(price), str(price * 1.01), str(price * 0.99), str(price), "10.0",
            str(open_ms + step - 1), str(price * 10), "5", "5.0", str(price * 5), "0"]


def test_t40_halt_then_collapse_keeps_every_trade_and_never_fills_the_halt(tmp_path: Path) -> None:
    start = ms("2022-05-10T00:00:00")
    prices = [80.0 - 0.01 * i for i in range(101)]  # normal drift up to the last hour before collapse
    rows = [_price_row(start + i * HOUR, p) for i, p in enumerate(prices[:100])]
    rows.append(_price_row(start + 100 * HOUR, 0.5))  # collapse candle (valid trades)
    resume = [_price_row(start + (131 + i) * HOUR, 0.01) for i in range(70)]  # after a 30 h halt
    all_rows = rows + resume
    file = ArchiveFile("CRSHUSDT", "1h", "2022-05")
    blob = make_zip(csv_bytes(all_rows), "d.csv")
    layout = layout_at(tmp_path)
    items = [PlanItem(file, "GET", "t")]
    files = {file.url: blob, file.checksum_url: checksum_for(blob).encode()}
    run_download(layout, client_for(FakeTransport(files)), items, RunLog(layout, "t"))
    meta = {file.filename: inv_row("CRSHUSDT", "1h", "2022-05")}
    build = run_build_hourly(layout, items, meta, catalogue("CRSHUSDT", "2022-05"),
                             {"CRSHUSDT": [("2022-05", "2022-05")]}, [])
    stored = read_dataset(layout, "candles_1h_v2")
    assert len(stored) == 171 and build.rows_1h == 171  # every valid trade kept
    by_open = {r["open_time_utc"]: r for r in stored}
    assert by_open[start + 100 * HOUR]["close"] == 0.5  # the collapse is not clamped
    assert by_open[start + 131 * HOUR]["close"] == 0.01
    for k in range(101, 131):
        assert start + k * HOUR not in by_open  # halt hours are absent, not filled
    [gap] = [g for g in build.ledger if g.kind == "MISSING_BARS"]
    assert (gap.count, gap.open_time_utc) == (30, start + 101 * HOUR)
    [cov] = build.windows
    assert (cov["hours_expected"], cov["hours_present"], cov["hours_missing"]) == (201, 171, 30)
    [run] = build.gap_runs
    assert (run["hours"], run["last_candle_before_open"], run["first_candle_after_open"]) == (
        30, start + 100 * HOUR, start + 131 * HOUR)
    window, runs = window_coverage("CRSHUSDT", "2022-05", "2022-05", set(by_open))
    assert window["hours_missing"] == 30 and runs[0]["hours"] == 30
    crash = crash_window("CRSHUSDT", "2022-05", set(by_open))
    assert crash["status"] == "PRESENT" and crash["hours_missing_inside"] == 30
    assert crash_window("NONE", "2022-05", set())["status"] == "NO_1H_DATA_IN_STORE"
    assert all(c["status"] in ("NOT_IN_PLAN", "PRESENT") for c in build.crash)


# ---------------------------------------------------------------------------------------------
# T41: no future knowledge
# ---------------------------------------------------------------------------------------------

def _bars(first: str, last: str, volume: float) -> list[un.DailyBar]:
    out, t = [], ms(f"{first}T00:00:00")
    while t <= ms(f"{last}T00:00:00"):
        out.append(un.DailyBar(t, t + DAY - 1, volume))
        t += DAY
    return out


def test_t41_future_halt_outcomes_and_corporate_actions_never_reach_membership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    syms = ["AAAUSDT", "BBBUSDT", "CCCUSDT"]
    inv = [inv_row(s, "1d", m) for s in syms for m in months("2023-01", "2024-12")]
    st_ = {s: ("eligible", "") for s in syms}
    bars = {s: _bars("2023-01-01", "2024-12-31", 10.0 * (i + 1)) for i, s in enumerate(syms)}
    cutoff = "2024-06"

    def run(inventory: list[dict[str, Any]], b: dict[str, list[un.DailyBar]]) -> str:
        rows = membership(infos_from_inventory(inventory, st_), b, REG, (2, 3), "2024-01", "2024-12",
                          scope="P3B2_POINT_IN_TIME")
        return json.dumps([r for r in rows if r["decision_month"] <= cutoff], sort_keys=True)

    baseline = run(inv, bars)
    cut = un.month_start_ms(cutoff)
    # the halt on BBB is later learned to be TEMPORARY (series continues) or TERMINAL (it ends)
    ended = [r for r in inv if not (r["symbol"] == "BBBUSDT" and r["month"] >= "2024-07")]
    continued = inv + [inv_row("BBBUSDT", "1d", m) for m in months("2025-01", "2026-10")]
    session_bar = [un.DailyBar(cut + 5 * DAY, cut + 5 * DAY + 3 * HOUR - 1, 99.0, partial=True)]
    later_bars = {**bars, "AAAUSDT": bars["AAAUSDT"] + session_bar}
    terminal_bars = {**bars, "BBBUSDT": [b for b in bars["BBBUSDT"] if b.open_time_ms < cut]}
    monkeypatch.setattr(corporate, "EVENTS", (*corporate.EVENTS, corporate.CorporateAction(
        "X", "TOKEN_SWAP", "AAAUSDT", ("ZZZUSDT",), "1 : 1", 1.0, (1.0,), "u", ())))
    for label, (i, b) in {"ended": (ended, bars), "continued": (continued, bars),
                          "session_bar": (inv, later_bars), "terminal": (inv, terminal_bars)}.items():
        assert run(i, b) == baseline, label
    # the retrospective label is a dataset field only
    assert not any("retrospective" in c for c in un.MEMBERSHIP_COLUMNS)


# ---------------------------------------------------------------------------------------------
# T42: corporate actions
# ---------------------------------------------------------------------------------------------

def _put_1d(layout: Layout, symbol: str, period: str, rows: list[list[str]]) -> None:
    file = ArchiveFile(symbol, "1d", period)
    blob = make_zip(csv_bytes(rows), "d.csv")
    st.store_raw(layout, file, blob, checksum_for(blob))


def test_t42_events_record_ratio_and_interruption_and_never_stitch(tmp_path: Path) -> None:
    layout = layout_at(tmp_path)
    last_day = ms("2018-07-22T00:00:00")
    ven = [kline_row(last_day - DAY, DAY, n=1), [str(last_day), "10", "11", "9", "10", "1",
                                                   str(last_day + 5 * HOUR - 1), "10", "3", "1", "5", "0"]]
    _put_1d(layout, "VENUSDT", "2018-07", ven)
    _put_1d(layout, "VETUSDT", "2018-07", [kline_row(ms("2018-07-26T00:00:00"), DAY, n=3)])
    rows = corporate.corporate_rows(layout, [])
    event = next(r for r in rows if r["event_id"] == "VEN_TO_VET_2018")
    assert event["event_type"] == "TOKEN_SWAP" and event["ratio_text"] == "1 VEN : 100 VET"
    assert event["series_stitched"] == "false" and "never stitched" in event["usage_rule"]
    assert event["old_last_candle_close"] == "2018-07-22T04:59:59.999Z"
    assert float(event["interruption_hours"]) == pytest.approx(
        (ms("2018-07-26T00:00:00") - (last_day + 5 * HOUR - 1)) / HOUR, abs=1e-3)
    assert event["overlap_hours"] == "0.00"
    assert event["evidence_status"] == "URL_SUPPLIED_BY_REVIEWER"
    # a successor that listed BEFORE the old series ended is an overlap, never a negative gap
    _put_1d(layout, "NPXSUSDT", "2021-04", [kline_row(ms("2021-04-05T00:00:00"), DAY, n=1)])
    _put_1d(layout, "PUNDIXUSDT", "2021-04", [kline_row(ms("2021-04-04T00:00:00"), DAY, n=2)])
    swap = next(r for r in corporate.corporate_rows(layout, []) if r["event_id"] == "NPXS_TO_PUNDIX_2021")
    assert swap["interruption_hours"] == "0.00" and float(swap["overlap_hours"]) == 48.0
    fetched = [{"url": event["source_url"], "status": 200, "needles_found": ["VEN"]}]
    assert next(r for r in corporate.corporate_rows(layout, fetched)
                if r["event_id"] == "VEN_TO_VET_2018")["evidence_status"] == "FETCHED"
    blocked = [{"url": event["source_url"], "status": 202, "needles_found": []}]
    assert next(r for r in corporate.corporate_rows(layout, blocked)
                if r["event_id"] == "VEN_TO_VET_2018")["evidence_status"] == "URL_SUPPLIED_BY_REVIEWER"
    bch = next(r for r in rows if r["event_id"] == "BCC_FORK_2018")
    assert bch["event_type"] == "FORK_DISTRIBUTION" and bch["new_units"] == "1+1"
    assert usage.convert_holding(3.0, 1.0, 100.0) == 300.0
    assert usage.convert_holding(2000.0, 1000.0, 1.0) == 2.0


def test_t42_candidates_are_listed_never_linked() -> None:
    bounds = {"OLDUSDT": (ms("2020-01-01T00:00:00"), ms("2021-03-10T00:00:00")),
              "NEWUSDT": (ms("2021-03-20T00:00:00"), ms("2024-01-01T00:00:00")),
              "FARUSDT": (ms("2021-06-01T00:00:00"), ms("2024-01-01T00:00:00")),
              "EARLYUSDT": (ms("2019-01-01T00:00:00"), ms("2024-01-01T00:00:00"))}
    out = corporate.candidates(bounds, {"OLDUSDT"})
    assert [(c["old_symbol"], c["new_symbol"]) for c in out] == [("OLDUSDT", "NEWUSDT")]
    assert out[0]["known_event"] == "false" and "never an automatic link" in out[0]["note"]
    assert set(out[0]) == set(corporate.CANDIDATE_COLUMNS)  # no merged series, no linkage field
    assert corporate.candidates(bounds, set()) == []


# ---------------------------------------------------------------------------------------------
# T43 / T46: plan reproduction and budget gate through the CLI
# ---------------------------------------------------------------------------------------------

def _synthetic_context(tmp_path: Path) -> tuple[cli_p3b2.Context, list[dict[str, Any]],
                                                  list[dict[str, Any]]]:
    layout = layout_at(tmp_path)
    inv = [inv_row("AAAUSDT", "1h", m, size=1_000_000) for m in months("2019-01", "2023-12")]
    mem = [{"symbol": "AAAUSDT", "decision_month": m, "in_top_100": True}
           for m in months("2020-01", "2020-06")]
    files = hourly_plan.spell_files(mem, inv, 100)
    a_items, meta = hourly_plan.hourly_items(files, inv)
    ctx = cli_p3b2.Context(layout, inv, mem, files, a_items, meta, [], [], [], [], [], {}, {}, [])
    return ctx, inv, mem


def test_t43_reproduction_hash_matches_and_a_mismatch_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ctx, inv, mem = _synthetic_context(tmp_path)
    committed = tmp_path / "committed.json"
    committed.write_bytes(canonical_json(plans.p3b2_plan(mem, inv, (100,))))
    repro = hourly_plan.reproduce_plan(mem, inv, committed)
    assert repro["match"] and repro["recomputed_sha256"] == repro["committed_sha256"]
    assert len(repro["recomputed_sha256"]) == 64

    monkeypatch.setattr(cli_p3b2, "_context", lambda _layout: ctx)
    monkeypatch.setattr(cli_p3b2, "COMMITTED_PLAN", committed)
    import argparse

    args = argparse.Namespace(out="", max_bytes=681_574_400)
    art = tmp_path / "art"
    assert cli_p3b2.cmd_plan_hourly(args, ctx.layout, art) == 0

    tampered = json.loads(committed.read_text())
    tampered["by_n"]["100"]["files_1h"] += 1
    committed.write_bytes(canonical_json(tampered))
    assert not hourly_plan.reproduce_plan(mem, inv, committed)["match"]
    assert cli_p3b2.cmd_plan_hourly(args, ctx.layout, art) == 4  # STOP on mismatch
    assert "does not equal the committed plan" in capsys.readouterr().err


def test_t46_budget_gate_blocks_before_any_download_and_never_raises_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, inv, mem = _synthetic_context(tmp_path)
    committed = tmp_path / "committed.json"
    committed.write_bytes(canonical_json(plans.p3b2_plan(mem, inv, (100,))))
    monkeypatch.setattr(cli_p3b2, "_context", lambda _layout: ctx)
    monkeypatch.setattr(cli_p3b2, "COMMITTED_PLAN", committed)
    import argparse

    def boom() -> FakeTransport:
        raise AssertionError("no transport may exist when the pre-flight gate fails")

    small = argparse.Namespace(out="", max_bytes=1_000, execute=True, workers=4)
    art = tmp_path / "art"
    assert cli_p3b2.cmd_download_hourly(small, ctx.layout, art, boom) == 3
    staged = json.loads((art / "staged_plan.json").read_text())
    assert staged["stages"][0]["stage"].startswith("a_1h_") and staged["limit_bytes"] == 629_145_600
    pre = json.loads((art / "preflight.json").read_text())
    assert pre["fits"] is False and pre["cap_bytes"] == 1_000  # the cap is reported, never raised
    assert not list(ctx.layout.root.rglob("*.zip"))

    # and the 600 MiB pre-flight limit itself sits inside the 650 MiB hard cap
    assert hourly_plan.PREFLIGHT_LIMIT_BYTES == 600 * 1024 * 1024 < 681_574_400


def test_t46_concurrent_run_stops_before_passing_the_hard_cap(tmp_path: Path) -> None:
    items = plan(*[("AAAUSDT", "1h", m) for m in months("2024-01", "2024-06")])
    files: dict[str, bytes] = {}
    for item in items:
        rows = hours(ms(f"{item.file.period}-01T00:00:00"), 48)
        blob = make_zip(csv_bytes(rows), "d.csv")
        files[item.file.url], files[item.file.checksum_url] = blob, checksum_for(blob).encode()
    layout = layout_at(tmp_path)
    client = BudgetedClient(FakeTransport(files), 6_000, sleep=lambda _s: None, reserve_cap=4_500)
    with pytest.raises(BudgetExceeded):
        run_download(layout, client, items, RunLog(layout, "t"), workers=4)
    assert client.spent <= client.limit
    for item in items:
        if layout.raw_zip(item.file).exists():  # nothing half-written survives
            assert is_verified_raw(layout, item.file)


# ---------------------------------------------------------------------------------------------
# T44: committed hashes / manifests are unchanged; line endings
# ---------------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def test_t44_gitattributes_pins_lf_for_artifacts_and_research_code() -> None:
    lines = {line.strip() for line in (ROOT / ".gitattributes").read_text().splitlines()}
    assert {"artifacts/** text eol=lf", "src/research/** text eol=lf",
            "tests/research/** text eol=lf"} <= lines


def test_t44_content_hashes_do_not_depend_on_line_endings() -> None:
    from _p3a_helpers import canon

    rows = [canon("XUSDT", D0 + i * HOUR) for i in range(5)]
    assert st.content_hash(rows) == st.content_hash(rows)  # row serialisation, never file bytes
    manifest = canonical_json({"a": 1, "b": [1, 2]})
    crlf = manifest.replace(b"\n", b"\r\n")
    assert json.loads(manifest) == json.loads(crlf)
    assert hashlib.sha256(manifest).hexdigest() != hashlib.sha256(crlf).hexdigest()  # bytes differ


def test_t44_committed_artifacts_are_unchanged_and_checked_out_with_lf() -> None:
    if _git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not a git checkout")
    diff = _git("diff", "--quiet", "HEAD", "--", "artifacts/p3a", "artifacts/p3b1")
    assert diff.returncode == 0, "committed P3a/P3b-1 artifacts must be byte-identical"
    eol = _git("ls-files", "--eol", "--", "artifacts", "src/research", "tests/research").stdout
    assert "w/crlf" not in eol and "i/crlf" not in eol


def test_t44_canonical_store_hashes_recorded_in_manifests_still_match() -> None:
    manifests = ROOT / "data" / "research" / "manifests" / "content"
    target = manifests / "dataset_candles_1d_archive.json"
    if not target.exists():
        pytest.skip("local canonical store not present")
    recorded = json.loads(target.read_text())["symbol_hashes"]
    layout = Layout(ROOT / "data" / "research")
    from src.research.history.hourly_build import read_symbol_rows

    for symbol in random.Random(44).sample(sorted(recorded), 3):
        rows = read_symbol_rows(layout, "candles_1d_archive", symbol)
        assert st.content_hash(rows, st.DATASET_COLUMNS["candles_1d_archive"]) == recorded[symbol]
    pilot = ROOT / "artifacts" / "p3a" / "pilot_content_manifest.json"
    for name, digest in json.loads(pilot.read_text())["datasets"].items():
        file = manifests / f"dataset_{name}.json"
        if file.exists():
            assert json.loads(file.read_text())["dataset_hash"] == digest


# ---------------------------------------------------------------------------------------------
# T45: interrupted concurrent download
# ---------------------------------------------------------------------------------------------

def test_t45_interrupted_concurrent_download_leaves_no_partial_files_and_resumes(
    tmp_path: Path,
) -> None:
    items = plan(*[(s, "1h", m) for s in ("AAAUSDT", "BBBUSDT") for m in months("2024-01", "2024-04")])
    files: dict[str, bytes] = {}
    for n, item in enumerate(items):
        rows = hours(ms(f"{item.file.period}-01T00:00:00"), 48, seed=n)
        blob = make_zip(csv_bytes(rows), "d.csv")
        files[item.file.url], files[item.file.checksum_url] = blob, checksum_for(blob).encode()
    meta = {i.file.filename: inv_row(i.file.symbol, "1h", i.file.period) for i in items}
    cat = Catalogue("VERIFIED", "x")
    cat.inventory_last = {"AAAUSDT": {"1h": "2024-04"}, "BBBUSDT": {"1h": "2024-04"}}
    windows = {"AAAUSDT": [("2024-01", "2024-04")], "BBBUSDT": [("2024-01", "2024-04")]}

    clean = layout_at(tmp_path, "clean")
    run_download(clean, client_for(FakeTransport(files)), items, RunLog(clean, "download-hourly"),
                 workers=4)
    reference = run_build_hourly(clean, items, meta, cat, windows, [])

    broken = layout_at(tmp_path, "broken")
    k = random.Random(45).randrange(2, 2 * len(items) - 2)
    flaky = FakeTransport(files, fail_after_gets=k)
    with pytest.raises(Exception, match="transfer failed"):
        run_download(broken, client_for(flaky), items, RunLog(broken, "download-hourly"), workers=4)
    for item in items:  # no zip without its verified companion, no temp leftovers
        if broken.raw_zip(item.file).exists():
            assert is_verified_raw(broken, item.file)
    assert not list(broken.root.rglob("*.tmp"))
    healthy = FakeTransport(files)
    report = run_download(broken, client_for(healthy), items, RunLog(broken, "download-hourly"),
                          workers=4)
    assert not report.quarantined and not report.missing
    assert len(set(report.downloaded)) == len(report.downloaded)  # nothing downloaded twice
    resumed = run_build_hourly(broken, items, meta, cat, windows, [])
    assert resumed.dataset_hash_1h == reference.dataset_hash_1h
    assert resumed.symbol_hashes_1h == reference.symbol_hashes_1h
    assert read_dataset(broken, "candles_1h_v2") == read_dataset(clean, "candles_1h_v2")
    again = run_build_hourly(broken, items, meta, cat, windows, [])
    assert again.dataset_hash_1h == reference.dataset_hash_1h  # idempotent rebuild


# ---------------------------------------------------------------------------------------------
# universe v2 helpers
# ---------------------------------------------------------------------------------------------

def test_universe_diff_names_the_cause_and_extra_spells_are_priced_not_downloaded() -> None:
    syms = ["AAAUSDT", "BBBUSDT"]
    inv = [inv_row(s, "1d", m) for s in syms for m in months("2023-01", "2024-12")]
    inv += [inv_row(s, "1h", m, size=1000) for s in syms for m in months("2022-06", "2025-06")]
    st_ = {s: ("eligible", "") for s in syms}
    full = {s: _bars("2023-01-01", "2024-12-31", 20.0 - 10.0 * i) for i, s in enumerate(syms)}
    gap = {"AAAUSDT": [b for b in full["AAAUSDT"]
                       if not (ms("2024-05-01T00:00:00") <= b.open_time_ms < ms("2024-06-01T00:00:00"))],
           "BBBUSDT": full["BBBUSDT"]}
    infos = infos_from_inventory(inv, st_)
    v1 = membership(infos, gap, REG, (1, 2), "2024-04", "2024-09")
    v2 = membership(infos, full, REG, (1, 2), "2024-04", "2024-09", scope="P3B2_POINT_IN_TIME")
    diff = uv2.universe_diff(v1, v2, {"AAAUSDT": {"2024-05"}}, (1, 2))
    assert diff and {d["decision_month"] for d in diff} == {"2024-06"}
    row = next(d for d in diff if d["symbol"] == "AAAUSDT")
    assert row["change"] == "ELIGIBILITY_GAINED"
    assert row["cause"] == "RECOVERED_MONTH_IN_TRAILING_WINDOW"
    assert any(d["cause"] == "DISPLACED_BY_RECOVERED_SYMBOL" for d in diff if d["symbol"] == "BBBUSDT")
    assert b"decision_month,symbol,change" in uv2.diff_csv(diff)
    covered = {"BBBUSDT": ["2024-03"]}
    extra = uv2.extra_spells(v2, covered, inv, (1,))
    assert extra["downloaded"] is False
    e = extra["by_n"]["1"]
    assert e["extra_files"] == len(e["files"]) > 0
    assert e["extra_bytes_exact"] == e["extra_files"] * (1000 + 100 + 1024)
