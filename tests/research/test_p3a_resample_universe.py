"""T03 (resample), T04 (point-in-time invariance), T05 (migrations) and universe rules."""
from __future__ import annotations

from typing import Any

import pytest
from _p3a_helpers import DAY, HOUR, canon, ms

from src.research.history import lifecycle as lc
from src.research.history import universe as un
from src.research.history.resample import crosscheck, resample_1h
from src.research.history.timestamps import ArchiveError


def _hours(symbol: str, start: str, count: int) -> list[dict[str, Any]]:
    t0 = ms(start)
    return [canon(symbol, t0 + i * HOUR) for i in range(count)]


# --- T03: resampling ---------------------------------------------------------------------------

def test_t03_complete_groups_aggregate_correctly() -> None:
    rows = _hours("XUSDT", "2024-12-01T00:00:00", 24)
    h4, ledger4 = resample_1h(rows, "4h")
    d1, ledger1 = resample_1h(rows, "1d")
    assert (len(h4), len(d1), ledger4, ledger1) == (6, 1, [], [])
    assert [b["open_time_utc"] % (4 * HOUR) for b in h4] == [0] * 6
    day = d1[0]
    assert day["open"] == rows[0]["open"] and day["close"] == rows[-1]["close"]
    assert day["high"] == max(r["high"] for r in rows) and day["low"] == min(r["low"] for r in rows)
    assert day["volume"] == sum(r["volume"] for r in rows)
    assert day["trade_count"] == sum(r["trade_count"] for r in rows)
    assert day["close_time_utc"] == day["open_time_utc"] + DAY - 1
    assert day["quality_flags"] == "RESAMPLED_FROM_1H"


def test_t03_partial_groups_are_not_emitted_and_are_ledgered() -> None:
    # starts 08:00, ends 02:00 next day: first 4h bucket is complete, trailing one is not
    rows = _hours("XUSDT", "2024-07-26T08:00:00", 19)
    h4, ledger4 = resample_1h(rows, "4h")
    d1, ledger1 = resample_1h(rows, "1d")
    assert [b["open_time_utc"] for b in h4] == [ms(f"2024-07-26T{h:02d}:00:00") for h in
                                               (8, 12, 16, 20)]
    assert [(g.kind, g.interval, g.count) for g in ledger4] == [("INCOMPLETE_GROUP", "4h", 1)]
    assert d1 == []  # neither calendar day is fully covered
    assert sorted(g.open_time_utc for g in ledger1) == [ms("2024-07-26T00:00:00"),
                                                        ms("2024-07-27T00:00:00")]
    assert all(g.kind == "INCOMPLETE_GROUP" for g in ledger1)


def test_t03_missing_hour_inside_a_day_blocks_the_day_only() -> None:
    rows = [r for r in _hours("XUSDT", "2024-12-01T00:00:00", 48)
            if r["open_time_utc"] != ms("2024-12-01T05:00:00")]
    d1, ledger = resample_1h(rows, "1d")
    assert [b["open_time_utc"] for b in d1] == [ms("2024-12-02T00:00:00")]
    assert len(ledger) == 1 and ledger[0].count == 1
    h4, _ = resample_1h(rows, "4h")
    assert ms("2024-12-01T04:00:00") not in {b["open_time_utc"] for b in h4}  # bar 05:00 missing


def test_t03_unsupported_target_and_crosscheck_reports_without_fixing() -> None:
    with pytest.raises(ArchiveError):
        resample_1h([], "1w")
    rows = _hours("XUSDT", "2024-12-01T00:00:00", 24)
    d1, _ = resample_1h(rows, "1d")
    official = [dict(d1[0])]
    assert crosscheck(d1, official)["status"] == "MATCH"
    official[0]["volume"] *= 1 + 1e-6
    official[0]["high"] += 1
    report = crosscheck(d1, official)
    assert report["status"] == "MISMATCH"
    assert {d["field"] for d in report["differences"]} == {"volume", "high"}
    assert d1[0]["high"] != official[0]["high"]  # reported, never repaired


# --- universe rules ------------------------------------------------------------------------------

def _daily(first: str, last: str, volume: float, skip: set[str] | None = None) -> list[un.DailyBar]:
    out, t, end = [], ms(first), ms(last)
    while t <= end:
        key = f"{t}"
        if not skip or key not in skip:
            out.append(un.DailyBar(t, t + DAY - 1, volume))
        t += DAY
    return out


def _row(rows: list[dict[str, Any]], month: str, symbol: str) -> dict[str, Any]:
    return next(r for r in rows if r["decision_month"] == month and r["symbol"] == symbol)


def test_universe_age_completeness_ranking_and_missing_data() -> None:
    infos = [un.SymbolInfo("AUSDT", "2020-01"), un.SymbolInfo("BUSDT", "2020-01"),
             un.SymbolInfo("CUSDT", "2020-01"), un.SymbolInfo("YOUNGUSDT", "2024-08"),
             un.SymbolInfo("GHOSTUSDT", "2020-01"), un.SymbolInfo("UNKNOWNUSDT", None),
             un.SymbolInfo("USDCUSDT", "2020-01", "STABLECOIN_BASE")]
    skip_two = {str(ms("2024-09-10T00:00:00")), str(ms("2024-09-11T00:00:00"))}
    bars = {
        "AUSDT": _daily("2024-06-01", "2024-10-31", 100.0),
        "BUSDT": _daily("2024-06-01", "2024-10-31", 300.0),
        "CUSDT": _daily("2024-06-01", "2024-10-31", 900.0, skip_two),  # 28/30 = 93% < 95%
        "YOUNGUSDT": _daily("2024-08-20", "2024-10-31", 500.0),
        "USDCUSDT": _daily("2024-06-01", "2024-10-31", 9e9),
    }
    rows = un.compute_membership(infos, bars, ["2024-10"], top_n=1)
    by = {r["symbol"]: r for r in rows}
    assert by["BUSDT"]["reason"] == "ELIGIBLE" and by["BUSDT"]["rank"] == 1
    assert by["BUSDT"]["in_top_n"] == "true"
    assert by["AUSDT"]["rank"] == 2 and by["AUSDT"]["in_top_n"] == "false"  # eligible, not top-1
    assert by["CUSDT"]["reason"] == "COMPLETENESS_BELOW_95PCT"
    assert by["YOUNGUSDT"]["reason"] == "LISTING_AGE_BELOW_90D"
    assert by["GHOSTUSDT"]["reason"] == "NO_DATA_IN_TRAILING_WINDOW"
    assert by["UNKNOWNUSDT"]["reason"] == "LISTING_AGE_UNKNOWN"
    assert by["USDCUSDT"]["reason"] == "EXCLUDED_STABLECOIN_BASE"
    assert {r["screening"] for r in rows} == {"UNSCREENED"}
    assert {r["universe_scope"] for r in rows} == {"PILOT_NOT_SURVIVOR_COMPLETE"}


def test_universe_tolerates_one_missing_day() -> None:
    skip = {str(ms("2024-09-10T00:00:00"))}
    rows = un.compute_membership([un.SymbolInfo("AUSDT", "2020-01")],
                                 {"AUSDT": _daily("2024-06-01", "2024-10-31", 1.0, skip)},
                                 ["2024-10"])
    assert rows[0]["reason"] == "ELIGIBLE"  # 29/30 = 96.7%


def test_universe_age_basis_is_first_candle_else_conservative_month_end() -> None:
    bars = {"AUSDT": _daily("2024-07-26", "2024-10-31", 1.0), "BUSDT": _daily("2024-09-01", "2024-10-31", 1.0)}
    rows = un.compute_membership(
        [un.SymbolInfo("AUSDT", "2024-07"), un.SymbolInfo("BUSDT", "2020-01")], bars, ["2024-11"])
    # a 1d bar opens at 00:00 even if trading began later, so only its end is a safe instant
    assert _row(rows, "2024-11", "AUSDT")["age_basis"] == "FIRST_DAILY_BAR_END_LOWER_BOUND"
    assert _row(rows, "2024-11", "AUSDT")["listing_age_exact"].startswith("97d00h")
    with_1h = un.compute_membership(
        [un.SymbolInfo("AUSDT", "2024-07", None, ms("2024-07-26T08:00:00"))], bars, ["2024-11"])
    assert with_1h[0]["age_basis"] == "FIRST_CANDLE_1H"
    assert with_1h[0]["listing_age_exact"].startswith("97d16h00m")
    assert with_1h[0]["listing_age_days_display"] == 98
    assert _row(rows, "2024-11", "BUSDT")["age_basis"] == "MONTH_END_LOWER_BOUND"


# --- T04: look-ahead invariance --------------------------------------------------------------

def test_t04_future_data_cannot_change_past_membership() -> None:
    syms = ["AUSDT", "BUSDT", "CUSDT"]
    infos = [un.SymbolInfo(s, "2023-01") for s in syms]
    bars = {s: _daily("2024-01-01", "2024-09-30", 100.0 * (i + 1)) for i, s in enumerate(syms)}
    months = un.decision_months("2024-03", "2024-08")
    cutoff = "2024-05"
    baseline = un.compute_membership(infos, bars, months)

    cut_ms = un.month_start_ms(cutoff)
    perturbed: dict[str, list[un.DailyBar]] = {}
    for sym, series in bars.items():
        new = []
        for bar in series:
            if bar.open_time_ms >= cut_ms:
                if sym == "CUSDT":
                    continue  # delete this symbol's later months
                bar = un.DailyBar(bar.open_time_ms, bar.close_time_ms, bar.quote_volume * 1e6)
            new.append(bar)
        perturbed[sym] = new
    after = un.compute_membership(infos, perturbed, months)

    def upto(rows: list[dict[str, Any]]) -> bytes:
        return un.membership_csv([r for r in rows if r["decision_month"] <= cutoff])

    assert upto(baseline) == upto(after)
    # sanity: the perturbation does change later months, so the test can fail
    assert un.membership_csv(baseline) != un.membership_csv(after)


# --- T05: migrations -------------------------------------------------------------------------------

def test_t05_series_stay_separate_and_gap_fields_equal_p2() -> None:
    rndr = _hours("RNDRUSDT", "2024-07-21T00:00:00", 27)  # last open 2024-07-22T02:00
    render = _hours("RENDERUSDT", "2024-07-26T08:00:00", 40)
    assert rndr[-1]["open_time_utc"] == ms("2024-07-22T02:00:00")
    observed = {"RNDRUSDT": (rndr[0]["open_time_utc"], rndr[-1]["open_time_utc"]),
                "RENDERUSDT": (render[0]["open_time_utc"], render[-1]["open_time_utc"])}
    front = {"FRONTUSDT": (ms("2024-08-01T00:00:00"), ms("2024-08-27T02:00:00")),
             "SLFUSDT": (ms("2024-08-30T08:00:00"), ms("2024-09-30T23:00:00"))}
    gaps = lc.migration_gaps({**observed, **front})
    assert gaps == lc.P2_GAP_FIELDS
    assert gaps[("RNDRUSDT", "RENDERUSDT")] == {"open_time_delta_hours": 102,
                                                "missing_bar_count": 101,
                                                "announced_interruption_hours": 101}
    assert gaps[("FRONTUSDT", "SLFUSDT")] == {"open_time_delta_hours": 78,
                                              "missing_bar_count": 77,
                                              "announced_interruption_hours": 77}
    # no stitched rows: resampling never mixes symbols and invents nothing in the gap
    both = rndr + render
    h4, _ = resample_1h(both, "4h")
    assert {b["exchange_symbol"] for b in h4} == {"RNDRUSDT", "RENDERUSDT"}
    assert all(b["open_time_utc"] <= ms("2024-07-22T02:00:00") for b in h4 if b["exchange_symbol"] == "RNDRUSDT")
    assert all(b["open_time_utc"] >= ms("2024-07-26T08:00:00") for b in h4 if b["exchange_symbol"] == "RENDERUSDT")
    assert not [b for b in h4 if ms("2024-07-22T04:00:00") <= b["open_time_utc"] < ms("2024-07-26T08:00:00")]

    rows = lc.build_lifecycle_rows(
        {**observed, **front},
        {s: ("TRUE_FIRST", "TRUE_LAST") for s in {**observed, **front}},
        {"https://x/AMBUSDT-1h-2025-03.zip": 404},
    )
    by = {r["exchange_symbol"]: r for r in rows if r["event_type"] != "ARCHIVE_ABSENCE_OBSERVATION"}
    assert by["RNDRUSDT"]["successor_symbol"] == "RENDERUSDT"
    assert by["RENDERUSDT"]["predecessor_symbol"] == "RNDRUSDT"
    assert by["RENDERUSDT"]["valid_to"] == ""  # successor series continues
    assert {r["evidence_quality"] for r in rows} <= set(lc.EVIDENCE_QUALITIES)
    assert [r for r in rows if r["event_type"] == "ARCHIVE_ABSENCE_OBSERVATION"][0][
        "evidence_quality"] == "ARCHIVE_ABSENCE_ONLY"


def test_t05_render_age_is_counted_from_its_own_first_candle() -> None:
    bars = {"RENDERUSDT": _daily("2024-07-26", "2024-12-31", 1.0),
            "RNDRUSDT": _daily("2024-04-01", "2024-07-22", 1.0)}
    infos = [un.SymbolInfo("RENDERUSDT", "2024-07", None, ms("2024-07-26T08:00:00")),
             un.SymbolInfo("RNDRUSDT", "2021-11")]
    rows = un.compute_membership(infos, bars, ["2024-10", "2024-11"])
    assert _row(rows, "2024-10", "RENDERUSDT")["reason"] == "LISTING_AGE_BELOW_90D"
    assert _row(rows, "2024-11", "RENDERUSDT")["reason"] == "ELIGIBLE"
    assert _row(rows, "2024-10", "RENDERUSDT")["listing_age_exact"].startswith("66d16h")
    assert _row(rows, "2024-11", "RENDERUSDT")["listing_age_exact"].startswith("97d16h")
    # predecessor history does not rescue the successor, nor is it merged with it
    assert _row(rows, "2024-11", "RNDRUSDT")["reason"] == "NO_DATA_IN_TRAILING_WINDOW"
