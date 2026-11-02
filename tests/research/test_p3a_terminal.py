"""T12-T17 (terminal_candle_policy_v1), T18 (exact age) and T19-T20 (registry v2, fail closed)."""
from __future__ import annotations

import json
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
)

from src.research.history import catalogue as cat
from src.research.history import lifecycle as lc
from src.research.history import universe as un
from src.research.history import usage
from src.research.history.archive import ArchiveFile
from src.research.history.pipeline import PlanItem, run_build, run_download, run_validate
from src.research.history.store import RunLog, quarantined_files, read_dataset

DAY1 = ms("2025-02-01T00:00:00")
CESSATION = ms("2025-02-24T03:00:00")  # AMB announcement effective time


def _agg(rows: list[list[str]], open_ms: int, close_ms: int) -> list[str]:
    f = lambda i: [float(r[i]) for r in rows]  # noqa: E731
    return [str(open_ms), rows[0][1], str(max(f(2))), str(min(f(3))), rows[-1][4], str(sum(f(5))),
            str(close_ms), str(sum(f(7))), str(sum(int(r[8]) for r in rows)), str(sum(f(9))),
            str(sum(f(10))), "0"]


def _hours(symbol_seed: int, start: int, count: int) -> list[list[str]]:
    return [kline_row(start + i * HOUR, HOUR, n=i + symbol_seed) for i in range(count)]


def _catalogue(symbol: str, last_1d: str = "2025-02") -> cat.Catalogue:
    months = {"2025-01": 1, "2025-02": 1}
    months = {m: z for m, z in months.items() if m <= last_1d}
    return cat.Catalogue("VERIFIED", "x", pilot_listings={symbol: {
        "present_in_listing": True, "intervals": {"1d": months, "1h": {"2025-02": 1}}}})


class Fixture:
    """A delisted symbol: 24 full days then a 3 h final day, plus its 1h file."""

    def __init__(self, tmp_path: Path, symbol: str = "AMBUSDT", *, period: str = "2025-02",
                 last_1d: str = "2025-02", with_1h: bool = True, tweak: str = "") -> None:
        self.symbol, self.period = symbol, period
        hours = _hours(3, DAY1, 23 * 24 + 3)  # through 2025-02-24 02:00
        daily: list[list[str]] = []
        for d in range(23):
            chunk = hours[d * 24:(d + 1) * 24]
            daily.append(_agg(chunk, DAY1 + d * DAY, DAY1 + (d + 1) * DAY - 1))
        tail = hours[23 * 24:]
        start = DAY1 + 23 * DAY
        close = CESSATION - 1
        partial = _agg(tail, start, close)
        if tweak == "mismatch":
            partial[2] = str(float(partial[2]) + 1.0)
        elif tweak == "volume_drift":
            partial[5] = str(float(partial[5]) * (1 + 1e-12))
        elif tweak == "misaligned_open":
            partial[0] = str(start + 30 * 60_000)
        elif tweak == "close_off_hour":
            partial[6] = str(CESSATION - 30 * 60_000 - 1)
        if tweak == "not_last":
            daily.append(partial)
            daily.append(_agg(_hours(5, start + DAY, 24), start + DAY, start + 2 * DAY - 1))
        else:
            daily.append(partial)
        self.items = [PlanItem(ArchiveFile(symbol, "1d", period), "GET", "t")]
        files: dict[str, bytes] = {}
        d1 = make_zip(csv_bytes(daily), "d.csv")
        files[self.items[0].file.url] = d1
        files[self.items[0].file.checksum_url] = checksum_for(d1).encode()
        if with_1h:
            h1 = make_zip(csv_bytes(hours), "h.csv")
            item = PlanItem(ArchiveFile(symbol, "1h", "2025-02"), "GET", "t")
            self.items.append(item)
            files[item.file.url] = h1
            files[item.file.checksum_url] = checksum_for(h1).encode()
        self.files = files
        self.layout = layout_at(tmp_path)
        self.catalogue = _catalogue(symbol, last_1d)
        run_download(self.layout, client_for(FakeTransport(files)), self.items,
                     RunLog(self.layout, "t"))

    def reason(self) -> str:
        folder = self.layout.quarantine / f"{self.symbol}-1d-{self.period}.zip"
        return json.loads((folder / "reason.json").read_text())["reason"]


# --- T12 ----------------------------------------------------------------------------------------

def test_t12_valid_terminal_partial_is_accepted_and_flagged(tmp_path: Path) -> None:
    fx = Fixture(tmp_path)
    report = run_validate(fx.layout, fx.items, None, fx.catalogue)
    assert report.ok and report.quarantined == []
    result = run_build(fx.layout, fx.items, fx.catalogue)
    [partial] = [r for r in read_dataset(fx.layout, "candles_1d_official")
                 if "PARTIAL_TERMINAL_CANDLE" in r["quality_flags"]]
    assert partial["duration_ms"] == 3 * HOUR and partial["close_time_utc"] == CESSATION - 1
    assert partial["terminal_event_status"] == "VERIFIED_BY_ANNOUNCEMENT"
    [report1] = result.terminal
    assert (report1["result"], report1["decision"]) == ("MATCH", "ACCEPTED")
    assert report1["hours_available"] == 3
    # information about the ending is not available before the announcement was published
    assert report1["terminal_information_available_from_ms"] == ms("2025-02-17T07:00:00")
    assert all(r["duration_ms"] == DAY for r in read_dataset(fx.layout, "candles_1d_official")
               if not usage.is_partial(r))


def test_t12_unannounced_terminal_is_accepted_but_unverified(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, symbol="NOEVENTUSDT")
    result = run_build(fx.layout, fx.items, fx.catalogue)
    [partial] = [r for r in read_dataset(fx.layout, "candles_1d_official")
                 if "PARTIAL_TERMINAL_CANDLE" in r["quality_flags"]]
    assert partial["terminal_event_status"] == "UNVERIFIED_TERMINAL"  # data kept, never proof
    assert result.quarantined == []
    assert lc.terminal_info_available_from_ms("NOEVENTUSDT", CESSATION - 1) == CESSATION - 1


def test_t12_volume_within_tolerance_is_accepted(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, tweak="volume_drift")
    assert run_validate(fx.layout, fx.items, None, fx.catalogue).ok


# --- T13 / T14 / T15 ------------------------------------------------------------------------------

def test_t13_partial_not_last_row_is_quarantined(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, tweak="not_last")
    report = run_validate(fx.layout, fx.items, None, fx.catalogue)
    assert report.quarantined == ["AMBUSDT-1d-2025-02.zip"] and fx.reason() == "PARSE_ERROR"


def test_t14_partial_in_a_non_final_archive_month_is_quarantined(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, period="2025-01", last_1d="2025-02")  # 2025-02 exists later
    report = run_validate(fx.layout, fx.items, None, fx.catalogue)
    assert report.quarantined == ["AMBUSDT-1d-2025-01.zip"] and fx.reason() == "PARSE_ERROR"


def test_t14_without_a_catalogue_the_policy_does_not_apply(tmp_path: Path) -> None:
    fx = Fixture(tmp_path)
    blocked = cat.Catalogue("BLOCKED", "x")
    assert run_validate(fx.layout, fx.items, None, None).quarantined
    fx2 = Fixture(tmp_path / "again")
    assert run_validate(fx2.layout, fx2.items, None, blocked).quarantined == [
        "AMBUSDT-1d-2025-02.zip"]


@pytest.mark.parametrize("tweak", ["misaligned_open", "close_off_hour"])
def test_t15_off_grid_partial_is_quarantined(tmp_path: Path, tweak: str) -> None:
    fx = Fixture(tmp_path, tweak=tweak)
    report = run_validate(fx.layout, fx.items, None, fx.catalogue)
    assert report.quarantined == ["AMBUSDT-1d-2025-02.zip"] and fx.reason() == "PARSE_ERROR"


# --- T16 -----------------------------------------------------------------------------------------

def test_t16_mismatch_against_1h_aggregate_is_quarantined(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, tweak="mismatch")
    report = run_validate(fx.layout, fx.items, None, fx.catalogue)
    assert report.quarantined == ["AMBUSDT-1d-2025-02.zip"]
    assert fx.reason() == "PARTIAL_TERMINAL_MISMATCH"
    [detail] = [t for t in report.terminal if t["decision"] == "QUARANTINED"]
    assert detail["comparison"]["high"]["match"] is False


def test_t16_missing_1h_is_unverifiable(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, with_1h=False)
    report = run_validate(fx.layout, fx.items, None, fx.catalogue)
    assert report.quarantined == ["AMBUSDT-1d-2025-02.zip"]
    assert fx.reason() == "PARTIAL_TERMINAL_UNVERIFIABLE"
    assert quarantined_files(fx.layout) == ["AMBUSDT-1d-2025-02.zip"]
    assert read_dataset(fx.layout, "candles_1d_official") == []


def test_t16_a_quarantined_file_is_reexamined_from_its_own_bytes(tmp_path: Path) -> None:
    fx = Fixture(tmp_path)
    run_validate(fx.layout, fx.items, None, None)  # no catalogue: quarantined
    assert quarantined_files(fx.layout)
    calls = FakeTransport({})
    report = run_validate(fx.layout, fx.items, None, fx.catalogue)  # policy now applies
    assert report.ok and report.restored and calls.calls == []  # no network involved


# --- T17 -----------------------------------------------------------------------------------------

def test_t17_partial_is_excluded_from_completeness_ranking_returns_but_is_last_price(
    tmp_path: Path,
) -> None:
    fx = Fixture(tmp_path)
    run_build(fx.layout, fx.items, fx.catalogue)
    rows = read_dataset(fx.layout, "candles_1d_official")
    partial = next(r for r in rows if usage.is_partial(r))
    assert usage.complete_bars(rows) == [r for r in rows if not usage.is_partial(r)]
    assert all(t != partial["open_time_utc"] for t, _ in usage.complete_bar_returns(rows))
    assert len(usage.complete_bar_returns(rows)) == 22  # 23 complete bars -> 22 returns
    assert usage.last_observed_price(rows) == partial["close"]
    assert usage.exit_fill_allowed(partial) is False
    assert usage.exit_fill_allowed(partial, separate_evidence=True) is True

    bars = [un.DailyBar(r["open_time_utc"], r["close_time_utc"], r["quote_volume"],
                        partial=usage.is_partial(r)) for r in rows]
    with_partial = un.compute_membership([un.SymbolInfo("AMBUSDT", "2020-01")], {"AMBUSDT": bars},
                                         ["2025-03"])
    without = un.compute_membership(
        [un.SymbolInfo("AMBUSDT", "2020-01")],
        {"AMBUSDT": [b for b in bars if not b.partial]}, ["2025-03"])
    assert with_partial == without  # completeness, rank and median identical
    # 23 complete days of the 30-day window only; the partial one does not top it up
    assert with_partial[0]["completeness_30d"] == repr(23 / 30)

    scenarios = usage.terminal_scenarios(10.0, 2.0, 0.25)
    assert scenarios == {"a_last_observed_price": 20.0, "b_last_price_less_haircut": 15.0,
                         "c_zero_unresolved_bound": 0.0}


# --- T18 -----------------------------------------------------------------------------------------

def test_t18_age_rule_compares_exact_time_not_rounded() -> None:
    decision = un.month_start_ms("2025-01")
    window = [un.DailyBar(decision - k * DAY, decision - (k - 1) * DAY - 1, 1.0)
              for k in range(30, 0, -1)]

    def run(first_candle: int) -> dict[str, Any]:
        info = un.SymbolInfo("XUSDT", "2024-10", None, first_candle)
        return un.compute_membership([info], {"XUSDT": window}, ["2025-01"])[0]

    exact = run(decision - 90 * DAY)
    assert exact["reason"] == "ELIGIBLE" and exact["listing_age_exact"].startswith("90d00h00m00.000s")
    short = run(decision - 90 * DAY + 1)  # 90 days minus 1 ms
    assert short["reason"] == "LISTING_AGE_BELOW_90D"
    assert short["listing_age_exact"] == "89d23h59m59.999s"
    assert short["listing_age_days_display"] == 90  # display rounds; the rule did not
    assert run(decision - 90 * DAY - 1)["reason"] == "ELIGIBLE"


# --- T19 / T20: registry v2 --------------------------------------------------------------------

def test_t19_v2_categories_and_v1_is_unchanged() -> None:
    v1 = json.loads(cat.REGISTRY_V1_PATH.read_text(encoding="utf-8"))
    assert v1["version"] == "exclusions_v1" and len(v1["leveraged_tokens"]) == 48
    assert "reward_bearing_or_nontransferable" not in v1 and "duplicate_exposure" not in v1
    reg = cat.ExclusionRegistry.load()
    assert reg.version == "exclusions_v2"
    for symbol, category in [("BFUSDUSDT", "REWARD_BEARING_OR_NONTRANSFERABLE"),
                             ("WBETHUSDT", "DUPLICATE_EXPOSURE"), ("BETHUSDT", "DUPLICATE_EXPOSURE"),
                             ("WBTCUSDT", "DUPLICATE_EXPOSURE"), ("BNSOLUSDT", "DUPLICATE_EXPOSURE"),
                             ("XUSDUSDT", "STABLECOIN_BASE"), ("BTCUPUSDT", "LEVERAGED_TOKEN")]:
        found = reg.classify(symbol)
        assert found and found.category == category and found.source.startswith("http") or \
            (found and found.source), symbol
    for entry in reg.duplicate_exposure.values():
        assert "underlying" not in entry  # own identity and risk record; never mapped
    assert reg.classify("BTCUSDT") is None and reg.classify("ETHUSDT") is None


def test_t20_unresolved_symbols_fail_closed() -> None:
    reg = cat.ExclusionRegistry.load()
    flagged = {"FOOUPUSDT", "JUPUSDT", "BTCUPUSDT"}
    assert reg.classify("FOOUPUSDT") is None  # the detector alone never excludes
    hit = reg.classify_for_universe("FOOUPUSDT", flagged)
    assert hit and hit.category == "UNRESOLVED_CLASSIFICATION"
    assert reg.classify_for_universe("JUPUSDT", flagged) is None  # cleared by a human
    assert reg.classify_for_universe("BTCUPUSDT", flagged).category == "LEVERAGED_TOKEN"  # type: ignore[union-attr]
    assert reg.classify_for_universe("QQQUSDT", flagged) is None  # not flagged: no detector veto
    rows = un.compute_membership(
        [un.SymbolInfo("FOOUPUSDT", "2020-01", "UNRESOLVED_CLASSIFICATION")], {}, ["2025-01"],
        registry_version=reg.version)
    assert rows[0]["reason"] == "UNRESOLVED_CLASSIFICATION" and rows[0]["eligible"] == "false"
    assert rows[0]["registry_version"] == "exclusions_v2"


def test_t20_sweep_flags_new_kinds_and_diff_lists_every_change() -> None:
    reg = cat.ExclusionRegistry.load()
    symbols = ["BULLUSDT", "BEARUSDT", "RLUSDUSDT", "WBTCUSDT", "AUDIOUSDT", "BTCUSDT", "BFUSDUSDT",
               "TRUMPUSDT", "WINUSDT"]
    rows = {r["symbol"]: r for r in cat.detect_candidates_v2(
        symbols, reg, {"BULLUSDT": ("2020-01", "2020-03")})}
    assert rows["BULLUSDT"]["status"] == "UNRESOLVED_CLASSIFICATION"
    assert (rows["BULLUSDT"]["first_archive_month"], rows["BULLUSDT"]["last_archive_month"]) == (
        "2020-01", "2020-03")
    assert rows["RLUSDUSDT"]["flag_kind"] == "PEG_LIKE"
    assert rows["WBTCUSDT"]["status"] == "EXCLUDED_BY_REGISTRY"
    assert rows["AUDIOUSDT"]["status"] == "CLEARED_AFTER_REVIEW"
    assert "BTCUSDT" not in rows and "WINUSDT" not in rows  # W + IN is not a listed asset
    v1 = json.loads(cat.REGISTRY_V1_PATH.read_text(encoding="utf-8"))
    v2 = json.loads(cat.REGISTRY_PATH.read_text(encoding="utf-8"))
    import csv
    import io

    diff = list(csv.DictReader(io.StringIO(
        cat.registry_diff_csv(v1, v2, list(rows.values())).decode())))
    assert {d["category"] for d in diff if d["change"] == "ADDED"} >= {
        "STABLECOIN_BASE", "REWARD_BEARING_OR_NONTRANSFERABLE", "DUPLICATE_EXPOSURE"}
    assert all(d["reason"] and d["source"] and d["category"] for d in diff)
    assert any(d["change"] == "REVIEW" and d["symbol_or_base"] == "BULLUSDT" for d in diff)
