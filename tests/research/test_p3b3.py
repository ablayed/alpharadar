"""P3b-3 tests: T47-T53 plus policy and diagnostic checks. Synthetic fixtures, no network."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _p3a_helpers import (
    HOUR,
    checksum_for,
    csv_bytes,
    kline_row,
    layout_at,
    ms,
    make_zip,
)

from src.research.history import halt_build, rowpolicy, selection, store, valuation
from src.research.history.archive import canonical_rows, parse_kline_rows
from src.research.history.store import Layout, canonical_json, write_content_manifest, write_partitions

MIN = 60_000
T0 = ms("2024-02-01T00:00:00")
ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------

def price_row(open_ms: int, price: float, *, close_ms: int | None = None, trades: int = 5,
              volume: float = 10.0) -> list[str]:
    close = open_ms + HOUR - 1 if close_ms is None else close_ms
    return [str(open_ms), str(price), str(price * 1.01), str(price * 0.99), str(price), str(volume),
            str(close), str(price * volume), str(trades), str(volume / 2), str(price * volume / 2), "0"]


def fixed_zip(payload: bytes) -> bytes:
    """A ZIP with fixed bytes (no wall-clock timestamp), like a stored raw file."""
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(zipfile.ZipInfo("d.csv", date_time=(2024, 1, 1, 0, 0, 0)), payload)
    return buffer.getvalue()


def evaluate(rows: list[list[str]], *, name: str = "AAAUSDT-1h-2024-02.zip", checksum: str | None = "ok",
             m1: dict[int, dict[str, Any]] | None = None) -> rowpolicy.RowOutcome:
    blob = fixed_zip(csv_bytes(rows))
    text = checksum_for(blob) if checksum == "ok" else checksum
    return rowpolicy.evaluate_hourly_file(blob, text, name, name.split("-")[0], m1_rows=m1)


def halted_file() -> list[list[str]]:
    """Hours 0-3 normal, hour 4 a zero-trade placeholder closed early, hour 5 absent, 6-9 normal."""
    rows = [price_row(T0 + h * HOUR, 10.0 + h) for h in range(4)]
    rows.append(price_row(T0 + 4 * HOUR, 14.0, close_ms=T0 + 4 * HOUR + 2_453_799, trades=0, volume=0.0))
    rows += [price_row(T0 + h * HOUR, 10.0 + h) for h in range(6, 10)]
    return rows


# ---------------------------------------------------------------------------------------------
# T47 / T48: partial observations
# ---------------------------------------------------------------------------------------------

def test_t47_zero_trade_shortened_row_becomes_an_observation_and_the_hour_is_a_gap() -> None:
    out = evaluate(halted_file())
    assert out.outcome == rowpolicy.RECOVERED and out.markers == 1
    [obs] = out.observations
    assert obs["quality_flags"] == "PARTIAL_UNRECONCILED"
    assert obs["zero_trade"] is True and obs["trade_count"] == 0
    assert obs["close_offset_ms"] == HOUR - 1 - 2_453_799 + 1 - 1 + 0 or obs["close_offset_ms"] > 0
    assert obs["close_offset_ms"] == (T0 + 4 * HOUR + HOUR - 1) - (T0 + 4 * HOUR + 2_453_799)
    assert obs["next_open_gap_hours"] == 1.0  # the next row opens an hour after the expected end
    assert obs["halt_inference"] == "LIKELY_HALT"
    for field, expected in (("open", 14.0), ("high", 14.0 * 1.01), ("low", 14.0 * 0.99),
                            ("close", 14.0), ("volume", 0.0), ("quote_volume", 0.0),
                            ("taker_buy_base", 0.0), ("taker_buy_quote", 0.0)):
        assert obs[field] == pytest.approx(expected)  # every raw field preserved
    opens = [r["open_time_utc"] for r in out.kept_rows]
    assert len(opens) == 8 and T0 + 4 * HOUR not in opens and T0 + 5 * HOUR not in opens  # not filled
    [gap] = [g for g in out.ledger if g.kind == "MISSING_BARS"]
    assert (gap.open_time_utc, gap.count) == (T0 + 4 * HOUR, 2)  # the observed hour + the absent hour
    assert all(r["quality_flags"] == "" for r in out.kept_rows)


def test_t48_shortened_row_with_real_trades_off_the_minute_grid_is_preserved() -> None:
    rows = [price_row(T0, 10.0), price_row(T0 + HOUR, 11.0, close_ms=T0 + HOUR + HOUR - 1 - 999,
                                           trades=4471, volume=465661.37)]
    rows += [price_row(T0 + 6 * HOUR, 12.0)]
    out = evaluate(rows)
    [obs] = out.observations
    assert obs["zero_trade"] is False and obs["trade_count"] == 4471
    assert obs["volume"] == 465661.37 and obs["close_offset_ms"] == 999
    assert obs["halt_inference"] == "LIKELY_HALT" and obs["next_open_gap_hours"] == 4.0
    assert [r["open_time_utc"] for r in out.kept_rows] == [T0, T0 + 6 * HOUR]


def test_a_shortened_row_followed_immediately_by_the_next_hour_is_unknown_not_a_halt() -> None:
    rows = [price_row(T0, 10.0, close_ms=T0 + HOUR - 1 - 500), price_row(T0 + HOUR, 11.0)]
    [obs] = evaluate(rows).observations
    assert obs["next_open_gap_hours"] == 0.0 and obs["halt_inference"] == "UNKNOWN"
    [last] = evaluate([price_row(T0, 10.0), price_row(T0 + HOUR, 11.0, close_ms=T0 + HOUR + 5 * MIN)]
                      ).observations
    assert last["next_open_gap_hours"] is None and last["halt_inference"] == "UNKNOWN"


# ---------------------------------------------------------------------------------------------
# T49: hard invariants keep file-level quarantine
# ---------------------------------------------------------------------------------------------

def _with(bad: list[str], extra: list[list[str]] | None = None) -> list[list[str]]:
    return [price_row(T0, 10.0), bad, *(extra or []), price_row(T0 + 6 * HOUR, 12.0)]


@pytest.mark.parametrize("label,rows,reason", [
    ("negative_volume", _with(price_row(T0 + HOUR, 10.0, volume=-1.0)), "NEGATIVE_VOLUME_OR_TRADES"),
    ("negative_trades", _with(price_row(T0 + HOUR, 10.0, trades=-3)), "NEGATIVE_VOLUME_OR_TRADES"),
    ("close_before_open", _with(price_row(T0 + HOUR, 10.0, close_ms=T0 + HOUR - 5)), "CLOSE_BEFORE_OPEN"),
    ("duration_exceeds", _with(price_row(T0 + HOUR, 10.0, close_ms=T0 + 2 * HOUR + 5)),
     "DURATION_EXCEEDS_INTERVAL"),
    ("open_off_grid", _with(price_row(T0 + HOUR + 1_000, 10.0)), "OPEN_OFF_GRID"),
])
def test_t49_hard_invariant_anywhere_keeps_the_whole_file_quarantined(
    label: str, rows: list[list[str]], reason: str
) -> None:
    rows = rows + [price_row(T0 + 8 * HOUR, 9.0, close_ms=T0 + 8 * HOUR + 100)]  # a shortened row too
    out = evaluate(rows)
    assert out.outcome == rowpolicy.STILL and reason in out.reason, label
    assert out.kept_rows == [] and out.observations == []  # nothing salvaged, nothing repaired


def test_t49_ohlc_overlap_duplicates_and_structure_stay_file_level() -> None:
    bad_ohlc = price_row(T0 + HOUR, 10.0)
    bad_ohlc[2] = "5.0"  # high below the open
    assert evaluate(_with(bad_ohlc)).reason == "OHLC_INVARIANT"
    overlap = [price_row(T0, 10.0), price_row(T0 + HOUR, 10.0, close_ms=T0 + HOUR + 2 * HOUR),
               price_row(T0 + 2 * HOUR, 10.0)]
    assert "OVERLAPS_NEXT_ROW" in evaluate(overlap).reason
    conflict = [price_row(T0, 10.0), price_row(T0, 11.0)]
    assert evaluate(conflict).reason == "CONFLICTING_DUPLICATE"
    assert evaluate([price_row(T0, 10.0), price_row(T0, 10.0)]).outcome == rowpolicy.RECOVERED  # exact dup
    assert evaluate([["1", "2", "3"]]).reason == "COLUMN_COUNT"
    junk = price_row(T0, 10.0)
    junk[1] = "abc"
    assert evaluate([junk]).reason == "NON_NUMERIC_FIELD"
    blob = make_zip(csv_bytes([price_row(T0, 10.0)]), "d.csv")
    assert rowpolicy.evaluate_hourly_file(blob, checksum_for(blob + b"x"), "AAAUSDT-1h-2024-02.zip",
                                          "AAAUSDT").reason == "CHECKSUM_FAILURE"
    assert rowpolicy.evaluate_hourly_file(blob, None, "AAAUSDT-1h-2024-02.zip",
                                          "AAAUSDT").reason == "COMPANION_MISSING"
    assert rowpolicy.evaluate_hourly_file(b"not a zip", checksum_for(b"not a zip"),
                                          "AAAUSDT-1h-2024-02.zip", "AAAUSDT").reason == "ZIP_OR_CSV_STRUCTURE"


# ---------------------------------------------------------------------------------------------
# T50: reconcilable rows keep the partial_session path
# ---------------------------------------------------------------------------------------------

def _m1(start: int, count: int) -> dict[int, dict[str, Any]]:
    rows = parse_kline_rows(csv_bytes([kline_row(start + i * MIN, MIN, n=i + 3) for i in range(count)]),
                            interval="1m")
    return {r["open_time_utc"]: r for r in canonical_rows(rows, symbol="AAAUSDT", source_file="m",
                                                           source_sha256="0" * 64)}


def _agg_row(rows: dict[int, dict[str, Any]], start: int, minutes: int, tweak: float = 0.0) -> list[str]:
    sel = [rows[start + i * MIN] for i in range(minutes)]
    return [str(start), str(sel[0]["open"]), str(max(r["high"] for r in sel) + tweak),
            str(min(r["low"] for r in sel)), str(sel[-1]["close"]), str(sum(r["volume"] for r in sel)),
            str(start + minutes * MIN - 1), str(sum(r["quote_volume"] for r in sel)),
            str(sum(r["trade_count"] for r in sel)), str(sum(r["taker_buy_base"] for r in sel)),
            str(sum(r["taker_buy_quote"] for r in sel)), "0"]


def test_t50_reconcilable_shortened_row_takes_the_partial_session_path_not_a_marker() -> None:
    minutes = _m1(T0 + 2 * HOUR, 60)
    rows = [price_row(T0, 10.0), price_row(T0 + HOUR, 11.0), _agg_row(minutes, T0 + 2 * HOUR, 40),
            price_row(T0 + 3 * HOUR, 12.0)]
    out = evaluate(rows, m1=minutes)
    assert out.accepted_partial_session == 1 and out.observations == []
    part = next(r for r in out.kept_rows if r["duration_ms"] == 40 * MIN)
    assert part["quality_flags"] == "PARTIAL_SESSION_CANDLE" and part["reconciled_against"] == "1m"
    # the same row without the finer bars, or with a mismatching aggregate, is only an observation
    assert evaluate(rows).markers == 1
    bad = [price_row(T0, 10.0), _agg_row(minutes, T0 + 2 * HOUR, 40, tweak=1.0)]
    assert evaluate(bad, m1=minutes).markers == 1 and evaluate(bad, m1=minutes).accepted_partial_session == 0


# ---------------------------------------------------------------------------------------------
# T51: gap-aware valuation
# ---------------------------------------------------------------------------------------------

def bar(i: int, price: float) -> dict[str, Any]:
    return {"open_time_utc": T0 + i * HOUR, "close_time_utc": T0 + (i + 1) * HOUR - 1,
            "open": price, "close": price}


# 10 hours at 10, a 4-day (96 h) gap, then a reopen at 2
GAP_BARS = [bar(i, 10.0) for i in range(10)] + [bar(106 + i, 2.0) for i in range(5)]
MID_GAP = T0 + (10 + 48) * HOUR  # a mid-gap day


def test_t51_as_of_value_is_the_last_price_marked_stale_never_the_reopen() -> None:
    mark = valuation.as_of_mark(GAP_BARS, MID_GAP)
    assert mark is not None and mark["price"] == 10.0 and mark["status"] == "STALE"
    assert mark["age_hours"] == pytest.approx(48 + 1, abs=1.01)  # age grows while inside the gap
    assert mark["price"] != 2.0
    assert valuation.as_of_mark(GAP_BARS, T0 + 3 * HOUR + 30 * MIN)["status"] == "FRESH"  # type: ignore[index]
    later = valuation.as_of_mark(GAP_BARS, T0 + 106 * HOUR + 30 * MIN)
    assert later is not None and later["price"] == 10.0  # reopening bar not yet closed


def test_t51_retrospective_result_includes_the_reopen_price() -> None:
    retro = valuation.retrospective_mark(GAP_BARS, MID_GAP)
    assert retro is not None and retro["price"] == 2.0
    assert retro["source"] == "FIRST_TRADE_AFTER_REOPEN" and retro["available_from"] == T0 + 106 * HOUR
    assert valuation.retrospective_pnl(GAP_BARS, 1.0, 10.0, MID_GAP) == -8.0
    assert valuation.retrospective_mark(GAP_BARS, T0 + 5 * HOUR + 1)["source"] == "LAST_OBSERVED"  # type: ignore[index]


def test_t51_no_fill_in_a_gap_and_a_stop_executes_at_the_reopen() -> None:
    assert valuation.fill_allowed(GAP_BARS, MID_GAP) is False
    assert valuation.fill_allowed(GAP_BARS, T0 + 3 * HOUR + 5) is True
    exit_in_gap = valuation.stop_exit(GAP_BARS, MID_GAP, trigger_price=9.0)
    assert exit_in_gap == {"price": 2.0, "time": T0 + 106 * HOUR, "source": "FIRST_TRADE_AFTER_REOPEN"}
    normal = valuation.stop_exit(GAP_BARS, T0 + 3 * HOUR + 5, trigger_price=9.0)
    assert normal is not None and normal["price"] == 9.0 and normal["source"] == "TRIGGER"


def test_t51_label_endpoints_and_censoring() -> None:
    inside = valuation.label_endpoint(GAP_BARS, T0 + 5 * HOUR, 60, max_gap_hours=24)  # t+h in the gap
    assert inside["status"] == "CENSORED_BY_GAP" and inside["gap_hours"] == 96
    kept = valuation.label_endpoint(GAP_BARS, T0 + 5 * HOUR, 60, max_gap_hours=200)  # gap <= G
    assert kept["status"] == "OBSERVED" and kept["price"] == 10.0
    crossed = valuation.label_endpoint(GAP_BARS, T0 + 5 * HOUR, 104, max_gap_hours=24)  # endpoint observed
    assert crossed["status"] == "OBSERVED" and crossed["price"] == 2.0 and crossed["path_crossed_gap"]
    assert valuation.label_endpoint(GAP_BARS, T0 + 100 * HOUR, 1000)["status"] == "CENSORED_END_OF_SERIES"


def test_t51_returns_across_a_gap_are_gap_returns_and_stay_out_of_volatility() -> None:
    contiguous, gaps = valuation.split_returns(GAP_BARS)
    assert len(contiguous) == 9 + 4 and all(r == 0.0 for r in contiguous)
    [gap] = gaps
    assert gap["duration_hours"] == 96 and gap["log_return"] == pytest.approx(math.log(2 / 10))
    assert valuation.contiguous_volatility(GAP_BARS) == 0.0  # the crash is not in the volatility
    naive = math.sqrt((math.log(2 / 10) ** 2) / (len(contiguous) + 1))
    assert naive > 0.0  # counting it as a 1h return would have produced a large value


# ---------------------------------------------------------------------------------------------
# build: T47 (v3 side), T52, T53
# ---------------------------------------------------------------------------------------------

def v2_world(tmp_path: Path) -> Layout:
    layout = layout_at(tmp_path)
    syms = {"AAAUSDT": [price_row(T0 + h * HOUR, 5.0) for h in range(20)],
            "CCCUSDT": [price_row(T0 + h * HOUR, 7.0) for h in range(20)]}
    hashes: dict[str, str] = {}
    total = 0
    for symbol, raw in syms.items():
        rows = canonical_rows(parse_kline_rows(csv_bytes(raw), interval="1h"), symbol=symbol,
                              source_file="v2.zip", source_sha256="1" * 64)
        summary = write_partitions(layout, "candles_1h_v2", rows, prune=False)
        hashes[symbol] = summary["dataset_hash"]
        total += summary["row_count"]
    write_content_manifest(layout, "dataset_candles_1h_v2", {
        "dataset": "candles_1h_v2", "dataset_hash": "v2hash", "row_count": total,
        "symbol_hashes": hashes})
    return layout


def recovered_outcomes() -> list[rowpolicy.RowOutcome]:
    first = evaluate(halted_file(), name="AAAUSDT-1h-2024-03.zip")
    # shift to March so the months do not collide with the v2 rows
    for row in (*first.kept_rows, *first.observations):
        row["open_time_utc"] += 29 * 24 * HOUR
        row["close_time_utc"] += 29 * 24 * HOUR
    other = evaluate([price_row(ms("2024-03-05T00:00:00"), 3.0)], name="BBBUSDT-1h-2024-03.zip")
    bad = evaluate(_with(price_row(T0 + HOUR, 10.0, volume=-1.0)), name="DDDUSDT-1h-2024-03.zip")
    return [first, other, bad]


def v2_bytes(layout: Layout) -> dict[str, str]:
    return {str(p.relative_to(layout.root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(layout.dataset_dir("candles_1h_v2").rglob("*.parquet"))}


def test_t47_v3_is_v2_plus_the_recovered_rows_with_observations_kept_apart(tmp_path: Path) -> None:
    layout = v2_world(tmp_path)
    outcomes = recovered_outcomes()
    result = halt_build.build_v3(layout, outcomes)
    v3 = store.read_dataset(layout, "candles_1h_v3")
    assert result.rows_v2 == 40 and result.rows_recovered == 8 + 1 and len(v3) == 40 + 9
    assert {r["exchange_symbol"] for r in v3} == {"AAAUSDT", "BBBUSDT", "CCCUSDT"}  # DDD stays out
    obs = store.read_dataset(layout, "candles_1h_partial_observations")
    assert len(obs) == 1 and obs[0]["zero_trade"] is True and obs[0]["halt_inference"] == "LIKELY_HALT"
    assert all(o["quality_flags"] == "PARTIAL_UNRECONCILED" for o in obs)
    assert not any(r["quality_flags"] == "PARTIAL_UNRECONCILED" for r in v3)  # never a bar
    assert [g.kind for g in result.ledger if g.kind == "MISSING_BARS"]  # the gap is in the ledger


def test_t52_v2_is_untouched_and_v3_is_deterministic_across_two_builds(tmp_path: Path) -> None:
    layout = v2_world(tmp_path)
    before = v2_bytes(layout)
    manifest_before = (layout.content_manifests / "dataset_candles_1h_v2.json").read_bytes()
    outcomes = recovered_outcomes()
    first = halt_build.build_v3(layout, outcomes)
    manifests = {p.name: p.read_bytes() for p in sorted(layout.content_manifests.glob("*.json"))}
    second = halt_build.build_v3(layout, recovered_outcomes())
    assert (first.dataset_hash_v3, first.dataset_hash_obs) == (second.dataset_hash_v3,
                                                               second.dataset_hash_obs)
    assert first.symbol_hashes == second.symbol_hashes
    assert manifests == {p.name: p.read_bytes() for p in sorted(layout.content_manifests.glob("*.json"))}
    assert v2_bytes(layout) == before  # candles_1h_v2 parquet files byte-identical
    assert (layout.content_manifests / "dataset_candles_1h_v2.json").read_bytes() == manifest_before
    # untouched symbols reuse their v2 hash: the v3 hash of CCC is exactly its v2 hash
    v2 = json.loads(manifest_before)["symbol_hashes"]
    assert first.symbol_hashes["CCCUSDT"] == v2["CCCUSDT"]
    assert first.symbol_hashes["AAAUSDT"] != v2["AAAUSDT"]  # AAA gained rows


def test_t52_committed_artifacts_and_frozen_inputs_are_unchanged() -> None:
    if subprocess.run(["git", "rev-parse", "--git-dir"], cwd=ROOT, capture_output=True,
                      check=False).returncode != 0:
        pytest.skip("not a git checkout")
    diff = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "artifacts/p3a", "artifacts/p3b1",
                           "artifacts/p3b2", "docs/research/P3A_HISTORICAL_FOUNDATION.md",
                           "docs/research/P3B1_UNIVERSE_DAILY.md", "docs/research/P3B2_HOURLY.md"],
                          cwd=ROOT, check=False)
    assert diff.returncode == 0
    snapshot = ROOT / "artifacts" / "p3b3" / "frozen_inputs.json"
    if snapshot.exists() and (ROOT / "data" / "research").exists():
        from src.research.history.cli_p3b3 import frozen_snapshot

        assert json.loads(snapshot.read_text()) == frozen_snapshot(Layout(ROOT / "data" / "research"))


def test_t53_membership_does_not_depend_on_hourly_datasets_at_all() -> None:
    for name in ("universe.py", "universe_v2.py", "p3b1.py"):
        source = (ROOT / "src" / "research" / "history" / name).read_text(encoding="utf-8")
        assert "candles_1h_v3" not in source and "candles_1h_partial_observations" not in source, name
        assert "candles_1h" not in source or name == "p3b1.py" and "candles_1h" not in source.split(
            "def membership", 1)[1].split("def membership_parquet", 1)[0]
    from test_p3b1 import test_t26_nothing_after_m_changes_membership_up_to_m as t26
    from test_p3b2 import test_t41_future_halt_outcomes_and_corporate_actions_never_reach_membership as t41

    import _pytest.monkeypatch as mp

    with mp.MonkeyPatch.context() as monkeypatch:
        t26(monkeypatch)
        t41(monkeypatch)  # the earlier information-boundary tests still hold with v3 present


# ---------------------------------------------------------------------------------------------
# resolution, labels, diagnostics
# ---------------------------------------------------------------------------------------------

def test_resolution_csv_uses_the_renamed_label_and_one_row_per_file() -> None:
    outcomes = recovered_outcomes()
    last = {("AAAUSDT", "1h"): "2024-06", ("BBBUSDT", "1h"): "2024-03", ("DDDUSDT", "1h"): "2024-12"}
    text = halt_build.resolution_csv(outcomes, last).decode()
    lines = text.strip().splitlines()
    assert len(lines) == 1 + 3
    assert "SERIES_CONTINUES_AFTER_EVENT" in text and "TEMPORARY_HALT_SERIES_CONTINUES" not in text
    assert "FINAL_ARCHIVE_MONTH" in text and "RECOVERED_WITH_MARKERS" in text and "STILL_QUARANTINED" in text
    assert "NEGATIVE_VOLUME_OR_TRADES" in text


def test_selection_metrics_use_contiguous_returns_and_separate_gap_returns() -> None:
    month = ms("2024-02-01T00:00:00")
    opens = np.array([month + h * HOUR for h in (0, 1, 2, 3, 10, 11)], dtype=np.int64)
    closes = np.array([100.0, 101.0, 100.0, 102.0, 50.0, 51.0])
    from collections import Counter

    hist: Counter[str] = Counter()
    [rec] = selection.symbol_records("XUSDT", opens, closes, {"2024-02"}, hist)
    assert rec["recovered"] is True and rec["n_gap_returns"] == 1
    assert rec["gap_abs_max"] == pytest.approx(abs(math.log(50 / 102)))
    assert rec["rms_contiguous_return"] is not None and rec["rms_contiguous_return"] < 0.05
    assert rec["abs_month_return"] == pytest.approx(abs(math.log(51 / 100)))
    assert rec["coverage"] == pytest.approx(6 / (29 * 24))
    assert rec["max_drawdown"] == pytest.approx((102 - 50) / 102)
    assert hist["within_month:4-6h"] == 1 and hist["recovered_month:4-6h"] == 1  # 6 hours missing


def test_selection_compare_matches_within_the_same_calendar_month() -> None:
    def rec(sym: str, month: str, recovered: bool, dd: float) -> dict[str, Any]:
        return {"symbol": sym, "month": month, "recovered": recovered, "max_drawdown": dd,
                "rms_contiguous_return": dd / 10, "n_gap_returns": 1 if recovered else 0,
                "gap_abs_mean": None, "gap_abs_max": None, "abs_month_return": dd, "coverage": 0.9}

    records = [rec("A", "2021-02", True, 0.5), rec("B", "2021-02", False, 0.1),
               rec("C", "2021-02", False, 0.2), rec("D", "2021-03", False, 0.9)]  # 2021-03 unmatched
    out = selection.compare(records)
    assert out["calendar_months_matched"] == 1
    m = out["metrics"]["max_drawdown"]
    assert m["same_calendar_month_mean_difference"] == pytest.approx(0.5 - 0.15)
    assert out["top_decile_drawdown_share"]["recovered"] == 1.0  # A is the top of its month
    assert out["top_decile_drawdown_share"]["other"] == 0.0


def test_daily_files_are_never_given_the_hourly_policy(tmp_path: Path) -> None:
    layout = layout_at(tmp_path)
    from src.research.history.archive import ArchiveFile

    for interval in ("1d", "1h"):
        file = ArchiveFile("ZZZUSDT", interval, "2024-02")
        blob = make_zip(csv_bytes([price_row(T0, 1.0)]), "d.csv")
        store.quarantine(layout, file, reason="PARSE_ERROR", detail="x", zip_bytes=blob,
                         checksum_text=checksum_for(blob))
    hourly, daily = halt_build.select_targets(layout, {"ZZZUSDT-1h-2024-02.zip"},
                                              {"ZZZUSDT-1d-2024-02.zip"})
    assert hourly == ["ZZZUSDT-1h-2024-02.zip"] and daily == ["ZZZUSDT-1d-2024-02.zip"]
    assert canonical_json({"a": 1})  # keep import used
