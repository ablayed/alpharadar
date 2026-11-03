"""P3b-4 tests: T54-T62. Synthetic fixtures, no network."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pytest
from _p3a_helpers import HOUR, checksum_for, csv_bytes, layout_at, ms

from src.research.history import halt_build, rowpolicy, store, valuation
from src.research.history.archive import canonical_rows, parse_kline_rows
from src.research.history.rowpolicy import SYSTEMIC, SYSTEMIC_EVIDENCE, STILL, RowOutcome, SystemicContext
from src.research.history.store import Layout, write_content_manifest, write_partitions

DAY = 24 * HOUR
K = 3
T1 = ms("2024-03-01T00:00:00")
ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------

def price_row(open_ms: int, price: float = 10.0, *, close_ms: int | None = None, trades: int = 5,
              volume: float = 10.0) -> list[str]:
    close = open_ms + HOUR - 1 if close_ms is None else close_ms
    return [str(open_ms), str(price), str(price * 1.01), str(price * 0.99), str(price), str(volume),
            str(close), str(price * volume), str(trades), str(volume / 2), str(price * volume / 2), "0"]


def fixed_zip(payload: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(zipfile.ZipInfo("d.csv", date_time=(2024, 1, 1, 0, 0, 0)), payload)
    return buffer.getvalue()


def month_file(base: int = T1, bad: dict[int, list[str]] | None = None, hours: int = 10,
               skip: tuple[int, ...] = ()) -> list[list[str]]:
    """Hours 0..hours-1 from ``base``; ``bad`` replaces the row of an hour with a defective one."""
    rows = []
    for h in range(hours):
        if h in skip:
            continue
        rows.append(bad[h] if bad and h in bad else price_row(base + h * HOUR, 10.0 + h))
    return rows


def close_before_open(h: int, base: int = T1) -> list[str]:
    return price_row(base + h * HOUR, 20.0, close_ms=base + h * HOUR - 755_000)


def long_overlap(h: int, base: int = T1) -> list[str]:
    """A row whose close lies 2.5 hours after its open: it overlaps the next two hourly rows."""
    return price_row(base + h * HOUR, 20.0, close_ms=base + h * HOUR + 5 * HOUR // 2)


def files(spec: dict[str, list[list[str]]]) -> dict[str, tuple[bytes, str]]:
    out = {}
    for symbol, rows in spec.items():
        blob = fixed_zip(csv_bytes(rows))
        out[f"{symbol}-1h-2024-03.zip"] = (blob, checksum_for(blob))
    return out


def context_of(stored: dict[str, tuple[bytes, str]], k: int = K) -> SystemicContext:
    defects = {}
    for name, (blob, text) in stored.items():
        unique, _, fault = rowpolicy.parse_hourly_file(blob, text, name)
        assert fault is None
        defects[name] = (name.split("-")[0], rowpolicy.row_defects(unique, HOUR))
    return rowpolicy.scan_signatures(defects, k)


def evaluate(stored: dict[str, tuple[bytes, str]], context: SystemicContext | None,
             symbol: str = "AAAUSDT") -> RowOutcome:
    name = f"{symbol}-1h-2024-03.zip"
    blob, text = stored[name]
    return rowpolicy.evaluate_hourly_file(blob, text, name, symbol, systemic=context)


def siblings(bad: dict[int, list[str]], symbols: tuple[str, ...] = ("AAAUSDT", "BBBUSDT", "CCCUSDT"),
             **kw: Any) -> dict[str, tuple[bytes, str]]:
    return files({s: month_file(bad=bad, **kw) for s in symbols})


# ---------------------------------------------------------------------------------------------
# T54: a signature across at least K symbols excludes only that row
# ---------------------------------------------------------------------------------------------

def test_t54_signature_in_k_symbols_excludes_only_that_row_and_keeps_the_rest() -> None:
    bad = close_before_open(5)
    stored = siblings({5: bad})
    context = context_of(stored)
    out = evaluate(stored, context)
    assert out.outcome == SYSTEMIC and out.reason == "SYSTEMIC_ROW_EXCLUDED"
    assert [r["open_time_utc"] for r in out.kept_rows] == [T1 + h * HOUR for h in range(10) if h != 5]
    [rej] = out.rejected
    assert rej["evidence_status"] == SYSTEMIC_EVIDENCE
    assert [rej[c] for c in store.REJECTED_RAW] == bad  # the raw fields, byte for byte
    assert rej["source_file"] == "AAAUSDT-1h-2024-03.zip"
    assert rej["source_sha256"] == hashlib.sha256(stored["AAAUSDT-1h-2024-03.zip"][0]).hexdigest()
    assert rej["defect_type"] == "CLOSE_BEFORE_OPEN" and rej["signature_id"].startswith("SIG-")
    assert rej["uncertain_start_ms"] == T1 + 5 * HOUR and rej["uncertain_hours"] == 1
    [gap] = [g for g in out.ledger if g.kind == rowpolicy.SYSTEMIC_GAP_KIND]
    assert gap.open_time_utc == T1 + 5 * HOUR and gap.count == 1 and "never filled" in gap.detail
    assert not any(r["open_time_utc"] == T1 + 5 * HOUR for r in out.kept_rows)  # not filled


def v3_world(tmp_path: Path) -> Layout:
    layout = layout_at(tmp_path)
    hashes: dict[str, str] = {}
    total = 0
    for symbol in ("AAAUSDT", "BBBUSDT", "CCCUSDT", "ZZZUSDT"):
        raw = [price_row(ms("2024-02-01T00:00:00") + h * HOUR, 5.0) for h in range(20)]
        rows = canonical_rows(parse_kline_rows(csv_bytes(raw), interval="1h"), symbol=symbol,
                              source_file="v3.zip", source_sha256="1" * 64)
        summary = write_partitions(layout, "candles_1h_v3", rows, prune=False)
        hashes[symbol] = summary["dataset_hash"]
        total += summary["row_count"]
    write_content_manifest(layout, "dataset_candles_1h_v3", {
        "dataset": "candles_1h_v3", "dataset_hash": "v3hash", "row_count": total,
        "symbol_hashes": hashes})
    return layout


def outcomes_for(bad: dict[int, list[str]]) -> list[RowOutcome]:
    stored = siblings(bad)
    context = context_of(stored)
    return [evaluate(stored, context, s) for s in ("AAAUSDT", "BBBUSDT", "CCCUSDT")]


def test_t54_v4_is_v3_plus_the_recovered_rows_and_the_rejected_row_is_stored(tmp_path: Path) -> None:
    layout = v3_world(tmp_path)
    result = halt_build.build_v4(layout, outcomes_for({5: close_before_open(5)}))
    v4 = store.read_dataset(layout, "candles_1h_v4")
    assert result.rows_v3 == 80 and result.rows_recovered == 27 and len(v4) == 80 + 27
    assert {r["exchange_symbol"] for r in v4} == {"AAAUSDT", "BBBUSDT", "CCCUSDT", "ZZZUSDT"}
    rejected = store.read_dataset(layout, "candles_1h_rejected_rows")
    assert len(rejected) == 3 and result.rows_rejected == 3
    assert all(r["raw_close_time"] == str(T1 + 5 * HOUR - 755_000) for r in rejected)
    assert not any(r["open_time_utc"] == T1 + 5 * HOUR for r in v4)
    assert [g for g in result.ledger if g.kind == rowpolicy.SYSTEMIC_GAP_KIND and g.count == 1]
    assert result.symbol_hashes["ZZZUSDT"] == json.loads(
        (layout.content_manifests / "dataset_candles_1h_v3.json").read_text())["symbol_hashes"]["ZZZUSDT"]


# ---------------------------------------------------------------------------------------------
# T55 / T56 / T57 / T59: what must stay file-level
# ---------------------------------------------------------------------------------------------

def test_t55_the_same_defect_in_fewer_than_k_symbols_keeps_the_file_quarantined() -> None:
    stored = siblings({5: close_before_open(5)}, symbols=("AAAUSDT", "BBBUSDT"))
    out = evaluate(stored, context_of(stored))
    assert out.outcome == STILL and out.reason == "NO_SYSTEMIC_SIGNATURE" and not out.kept_rows
    assert not out.rejected


def test_t56_a_signature_defect_plus_any_other_defect_stays_quarantined() -> None:
    sig = close_before_open(5)
    spec = {s: month_file(bad={5: sig}) for s in ("BBBUSDT", "CCCUSDT", "DDDUSDT")}
    other = price_row(T1 + 2 * HOUR, 12.0, volume=-1.0)  # a second, idiosyncratic defect
    spec["AAAUSDT"] = month_file(bad={5: sig, 2: other})
    stored = files(spec)
    context = context_of(stored)
    assert context.qualifies(T1 + 5 * HOUR, "CLOSE_BEFORE_OPEN")
    out = evaluate(stored, context)
    assert out.outcome == STILL and out.reason == "NO_SYSTEMIC_SIGNATURE"
    clean = evaluate(stored, context, "BBBUSDT")
    assert clean.outcome == SYSTEMIC  # the same signature still frees a file with nothing else


def test_t56_more_than_two_defective_rows_stays_quarantined_even_with_signatures() -> None:
    bad = {2: close_before_open(2), 5: close_before_open(5), 7: close_before_open(7)}
    stored = siblings(bad)
    out = evaluate(stored, context_of(stored))
    assert out.outcome == STILL and out.reason == "TOO_MANY_DEFECTIVE_ROWS"
    two = siblings({2: close_before_open(2), 5: close_before_open(5)})
    assert evaluate(two, context_of(two)).outcome == SYSTEMIC


def test_t57_negative_volume_and_close_before_open_without_a_signature_stay_file_level() -> None:
    btt_like = price_row(T1 + 3 * HOUR, 0.001, volume=-5.0)
    klay_like = close_before_open(6)
    spec = {"BTTUSDT": month_file(bad={3: btt_like}), "KLAYUSDT": month_file(bad={6: klay_like}),
            "AAAUSDT": month_file(), "BBBUSDT": month_file(), "CCCUSDT": month_file()}
    stored = files(spec)
    context = context_of(stored)
    for symbol in ("BTTUSDT", "KLAYUSDT"):
        out = evaluate(stored, context, symbol)
        assert out.outcome == STILL and out.reason == "NO_SYSTEMIC_SIGNATURE", symbol
    assert evaluate(stored, context, "AAAUSDT").outcome == rowpolicy.RECOVERED  # clean files unaffected


def test_t59_the_same_row_index_at_different_timestamps_is_not_a_signature() -> None:
    """Each file has its defective row at index 5, but the files start at different hours."""
    spec = {}
    for n, symbol in enumerate(("AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT")):
        base = T1 + n * HOUR
        rows = [price_row(base + h * HOUR) for h in range(5)]
        rows.append(close_before_open(5, base))
        rows += [price_row(base + h * HOUR) for h in range(6, 10)]
        spec[symbol] = rows
    stored = files(spec)
    context = context_of(stored)
    assert not any(context.qualifies(k[0], k[1]) for k in context.signatures)
    assert {len(v) for v in context.signatures.values()} == {1}
    assert all(evaluate(stored, context, s).outcome == STILL for s in spec)


def test_the_signature_is_the_exact_timestamp_and_the_defect_type() -> None:
    sig = close_before_open(5)
    spec = {"AAAUSDT": month_file(bad={5: sig}), "BBBUSDT": month_file(bad={5: sig}),
            "CCCUSDT": month_file(bad={5: long_overlap(5)})}  # a different defect type, same hour
    context = context_of(files(spec))
    assert not context.qualifies(T1 + 5 * HOUR, "CLOSE_BEFORE_OPEN")  # only two symbols
    report = halt_build.signatures_report(context)
    entry = next(s for s in report if s["defect_type"] == "CLOSE_BEFORE_OPEN")
    assert entry["symbol_count"] == 2 and entry["symbols"] == ["AAAUSDT", "BBBUSDT"]
    assert entry["qualifies"] is False and entry["open_time_utc"] == "2024-03-01T05:00:00Z"


# ---------------------------------------------------------------------------------------------
# T60: an overlapping defective row keeps both neighbours, the gap is the whole interval
# ---------------------------------------------------------------------------------------------

def test_t60_dropping_an_overlapping_row_keeps_both_neighbours_and_records_the_full_interval() -> None:
    row = long_overlap(5)
    stored = siblings({5: row}, hours=10)
    out = evaluate(stored, context_of(stored))
    assert out.outcome == SYSTEMIC
    opens = [r["open_time_utc"] for r in out.kept_rows]
    assert T1 + 4 * HOUR in opens and T1 + 6 * HOUR in opens and T1 + 7 * HOUR in opens
    [rej] = out.rejected
    assert rej["defect_type"] == "DURATION_EXCEEDS_INTERVAL+OVERLAPS_NEXT_ROW"
    end = T1 + 5 * HOUR + 5 * HOUR // 2
    assert (rej["uncertain_start_ms"], rej["uncertain_end_ms"]) == (T1 + 5 * HOUR, end)
    assert rej["uncertain_hours"] == 3  # hours 5, 6 and 7, although the slot is nominally one hour
    [gap] = [g for g in out.ledger if g.kind == rowpolicy.SYSTEMIC_GAP_KIND]
    assert gap.open_time_utc == T1 + 5 * HOUR and gap.count == 3
    assert [rej[c] for c in store.REJECTED_RAW] == row


def test_the_uncertain_interval_covers_a_close_before_open_row_by_its_slot() -> None:
    from src.research.history.archive import RawKline

    r = RawKline(T1, T1 - 755_000, 1, 1, 1, 1, 1, 1, 1, 1, 1, "ms")
    assert rowpolicy.uncertain_interval(r, HOUR) == (T1, T1 + HOUR - 1)
    assert rowpolicy.interval_hours(*rowpolicy.uncertain_interval(r, HOUR), HOUR) == 1


# ---------------------------------------------------------------------------------------------
# T61: unexplained price discrepancies are listed and flagged PRICE_DISPUTED
# ---------------------------------------------------------------------------------------------

def official_row(symbol: str, day: int, bars: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    derived = halt_build._derive_day(bars)
    base, quote = symbol[:-4], symbol[-4:]
    row = {"exchange_symbol": symbol, "base_asset": base, "quote_asset": quote,
           "open_time_utc": day, "close_time_utc": day + DAY - 1, "duration_ms": DAY, **derived,
           "source_file": "d.zip", "source_sha256": "2" * 64, "source_ts_unit": "ms",
           "parser_version": "p", "quality_flags": "", "terminal_event_status": "",
           "source": "BINANCE_1D_ARCHIVE", "market_observation_time": day + DAY - 1,
           "source_publication_time": "", "available_at_utc": day + DAY + 900_000, **over}
    return row


def day_world(tmp_path: Path, official_over: dict[str, Any], *, missing_hour: int | None = None,
              next_day: bool = False) -> tuple[Layout, list[dict[str, Any]]]:
    layout = layout_at(tmp_path)
    day = T1
    hours = [h for h in range(24) if h != missing_hour]
    if next_day:
        hours += [24 + h for h in range(24) if h != 3]  # the next day has a hole at hour 3
    raw = [price_row(day + h * HOUR, 10.0) for h in hours]
    rows = canonical_rows(parse_kline_rows(csv_bytes(raw), interval="1h"), symbol="AAAUSDT",
                          source_file="v4.zip", source_sha256="1" * 64)
    write_partitions(layout, "candles_1h_v4", rows, prune=False)
    complete = [r for r in rows if r["open_time_utc"] < day + DAY]
    write_partitions(layout, "candles_1d_archive",
                     [official_row("AAAUSDT", day, complete, **official_over)], prune=False)
    return layout, rows


def test_t61_an_unexplained_close_discrepancy_is_listed_with_its_magnitude(tmp_path: Path) -> None:
    layout, _ = day_world(tmp_path, {"close": 10.5})
    res = halt_build.analyse_symbol(layout, "AAAUSDT", {"P3B4_RECOVERED": {"2024-03"}}, [], [])
    [day] = res["mismatch_days"]
    assert day["category"] == "c" and set(day["diffs"]) == {"close"}
    [row] = halt_build.disputed_rows([day])
    assert (row["field"], row["category"], row["quality_flag"]) == ("close", "c", "PRICE_DISPUTED")
    assert row["hourly_value"] == 10.0 and row["official_value"] == 10.5
    assert row["abs_diff"] == pytest.approx(0.5) and row["rel_diff"] == pytest.approx(0.5 / 10.5)
    write_partitions(layout, "price_disputed_days", [row], prune=True)
    [stored_row] = store.read_dataset(layout, "price_disputed_days")
    assert stored_row["quality_flag"] == "PRICE_DISPUTED" and stored_row["open_time_utc"] == T1


def test_t61_a_volume_only_mismatch_is_reported_but_not_price_disputed(tmp_path: Path) -> None:
    layout, _ = day_world(tmp_path, {"volume": 999.0})
    res = halt_build.analyse_symbol(layout, "AAAUSDT", {"P3B4_RECOVERED": {"2024-03"}}, [], [])
    [day] = res["mismatch_days"]
    assert set(day["diffs"]) == {"volume"} and halt_build.disputed_rows([day]) == []
    summary = halt_build.mismatch_summary(res["mismatch_days"], res["compared"])
    cat = summary["P3B4_RECOVERED"]["by_category"]["c"]
    assert cat["days"] == 1 and cat["days_volume_or_trades_only"] == 1
    assert cat["days_with_price_mismatch"] == 0


def test_a_mismatching_day_next_to_a_gap_is_category_b(tmp_path: Path) -> None:
    layout, _ = day_world(tmp_path, {"close": 10.5}, next_day=True)
    res = halt_build.analyse_symbol(layout, "AAAUSDT", {"P3B4_RECOVERED": {"2024-03"}}, [], [])
    [day] = res["mismatch_days"]
    assert day["category"] == "b"


def rejected_hour_row(symbol: str, h: int, **over: str) -> dict[str, Any]:
    raw = price_row(T1 + h * HOUR, 10.0)
    row: dict[str, Any] = {"exchange_symbol": symbol, "open_time_utc": T1 + h * HOUR,
                           "close_time_utc": T1 + h * HOUR + HOUR - 1,
                           **dict(zip(store.REJECTED_RAW, raw, strict=True)),
                           "uncertain_start_ms": T1 + h * HOUR,
                           "uncertain_end_ms": T1 + h * HOUR + HOUR - 1, "uncertain_hours": 1}
    row.update(over)
    return row


def test_a_day_with_a_rejected_row_is_explained_exactly_when_adding_the_row_closes_the_sum(
    tmp_path: Path,
) -> None:
    layout = layout_at(tmp_path)
    raw = [price_row(T1 + h * HOUR, 10.0) for h in range(24) if h != 12]
    rows = canonical_rows(parse_kline_rows(csv_bytes(raw), interval="1h"), symbol="AAAUSDT",
                          source_file="v4.zip", source_sha256="1" * 64)
    write_partitions(layout, "candles_1h_v4", rows, prune=False)
    full = [price_row(T1 + h * HOUR, 10.0) for h in range(24)]
    bars = canonical_rows(parse_kline_rows(csv_bytes(full), interval="1h"), symbol="AAAUSDT",
                          source_file="x", source_sha256="1" * 64)
    write_partitions(layout, "candles_1d_archive", [official_row("AAAUSDT", T1, bars)], prune=False)
    res = halt_build.analyse_symbol(layout, "AAAUSDT", {"P3B4_RECOVERED": {"2024-03"}}, [],
                                    [rejected_hour_row("AAAUSDT", 12)])
    [acct] = res["accounting"]
    assert acct["testable"] and acct["explained_exactly"] and not acct["plain_match"]
    assert halt_build.accounting_summary(res["accounting"])["P3B4_REJECTED_DAY"][
        "explained_exactly_by_adding_the_row"] == 1
    # the same day against an official row that does not agree even with the row added
    write_partitions(layout, "candles_1d_archive", [official_row("AAAUSDT", T1, bars, close=11.0)],
                     prune=False)
    again = halt_build.analyse_symbol(layout, "AAAUSDT", {"P3B4_RECOVERED": {"2024-03"}}, [],
                                      [rejected_hour_row("AAAUSDT", 12)])
    [acct2] = again["accounting"]
    assert not acct2["explained_exactly"] and "close" in acct2["unexplained"]
    [disputed] = halt_build.disputed_rows([{**acct2, "category": "a", "unexplained": acct2["unexplained"]}])
    assert disputed["category"] == "a" and disputed["quality_flag"] == "PRICE_DISPUTED"


# ---------------------------------------------------------------------------------------------
# T62: a position through a gap or a rejected row is never filled and never disappears
# ---------------------------------------------------------------------------------------------

def bar(h: int, price: float) -> dict[str, Any]:
    return {"open_time_utc": T1 + h * HOUR, "close_time_utc": T1 + h * HOUR + HOUR - 1,
            "open": price, "high": price, "low": price, "close": price}


# hours 0..9 at 10, hours 10..39 rejected (30 h uncertain interval), reopen at 4 for 5 hours
ROWS = [bar(h, 10.0) for h in range(10)] + [bar(40 + h, 4.0) for h in range(5)]
END_OF_SERIES = [bar(h, 10.0) for h in range(10)]


def test_t62_a_position_across_a_rejected_row_books_the_observed_outcome_even_when_censored() -> None:
    out = valuation.position_outcome(ROWS, T1 + 5 * HOUR, 10.0, 2.0, 15, max_gap_hours=24)
    assert out["label_status"] == "CENSORED_BY_GAP"  # the forecasting label is censored ...
    assert out["position"] == "BOOKED" and out["held_through_gap"] is True
    assert out["mark"]["source"] == "FIRST_TRADE_AFTER_REOPEN"
    assert out["pnl"] == pytest.approx(2.0 * (4.0 - 10.0))  # ... the portfolio loss is not removed
    assert out["fill_in_gap"] is False
    assert not valuation.fill_allowed(ROWS, T1 + 20 * HOUR)  # no imaginary fill inside the gap


def test_t62_the_as_of_state_inside_the_gap_is_stale_not_the_reopen() -> None:
    mark = valuation.as_of_mark(ROWS, T1 + 20 * HOUR)
    assert mark is not None and mark["status"] == "STALE" and mark["price"] == 10.0


def test_t62_a_position_that_outlives_the_series_does_not_disappear() -> None:
    out = valuation.position_outcome(END_OF_SERIES, T1 + 5 * HOUR, 10.0, 1.0, 50)
    assert out["position"] == "TERMINAL_SCENARIO_REQUIRED" and out["pnl"] is None
    assert out["label_status"] == "CENSORED_END_OF_SERIES"


def test_t62_an_observed_endpoint_is_booked_and_labelled_normally() -> None:
    out = valuation.position_outcome(ROWS, T1 + 2 * HOUR, 10.0, 1.0, 3)
    assert out["label_status"] == "OBSERVED" and out["position"] == "BOOKED"
    assert out["held_through_gap"] is False and out["pnl"] == 0.0


# ---------------------------------------------------------------------------------------------
# T58: frozen inputs, determinism, membership
# ---------------------------------------------------------------------------------------------

def v3_bytes(layout: Layout) -> dict[str, str]:
    return {str(p.relative_to(layout.root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(layout.dataset_dir("candles_1h_v3").rglob("*.parquet"))}


def test_t58_v3_is_untouched_and_v4_is_deterministic_across_two_builds(tmp_path: Path) -> None:
    layout = v3_world(tmp_path)
    before = v3_bytes(layout)
    manifest_before = (layout.content_manifests / "dataset_candles_1h_v3.json").read_bytes()
    first = halt_build.build_v4(layout, outcomes_for({5: close_before_open(5)}))
    manifests = {p.name: p.read_bytes() for p in sorted(layout.content_manifests.glob("*.json"))}
    second = halt_build.build_v4(layout, outcomes_for({5: close_before_open(5)}))
    assert (first.dataset_hash_v4, first.dataset_hash_rejected) == (second.dataset_hash_v4,
                                                                    second.dataset_hash_rejected)
    assert first.symbol_hashes == second.symbol_hashes
    assert manifests == {p.name: p.read_bytes() for p in sorted(layout.content_manifests.glob("*.json"))}
    assert v3_bytes(layout) == before
    assert (layout.content_manifests / "dataset_candles_1h_v3.json").read_bytes() == manifest_before
    assert second.copied_partitions == 0


def test_t58_committed_artifacts_and_frozen_inputs_are_unchanged() -> None:
    if subprocess.run(["git", "rev-parse", "--git-dir"], cwd=ROOT, capture_output=True,
                      check=False).returncode != 0:
        pytest.skip("not a git checkout")
    diff = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "artifacts/p3a", "artifacts/p3b1",
                           "artifacts/p3b2", "artifacts/p3b3", "docs/research/P3A_HISTORICAL_FOUNDATION.md",
                           "docs/research/P3B1_UNIVERSE_DAILY.md", "docs/research/P3B2_HOURLY.md",
                           "docs/research/P3B3_HALT_MARKERS.md"], cwd=ROOT, check=False)
    assert diff.returncode == 0
    snapshot = ROOT / "artifacts" / "p3b4" / "frozen_inputs.json"
    if snapshot.exists() and (ROOT / "data" / "research").exists():
        from src.research.history.cli_p3b4 import frozen_snapshot_v3

        assert json.loads(snapshot.read_text()) == frozen_snapshot_v3(Layout(ROOT / "data" / "research"))


def test_t58_membership_does_not_depend_on_any_hourly_dataset() -> None:
    for name in ("universe.py", "universe_v2.py", "p3b1.py"):
        source = (ROOT / "src" / "research" / "history" / name).read_text(encoding="utf-8")
        for dataset in ("candles_1h_v4", "candles_1h_rejected_rows", "price_disputed_days"):
            assert dataset not in source, (name, dataset)
    from test_p3b1 import test_t26_nothing_after_m_changes_membership_up_to_m as t26
    from test_p3b2 import test_t41_future_halt_outcomes_and_corporate_actions_never_reach_membership as t41
    from test_p3b3 import test_t53_membership_does_not_depend_on_hourly_datasets_at_all as t53

    import _pytest.monkeypatch as mp

    with mp.MonkeyPatch.context() as monkeypatch:
        t26(monkeypatch)
        t41(monkeypatch)
    t53()


def test_resolution_csv_has_one_row_per_file_and_only_the_two_outcomes() -> None:
    stored = siblings({5: close_before_open(5)}, symbols=("AAAUSDT", "BBBUSDT", "CCCUSDT", "ZZZUSDT"))
    stored.update(files({"YYYUSDT": month_file(bad={3: price_row(T1 + 3 * HOUR, 1.0, volume=-1.0)})}))
    context = context_of(stored)
    outcomes = [evaluate(stored, context, n.split("-")[0]) for n in sorted(stored)]
    text = halt_build.systemic_resolution_csv(outcomes).decode()
    lines = text.strip().split("\n")
    assert len(lines) == 1 + len(stored)
    assert {line.split(",")[4] for line in lines[1:]} == {SYSTEMIC, STILL}
    breakdown = halt_build.systemic_breakdown(outcomes)
    assert breakdown["by_year"]["2024"]["recovered_files"] == 4
    assert breakdown["by_year"]["2024"]["still_quarantined_files"] == 1
    assert breakdown["by_year"]["2024"]["rows_rejected"] == 4
