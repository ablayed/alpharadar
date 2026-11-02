"""T00 (P2 equivalence), T02 (timestamps), T03 (duplicates/gaps) and archive safety."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from datetime import datetime
from pathlib import Path

import pytest
from _p3a_helpers import HOUR, csv_bytes, kline_row, make_zip, ms

from src.research.history import archive as a
from src.research.history import lifecycle as lc
from src.research.history import timestamps as ts

SPEC = importlib.util.spec_from_file_location("p2_ref", Path("scripts/research/p2_data_feasibility.py"))
assert SPEC and SPEC.loader
p2 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = p2
SPEC.loader.exec_module(p2)

START = 1735603200000  # 2024-12-31 00:00 UTC (the P2 test input)


def _both(fn_new, fn_old, *args, **kwargs):  # type: ignore[no-untyped-def]
    """Return ('ok', value) or ('err', message) for each implementation."""
    out = []
    for fn in (fn_new, fn_old):
        try:
            out.append(("ok", fn(*args, **kwargs)))
        except (ts.ArchiveError, p2.AuditError) as exc:
            out.append(("err", str(exc)))
    return out


@pytest.mark.parametrize("raw", [
    1735603200000, 1735689599000, 1735689600000000, 17_356_896_000_000, 0, 10**20,
    1735689600000123, 1_500_000_000_000, 2_100_000_000_000, 2_100_000_000_001,
])
def test_t00_timestamp_equivalence(raw: int) -> None:
    new, old = _both(ts.normalize_timestamp, p2.normalize_timestamp, raw, interval="1h")
    assert new == old
    new, old = _both(ts.normalize_close_timestamp, p2.normalize_close_timestamp, raw, interval="1h")
    assert new == old


def test_t00_unsupported_interval_equivalence() -> None:
    new, old = _both(ts.normalize_timestamp, p2.normalize_timestamp, START, interval="5m")
    assert new == old and new[0] == "err"


def test_t00_checksum_equivalence() -> None:
    payload = b"official-fixture"
    good = hashlib.sha256(payload).hexdigest() + "  sample.zip\n"
    for text in (good, "", "not-a-digest  x\n", good.upper()):
        for body in (payload, payload + b"x"):
            assert _both(a.verify_checksum, p2.verify_checksum, body, text)[0] == \
                _both(a.verify_checksum, p2.verify_checksum, body, text)[1]


def test_t00_parse_equivalence_on_p2_inputs() -> None:
    step = 3_600_000
    row = lambda o, c: [str(o), "10", "12", "9", "11", "2", str(c), "21", "3", "1", "10", "0"]  # noqa: E731
    cases = [
        csv_bytes([row(START, START + step - 1)]),
        b"1,2,3\n",
        csv_bytes([row(START, START + step - 1), row(START, START + step - 1),
                   row(START + 2 * step, START + 3 * step - 1)]),
        csv_bytes([row(START + step, START + 2 * step - 1), row(START, START + step - 1)]),
        csv_bytes([row(START, START + step)]),
        b"",
        csv_bytes([["x"] * 12]),
        csv_bytes([[str(START), "10", "8", "9", "11", "2", str(START + step - 1), "21", "3", "1",
                    "10", "0"]]),
    ]
    for payload in cases:
        new, old = _both(a.parse_kline_csv, p2.parse_kline_csv, payload, interval="1h")
        assert new == old, payload


def test_t00_zip_member_safety_equivalence() -> None:
    payload = csv_bytes([kline_row(START, HOUR)])
    for member in ("ok.csv", "../evil.csv", "/abs.csv", "notcsv.txt"):
        data = make_zip(payload, member)
        new, old = _both(a.validate_zip, p2.validate_zip, data, interval="1h")
        assert new == old, member


def test_t00_lifecycle_gap_equivalence() -> None:
    def utc(value: str) -> datetime:
        return datetime.fromisoformat(value)

    cases = [
        ("2024-07-22T02:00:00+00:00", "2024-07-26T08:00:00+00:00",
         "2024-07-22T03:00:00+00:00", "2024-07-26T08:00:00+00:00"),
        ("2024-08-27T02:00:00+00:00", "2024-08-30T08:00:00+00:00",
         "2024-08-27T03:00:00+00:00", "2024-08-30T08:00:00+00:00"),
        ("2024-08-27T02:00:00+00:00", "2024-08-27T01:00:00+00:00",
         "2024-08-27T03:00:00+00:00", "2024-08-30T08:00:00+00:00"),
        ("2024-08-27T02:30:00+00:00", "2024-08-30T08:00:00+00:00",
         "2024-08-27T03:00:00+00:00", "2024-08-30T08:00:00+00:00"),
    ]
    for pred, succ, stop, start in cases:
        kw = {"predecessor_last_open": utc(pred), "successor_first_open": utc(succ),
              "announced_stop": utc(stop), "announced_start": utc(start)}
        new, old = _both(lc.lifecycle_gap, p2.lifecycle_gap, **kw)
        assert new == old
    naive = {"predecessor_last_open": datetime(2024, 1, 1), "successor_first_open": datetime(2024, 1, 2),
             "announced_stop": datetime(2024, 1, 1), "announced_start": datetime(2024, 1, 2)}
    assert _both(lc.lifecycle_gap, p2.lifecycle_gap, **naive)[0] == \
        _both(lc.lifecycle_gap, p2.lifecycle_gap, **naive)[1]
    assert lc.LIFECYCLE_COLUMNS  # table schema exists


# --- T02 ---------------------------------------------------------------------------------------

def test_t02_ms_us_boundary_and_ambiguity() -> None:
    assert ts.normalize_timestamp(1735603200000, interval="1h") == (1735603200000, "milliseconds")
    assert ts.normalize_timestamp(1735689599000, interval="1h")[1] == "milliseconds"
    assert ts.normalize_timestamp(1735689600000000, interval="1h") == (1735689600000, "microseconds")
    with pytest.raises(ts.ArchiveError, match="ambiguous"):
        ts.normalize_timestamp(17_356_896_000_000, interval="1h")
    with pytest.raises(ts.ArchiveError, match="not millisecond-aligned"):
        ts.normalize_timestamp(1735689600000123, interval="1h")


def test_t02_mixed_units_in_one_file_are_labelled() -> None:
    day = ms("2024-12-31T00:00:00")
    rows = [kline_row(day, HOUR, micro=False), kline_row(day + HOUR, HOUR, micro=True)]
    parsed = a.parse_kline_rows(csv_bytes(rows), interval="1h")
    assert [r.unit for r in parsed] == ["milliseconds", "microseconds"]
    assert [r.open_ms for r in parsed] == [day, day + HOUR]


# --- T03 (archive part) ------------------------------------------------------------------------

def test_t03_identical_duplicates_are_dropped_and_ledgered() -> None:
    t = ms("2024-12-01T00:00:00")
    rows = a.parse_kline_rows(csv_bytes([kline_row(t, HOUR), kline_row(t, HOUR)]), interval="1h")
    unique, ledger = a.dedupe_rows(rows, symbol="XUSDT", interval="1h", source_file="f.zip")
    assert len(unique) == 1
    assert [g.kind for g in ledger] == ["DUPLICATE_EXACT_DROPPED"]


def test_t03_conflicting_duplicates_are_a_hard_error() -> None:
    t = ms("2024-12-01T00:00:00")
    other = kline_row(t, HOUR)
    other[5] = "999"
    rows = a.parse_kline_rows(csv_bytes([kline_row(t, HOUR), other]), interval="1h")
    with pytest.raises(ts.ArchiveError, match="conflicting duplicate"):
        a.dedupe_rows(rows, symbol="XUSDT", interval="1h", source_file="f.zip")


def test_t03_gaps_are_ledgered_and_never_filled() -> None:
    t = ms("2024-12-01T00:00:00")
    payload = csv_bytes([kline_row(t, HOUR), kline_row(t + 4 * HOUR, HOUR)])
    unique, ledger = a.dedupe_rows(a.parse_kline_rows(payload, interval="1h"), symbol="XUSDT",
                                   interval="1h", source_file="f.zip")
    assert len(unique) == 2  # nothing invented
    [gap] = ledger
    assert (gap.kind, gap.count, gap.open_time_utc) == ("MISSING_BARS", 3, t + HOUR)


def test_split_symbol_and_safe_member_guards() -> None:
    assert a.split_symbol("BTCUSDT") == ("BTC", "USDT")
    assert a.split_symbol("ETHBTC") == ("ETH", "BTC")
    with pytest.raises(ts.ArchiveError):
        a.read_zip_csv(make_zip(b"x", "a\\..\\b.csv"))
