"""P5.0.1 successor-data checksum, isolation, timestamp, and rerun invariants."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from src.research.economics.ledger import Ledger
from src.research.economics.market import Market, load_market_series
from src.research.history.store import Layout
from src.research.history.successors import (
    DATASET_PATH,
    MAX_TRANSFER_BYTES,
    archive_months,
    allowed_archive_url,
    successor_month_coverage,
    verify_checksum_hard,
)
from src.research.history.timestamps import INTERVAL_MS, normalize_timestamp

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "p5-0-1-successor-coverage"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_t115_checksums_hard_fail_budget_and_host_allowlist() -> None:
    payload = b"known archive bytes"
    good = hashlib.sha256(payload).hexdigest() + "  sample.zip\n"
    assert verify_checksum_hard(payload, good) == hashlib.sha256(payload).hexdigest()
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_checksum_hard(payload + b"!", good)
    manifest = json.loads((DATASET_PATH / "manifest.json").read_text("utf-8"))
    assert manifest["budget"]["total_bytes"] <= MAX_TRANSFER_BYTES
    assert all(row["status"] == "VALIDATED" for row in manifest["outcomes"])
    verifications = manifest["archive_verification"]
    assert len(verifications) == 52
    assert all(row["checksum_passed"] and row["zip_sha256"] == row["official_sha256"]
               for row in verifications)
    assert allowed_archive_url("https://data.binance.vision/data/spot/monthly/klines/VICUSDT/1h/a.zip")
    assert allowed_archive_url("https://s3-ap-northeast-1.amazonaws.com/data.binance.vision")
    assert not allowed_archive_url("https://example.com/data/spot/monthly/klines/VICUSDT/1h/a.zip")


def test_t115b_ms_to_us_boundary_is_hourly_and_normalized() -> None:
    step = INTERVAL_MS["1h"]
    december_open = int(datetime(2024, 12, 31, 23, tzinfo=timezone.utc).timestamp() * 1000)
    january_open = december_open + step
    assert normalize_timestamp(december_open, interval="1h") == (december_open, "milliseconds")
    assert normalize_timestamp(january_open * 1000, interval="1h") == (january_open, "microseconds")
    january_us = january_open * 1000
    assert january_us > 2_100_000_000_000  # a microsecond value cannot be treated as milliseconds.
    # Inspect each downloaded series: one row per open time and one consecutive bar across the unit shift.
    for symbol in ("BEAMXUSDT", "VICUSDT"):
        rows = []
        for path in sorted((DATASET_PATH / f"symbol={symbol}").glob("year=*/month=*/part.parquet")):
            table = pq.read_table(path, columns=["open_time_utc", "source_ts_unit"])
            rows.extend(zip(table["open_time_utc"].to_pylist(), table["source_ts_unit"].to_pylist(), strict=True))
        by_time = dict(rows)
        assert len(by_time) == len(rows)
        assert rows.count((december_open, "milliseconds")) == 1
        assert rows.count((january_open, "microseconds")) == 1
        assert january_open - december_open == step


def test_t116_dataset_is_separate_and_candles_v4_hash_is_frozen() -> None:
    v4_expected = json.loads((ROOT / "artifacts/p3b4/dataset_hashes.json").read_text("utf-8"))[
        "candles_1h_v4"]
    v4_manifest = json.loads((ROOT / "data/research/manifests/content/dataset_candles_1h_v4.json")
                             .read_text("utf-8"))
    assert v4_manifest["dataset_hash"] == v4_expected
    assert DATASET_PATH.resolve() == ROOT / "data/research/successors/successor_candles_1h_v1"
    assert not DATASET_PATH.resolve().is_relative_to(ROOT / "data/research/canonical/candles_1h_v4")
    for area in (ROOT / "src/research/targets", ROOT / "src/research/features"):
        if area.exists():
            for path in area.rglob("*.py"):
                source = path.read_text("utf-8")
                assert "successor_candles_1h_v1" not in source


def test_t117_only_mc_tomo_runs_are_in_diff_and_unaffected_protocol_inputs_stay_frozen() -> None:
    results = json.loads((ROOT / "artifacts/p5/portfolio_results_v1_2_r1.json").read_text("utf-8"))
    assert results["affected_runs"]["primary_policies"] == []
    assert results["affected_runs"]["sensitivity_configs"] == ["05cabde53933efcf422f"]
    assert results["unaffected_random_rows_byte_identical"] is True
    for protocol, expected in results["protocol_sha256"].items():
        assert _sha(ROOT / protocol) == expected
    assert (ROOT / "artifacts/p5/user_verified_events_v2.json").read_bytes() == subprocess.check_output(
        ["git", "show", "7cdcef3:artifacts/p5/user_verified_events_v2.json"])
    with (ROOT / "artifacts/p5/v1_2_to_v1_2_r1_diff.csv").open(encoding="utf-8", newline="") as handle:
        import csv

        rows = list(csv.DictReader(handle))
    assert all(row["kind"] in {"sensitivity", "random_seed"} for row in rows)
    assert all("#" in row["id"] or row["id"] == "05cabde53933efcf422f" for row in rows)
    # Track B BTC/ETH inputs and benchmark rows remain those in the frozen v1.2 primary table.
    with (ROOT / "artifacts/p5/primary_table_v1_2.csv").open(encoding="utf-8", newline="") as handle:
        import csv

        old = list(csv.DictReader(handle))
    new = results["primary_table"]
    assert len(new) > 0 and results["primary_unchanged_from_v1_2"]
    assert old == new


def test_t118_run_registry_brackets_outputs_and_hashes_match() -> None:
    entries = [json.loads(line) for line in
               (ROOT / "artifacts/p5/experiment_registry_v1.jsonl").read_text("utf-8").splitlines()]
    run_entries = [entry for entry in entries if entry.get("run_id") == RUN_ID]
    started = next(entry for entry in run_entries if entry["status"] == "RUN_STARTED")
    completed = [entry for entry in run_entries if entry["status"] == "RUN_COMPLETED"][-1]
    assert entries.index(started) < entries.index(completed)
    amended_hashes: dict[str, str] = {}
    for amendment in (entry for entry in run_entries if entry["status"] == "RUN_AMENDED"):
        artifact = amendment.get("artifact")
        if artifact:
            assert entries.index(completed) < entries.index(amendment)
            assert completed["output_sha256"][artifact] == amendment["old_sha256"]
            amended_hashes[artifact] = amendment["new_sha256"]
    start = datetime.fromisoformat(started["timestamp_utc"].replace("Z", "+00:00"))
    for name, digest in completed["output_sha256"].items():
        path = ROOT / name
        expected = amended_hashes.get(name, digest)
        assert path.exists() and _sha(path) == expected
        assert path.stat().st_mtime >= start.timestamp()


def test_t119_missing_month_unresolved_and_redenomination_marks_successor_price(monkeypatch,
                                                                                 tmp_path: Path) -> None:
    import src.research.history.successors as successor_data

    monkeypatch.setattr(successor_data, "DATASET_PATH", tmp_path)
    first = int(datetime(2023, 11, 14, 8, tzinfo=timezone.utc).timestamp()) // 3600
    last = int(datetime(2023, 12, 31, 23, tzinfo=timezone.utc).timestamp()) // 3600
    (tmp_path / "symbol=BEAMXUSDT/year=2023/month=11").mkdir(parents=True)
    missing = successor_month_coverage("BEAMXUSDT", first, last)
    assert missing["status"] == "UNRESOLVED" and "2023-12" in missing["months_missing"]

    layout = Layout(ROOT / "data/research")
    source = load_market_series(layout, "BEAMXUSDT", last, first,
                                dataset="../successors/successor_candles_1h_v1")
    assert source is not None
    day = int(datetime(2023, 11, 15, tzinfo=timezone.utc).timestamp()) // 86400
    market = Market({"BEAMXUSDT": source}, day, day)
    mark = market.asof("BEAMXUSDT", day)
    assert mark is not None
    ledger = Ledger(Decimal("1000"), "t119")
    ledger.post(order_id=1, symbol="MCUSDT", side="BUY", qty=Decimal("1"), price=Decimal("1"),
                mid_price=Decimal("1"), fee=Decimal("0"), intended_slot=first - 1,
                actual_slot=first - 1)
    credited = ledger.convert_ratio("MCUSDT", "BEAMXUSDT", Decimal("100"), "MC redenomination")
    expected = ledger.cash + credited * Decimal(str(mark[0]))
    assert ledger.equity({"BEAMXUSDT": Decimal(str(mark[0]))}) == expected
    assert expected != ledger.cash + credited * Decimal("100")  # successor's own market price.


def test_month_plan_is_exact_and_includes_january_2025_unit_transition() -> None:
    months = archive_months("2023-11", "2025-12")
    assert len(months) == 26
    assert months[0] == "2023-11" and months[-1] == "2025-12"
    assert months[13:16] == ["2024-12", "2025-01", "2025-02"]
