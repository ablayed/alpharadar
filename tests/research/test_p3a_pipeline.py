"""T01, T07, T08, T09, T10, T22: quarantine, interruption, idempotence, budget, dry-run."""
from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import pytest
from _p3a_helpers import (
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
    served,
)

from src.research.history import cli
from src.research.history.archive import ArchiveFile, BudgetExceeded, TransferError
from src.research.history.pipeline import (
    pilot_plan,
    plan_document,
    run_build,
    run_download,
    run_validate,
)
from src.research.history.store import (
    Layout,
    RunLog,
    cumulative_bytes,
    quarantined_files,
    read_dataset,
)

ITEMS = plan(("BTCUSDT", "1h", "2024-12"), ("BTCUSDT", "1h", "2025-01"),
             ("BTCUSDT", "1d", "2024-12"), ("BTCUSDT", "1d", "2025-01"),
             ("ETHUSDT", "1h", "2024-12"))


def _content_files(layout: Layout) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(layout.content_manifests.glob("*.json"))}


def _serve_bad(file: ArchiveFile, zip_bytes: bytes, checksum: str) -> dict[str, bytes]:
    return {file.url: zip_bytes, file.checksum_url: checksum.encode()}


# --- T01 ------------------------------------------------------------------------------------

def test_t01_checksum_mismatch_is_quarantined_with_zero_rows(tmp_path: Path) -> None:
    items = plan(("BTCUSDT", "1h", "2024-12"))
    good, _ = archive_payload(items[0].file)
    files = _serve_bad(items[0].file, good, checksum_for(good + b"tamper"))
    layout = layout_at(tmp_path)
    report = run_download(layout, client_for(FakeTransport(files)), items, RunLog(layout, "t"))
    assert report.quarantined == [items[0].file.filename]
    assert not layout.raw_zip(items[0].file).exists()  # never promoted to the raw store
    reason = (layout.quarantine / items[0].file.filename / "reason.json").read_text()
    assert "CHECKSUM_MISMATCH" in reason
    assert run_validate(layout, items).ok is False
    run_build(layout, items, None)
    assert read_dataset(layout, "candles_1h") == []


def _two_members() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("a.csv", csv_bytes([kline_row(ms("2024-12-01T00:00:00"), 3_600_000)]))
        z.writestr("b.csv", b"x")
    return buffer.getvalue()


@pytest.mark.parametrize("label,blob", [
    ("malformed", b"this is not a zip file"),
    ("two_members", _two_members()),
    ("traversal", make_zip(csv_bytes([kline_row(ms("2024-12-01T00:00:00"), 3_600_000)]), "../evil.csv")),
])
def test_t01_bad_zips_with_valid_checksum_are_quarantined_by_validate(
    tmp_path: Path, label: str, blob: bytes
) -> None:
    items = plan(("BTCUSDT", "1h", "2024-12"))
    layout = layout_at(tmp_path, label)
    files = _serve_bad(items[0].file, blob, checksum_for(blob))
    run_download(layout, client_for(FakeTransport(files)), items, RunLog(layout, "t"))
    assert layout.raw_zip(items[0].file).exists()  # checksum is genuine, structure is not
    report = run_validate(layout, items)
    assert report.quarantined == [items[0].file.filename] and not report.ok
    assert quarantined_files(layout) == [items[0].file.filename]
    result = run_build(layout, items, None)
    assert read_dataset(layout, "candles_1h") == []
    assert result.missing or result.quarantined


def test_t01_cli_exits_non_zero_and_writes_no_canonical_rows(tmp_path: Path) -> None:
    files: dict[str, bytes] = {}
    for item in pilot_plan():
        if item.mode == "GET":
            files[item.file.url] = b"payload"
            files[item.file.checksum_url] = (hashlib.sha256(b"other").hexdigest() + "  f\n").encode()
    root = tmp_path / "root"
    argv = ["--pilot", "--root", str(root), "--artifacts", str(tmp_path / "art")]
    rc = cli.main(["download", *argv, "--execute"], transport_factory=lambda: FakeTransport(files))
    assert rc == 1
    assert len(quarantined_files(Layout(root))) == 47
    assert cli.main(["validate", *argv]) == 1
    assert read_dataset(Layout(root), "candles_1h") == []


# --- T07 ------------------------------------------------------------------------------------

def test_t07_interrupted_download_resumes_and_matches_uninterrupted(tmp_path: Path) -> None:
    files = served(ITEMS)
    clean = layout_at(tmp_path, "clean")
    run_download(clean, client_for(FakeTransport(files)), ITEMS, RunLog(clean, "t"))
    run_validate(clean, ITEMS)
    run_build(clean, ITEMS, None)

    broken = layout_at(tmp_path, "broken")
    flaky = FakeTransport(files, fail_after_gets=5)  # 2 complete files (zip + checksum each)
    with pytest.raises(TransferError):
        run_download(broken, client_for(flaky), ITEMS, RunLog(broken, "t1"))
    stored = [i for i in ITEMS if broken.raw_zip(i.file).exists()]
    assert len(stored) == 2
    assert any("interrupted" in p.read_text() for p in broken.run_logs.glob("*.jsonl"))

    healthy = FakeTransport(files)
    report = run_download(broken, client_for(healthy), ITEMS, RunLog(broken, "t2"))
    assert len(report.skipped_verified) == 2
    assert healthy.gets == 2 * (len(ITEMS) - 2)  # verified files were not fetched again
    assert not any(stored_item.file.url == url for stored_item in stored for _, url in healthy.calls)
    run_validate(broken, ITEMS)
    run_build(broken, ITEMS, None)

    assert _content_files(clean) == _content_files(broken)  # content manifests byte-identical
    for name in ("candles_1h", "candles_1d_official", "candles_4h", "candles_1d_resampled"):
        assert read_dataset(clean, name) == read_dataset(broken, name)
    # run logs are operational and are allowed to differ
    assert len(list(broken.run_logs.glob("*.jsonl"))) == 2


# --- T08 / T22 -----------------------------------------------------------------------------

def test_t08_rebuild_is_idempotent_and_t22_reproducible(tmp_path: Path) -> None:
    files = served(ITEMS)
    first = layout_at(tmp_path, "first")
    run_download(first, client_for(FakeTransport(files)), ITEMS, RunLog(first, "t"))
    one = run_build(first, ITEMS, None)
    manifests = _content_files(first)
    parquet = {p: p.stat().st_mtime_ns for p in first.dataset_dir("candles_1h").rglob("*.parquet")}
    two = run_build(first, ITEMS, None)
    assert one.dataset_hashes == two.dataset_hashes
    assert _content_files(first) == manifests
    assert {p: p.stat().st_mtime_ns for p in parquet} == parquet  # unchanged partitions untouched

    second = layout_at(tmp_path, "second")  # same raw bytes, different time and run id
    run_download(second, client_for(FakeTransport(files)), ITEMS, RunLog(second, "other"))
    three = run_build(second, ITEMS, None)
    assert three.dataset_hashes == one.dataset_hashes
    assert _content_files(second) == manifests
    forbidden = ("retrieved", "run_id", "retries", "\"ts\"", "attempt")
    assert not any(token in blob.decode() for blob in manifests.values() for token in forbidden)


def test_t22_content_hash_ignores_parquet_bytes_and_covers_values() -> None:
    from _p3a_helpers import canon

    from src.research.history.store import content_hash

    rows = [canon("XUSDT", ms("2024-12-01T00:00:00") + i * 3_600_000) for i in range(3)]
    assert content_hash(rows) == content_hash(list(reversed(rows)))
    changed = [dict(r) for r in rows]
    changed[1]["volume"] += 1e-9
    assert content_hash(changed) != content_hash(rows)


# --- T09 ------------------------------------------------------------------------------------

def test_t09_budget_abort_precedes_any_canonical_rows(tmp_path: Path) -> None:
    files = served(ITEMS)
    layout = layout_at(tmp_path)
    client = client_for(FakeTransport(files), limit=60_000)  # smaller than the data set
    with pytest.raises(BudgetExceeded):
        run_download(layout, client, ITEMS, RunLog(layout, "t"))
    assert client.spent <= client.limit
    assert not layout.dataset_dir("candles_1h").exists()


def test_t09_budget_is_cumulative_across_runs(tmp_path: Path) -> None:
    items = ITEMS[:1]
    layout = layout_at(tmp_path)
    log = RunLog(layout, "first")
    client = client_for(FakeTransport(served(items)))
    client.sink = log
    run_download(layout, client, items, log)
    spent = cumulative_bytes(layout)
    assert spent == client.spent > 0
    # a later run starts from the bytes already charged and is refused when the cap is reached
    later = client_for(FakeTransport(served(ITEMS)), limit=spent + 100, spent=cumulative_bytes(layout))
    with pytest.raises(BudgetExceeded):
        later.request("GET", ITEMS[1].file.url)


def test_t09_cli_budget_exit_code(tmp_path: Path) -> None:
    files = served(pilot_plan())
    root = tmp_path / "root"
    rc = cli.main(["download", "--pilot", "--execute", "--max-bytes", "150000", "--root", str(root),
                   "--artifacts", str(tmp_path / "a")], transport_factory=lambda: FakeTransport(files))
    assert rc == 2
    assert not (root / "canonical").exists()
    assert cumulative_bytes(Layout(root)) <= 150_000


# --- T10 ------------------------------------------------------------------------------------

def test_t10_dry_run_makes_no_network_call(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeTransport(served(pilot_plan()))

    def boom() -> FakeTransport:
        raise AssertionError("transport must not even be constructed in a dry run")

    for command in ("download", "catalogue"):
        rc = cli.main([command, "--pilot", "--root", str(tmp_path / "r"),
                       "--artifacts", str(tmp_path / "a")], transport_factory=boom)
        assert rc == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "estimated bytes" in out
    assert "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2024-12.zip" in out
    assert fake.calls == [] and not (tmp_path / "r").exists()


def test_plan_document_lists_every_pilot_file_and_head_probes() -> None:
    doc = plan_document(pilot_plan())
    assert (doc["get_file_count"], doc["head_file_count"]) == (47, 2)
    names = {e["file"] for e in doc["files"] if e["mode"] == "HEAD"}
    assert names == {"AMBUSDT-1h-2025-03.zip", "ALPACAUSDT-1h-2025-06.zip"}
