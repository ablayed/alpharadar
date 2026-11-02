"""T23-T25: quarantine keeps the ZIP and its official companion together."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from _p3a_helpers import (
    FakeTransport,
    archive_payload,
    checksum_for,
    client_for,
    layout_at,
    make_zip,
    plan,
)

from src.research.history import store
from src.research.history.archive import ArchiveFile
from src.research.history.pipeline import (
    load_all,
    run_download,
    run_refetch_checksums,
)
from src.research.history.store import Layout, RunLog

FILE = ArchiveFile("AMBUSDT", "1d", "2025-02")


def _stored(tmp_path: Path) -> tuple[Layout, bytes, str]:
    layout = layout_at(tmp_path)
    zip_bytes, checksum = archive_payload(FILE)
    store.store_raw(layout, FILE, zip_bytes, checksum)
    return layout, zip_bytes, checksum


def _quarantine_dir(layout: Layout) -> Path:
    return layout.quarantine / FILE.filename


def test_t23_quarantine_then_restore_preserves_both_files_exactly(tmp_path: Path) -> None:
    layout, zip_bytes, checksum = _stored(tmp_path)
    store.quarantine(layout, FILE, reason="PARSE_ERROR", detail="x")  # caller passes nothing
    folder = _quarantine_dir(layout)
    assert not layout.raw_zip(FILE).exists() and not layout.raw_checksum(FILE).exists()
    assert (folder / FILE.filename).read_bytes() == zip_bytes
    assert (folder / (FILE.filename + ".CHECKSUM")).read_bytes() == checksum.encode()
    assert json.loads((folder / "reason.json").read_text())["companion_missing"] is False

    assert store.restore_from_quarantine(layout, FILE) == "OFFICIAL_CHECKSUM"
    assert layout.raw_zip(FILE).read_bytes() == zip_bytes
    assert layout.raw_checksum(FILE).read_bytes() == checksum.encode()
    assert not folder.exists()
    assert not list(layout.root.rglob("*.RECONSTRUCTED"))


def test_t23_restore_refuses_a_companion_that_does_not_match(tmp_path: Path) -> None:
    layout, zip_bytes, _ = _stored(tmp_path)
    store.quarantine(layout, FILE, reason="PARSE_ERROR", detail="x")
    wrong = checksum_for(zip_bytes + b"x")
    (_quarantine_dir(layout) / (FILE.filename + ".CHECKSUM")).write_text(wrong)
    assert store.restore_from_quarantine(layout, FILE) is None
    assert not layout.raw_zip(FILE).exists()  # nothing half-restored


class Boom(RuntimeError):
    pass


def _crash() -> None:
    raise Boom


def test_t24_crash_after_commit_rolls_forward_never_separating(tmp_path: Path) -> None:
    layout, zip_bytes, checksum = _stored(tmp_path)
    with pytest.raises(Boom):
        store.quarantine(layout, FILE, reason="PARSE_ERROR", detail="x", _crash_hook=_crash)
    # state: committed quarantine copy AND intact raw pair; nothing is separated
    folder = _quarantine_dir(layout)
    assert layout.raw_zip(FILE).exists() and layout.raw_checksum(FILE).exists()
    assert (folder / FILE.filename).exists() and (folder / (FILE.filename + ".CHECKSUM")).exists()
    assert store.recover_quarantine(layout, FILE) == "ROLLED_FORWARD"
    assert not layout.raw_zip(FILE).exists() and not layout.raw_checksum(FILE).exists()
    assert (folder / FILE.filename).read_bytes() == zip_bytes
    assert (folder / (FILE.filename + ".CHECKSUM")).read_bytes() == checksum.encode()
    assert store.recover_quarantine(layout, FILE) is None  # idempotent


def test_t24_crash_during_removal_leaves_only_a_recoverable_state(tmp_path: Path) -> None:
    layout, zip_bytes, checksum = _stored(tmp_path)
    store.quarantine(layout, FILE, reason="PARSE_ERROR", detail="x")
    # simulate a crash that removed the ZIP but not the companion
    store.write_atomic(layout.raw_checksum(FILE), checksum.encode())
    assert store.recover_quarantine(layout, FILE) == "ROLLED_FORWARD"
    assert not layout.raw_checksum(FILE).exists()
    assert (_quarantine_dir(layout) / (FILE.filename + ".CHECKSUM")).read_bytes() == checksum.encode()
    assert (_quarantine_dir(layout) / FILE.filename).read_bytes() == zip_bytes


def test_t24_crash_before_commit_rolls_back_and_raw_stays_whole(tmp_path: Path) -> None:
    layout, zip_bytes, checksum = _stored(tmp_path)
    folder = _quarantine_dir(layout)
    folder.mkdir(parents=True)
    store.write_atomic(folder / FILE.filename, zip_bytes)  # copied, but no reason.json yet
    assert store.recover_quarantine(layout, FILE) == "ROLLED_BACK"
    assert not folder.exists()
    assert layout.raw_zip(FILE).read_bytes() == zip_bytes
    assert layout.raw_checksum(FILE).read_bytes() == checksum.encode()


def test_t24_next_run_completes_the_interrupted_quarantine(tmp_path: Path) -> None:
    items = plan(("AMBUSDT", "1d", "2025-02"))
    bad = make_zip(b"not,a,kline\n", "d.csv")  # genuine checksum, invalid content
    files = {FILE.url: bad, FILE.checksum_url: checksum_for(bad).encode()}
    layout = layout_at(tmp_path)
    run_download(layout, client_for(FakeTransport(files)), items, RunLog(layout, "t"))
    with pytest.raises(Boom):
        store.quarantine(layout, FILE, reason="PARSE_ERROR", detail="x", _crash_hook=_crash)
    _, report = load_all(layout, items, None)  # recovery runs first, then validation
    assert report.quarantined == [FILE.filename]
    folder = _quarantine_dir(layout)
    assert (folder / FILE.filename).exists() and (folder / (FILE.filename + ".CHECKSUM")).exists()
    assert not layout.raw_zip(FILE).exists() and not layout.raw_checksum(FILE).exists()


# --- T25 -----------------------------------------------------------------------------------------

def test_t25_missing_companion_is_recorded_and_never_synthesised(tmp_path: Path) -> None:
    layout = layout_at(tmp_path)
    zip_bytes, _ = archive_payload(FILE)
    store.write_atomic(layout.raw_zip(FILE), zip_bytes)  # ZIP without a companion
    store.quarantine(layout, FILE, reason="PARSE_ERROR", detail="x")
    folder = _quarantine_dir(layout)
    assert json.loads((folder / "reason.json").read_text())["companion_missing"] is True
    assert not (folder / (FILE.filename + ".CHECKSUM")).exists()
    assert not layout.raw_checksum(FILE).exists()
    assert store.restore_from_quarantine(layout, FILE) is None  # cannot restore without it
    assert not list(layout.root.rglob("*.CHECKSUM")) and not list(layout.root.rglob("*.RECONSTRUCTED"))


# --- official re-fetch -----------------------------------------------------------------------------

def test_refetch_is_all_or_nothing_and_clears_the_marker(tmp_path: Path) -> None:
    layout, zip_bytes, checksum = _stored(tmp_path)
    other = ArchiveFile("ALPACAUSDT", "1d", "2025-05")
    other_zip, other_sum = archive_payload(other)
    store.store_raw(layout, other, other_zip, "0" * 64 + "  fake\n")  # reconstructed-style stand-in
    for f in (FILE, other):
        store.write_atomic(layout.raw_checksum(f).with_name(f.filename + ".RECONSTRUCTED"), b"{}")
    items = [plan(("AMBUSDT", "1d", "2025-02"))[0], plan(("ALPACAUSDT", "1d", "2025-05"))[0]]

    bad = {FILE.checksum_url: checksum.encode(), other.checksum_url: b"f" * 64 + b"  x\n"}
    report = run_refetch_checksums(layout, client_for(FakeTransport(bad)), items, RunLog(layout, "c"))
    assert report.failed == [other.filename] and not report.replaced
    assert layout.raw_checksum(FILE).read_bytes() == checksum.encode()  # untouched (already equal)
    assert layout.raw_checksum(FILE).with_name(FILE.filename + ".RECONSTRUCTED").exists()

    good = {FILE.checksum_url: checksum.encode(), other.checksum_url: other_sum.encode()}
    report = run_refetch_checksums(layout, client_for(FakeTransport(good)), items, RunLog(layout, "c"))
    assert sorted(report.replaced) == sorted([FILE.filename, other.filename]) and not report.failed
    assert layout.raw_checksum(other).read_bytes() == other_sum.encode()
    assert not list(layout.root.rglob("*.RECONSTRUCTED"))
    assert zip_bytes == layout.raw_zip(FILE).read_bytes()
