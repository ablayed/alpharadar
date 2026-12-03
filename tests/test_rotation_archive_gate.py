import hashlib
import io
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts.research import rotation_archive_gate as gate
from scripts.research.phase2_backtest import HOUR, SYMBOLS, epoch, next_month


def fixture_zip(item: gate.Archive, *, gap: bool = False) -> bytes:
    start = epoch(item.month + "-01")
    end = epoch(next_month(item.month) + "-01")
    rows = []
    for i, ts in enumerate(range(start, end, HOUR)):
        if gap and i == 7:
            continue
        rows.append(f"{ts * 1000},100,102,99,101,1,{(ts + HOUR) * 1000 - 1},100000,1,1,1,0\n")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(item.filename.replace(".zip", ".csv"), "".join(rows))
    return buffer.getvalue()


def put(cache: Path, item: gate.Archive, *, gap: bool = False) -> None:
    data = fixture_zip(item, gap=gap)
    (cache / item.filename).write_bytes(data)
    (cache / item.sidecar).write_text(f"{hashlib.sha256(data).hexdigest()}  {item.filename}\n")


def test_cli_clock_gate_and_no_public_clock_override(tmp_path: Path):
    if datetime.now(UTC) >= gate.READY:
        pytest.skip("actual not-ready subprocess test predates protocol release")
    output = tmp_path / "missing-parent" / "report.json"
    args = [
        sys.executable,
        "-m",
        "scripts.research.rotation_archive_gate",
        "--cache",
        str(tmp_path / "missing-cache"),
        "--output",
        str(output),
    ]
    run = subprocess.run(args, capture_output=True, text=True, check=False)
    assert run.returncode == 2 and "ROTATION_NOT_READY" in run.stderr
    assert not output.parent.exists()
    run = subprocess.run(
        args + ["--now", "2027-08-01"], capture_output=True, text=True, check=False
    )
    assert run.returncode == 2 and "unrecognized arguments" in run.stderr


def test_utc_gate_short_circuits_even_path_metadata(monkeypatch, tmp_path: Path):
    def fail(*args, **kwargs):
        raise AssertionError("path access before readiness")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "exists", fail)
        patch.setattr(Path, "is_symlink", fail)
        patch.setattr(gate, "_load", fail)
        assert (
            gate._run(
                tmp_path, tmp_path / "r.json", now=datetime(2027, 7, 31, 23, 59, 59, tzinfo=UTC)
            )
            == 2
        )


def test_sidecar_requires_named_archive_full_digest_and_coverage(tmp_path: Path):
    item = gate.MANIFEST[0]
    put(tmp_path, item)
    sidecar = tmp_path / item.sidecar
    word = sidecar.read_text().split()[0]
    sidecar.write_text(f"{word}  Wrong.zip\n")
    with pytest.raises(ValueError, match="basename"):
        gate._read_one(tmp_path, item)
    sidecar.write_text(f"{'0' * 64}  {item.filename}\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        gate._read_one(tmp_path, item)
    put(tmp_path, item, gap=True)
    with pytest.raises(ValueError, match="missing, duplicate, or mistimed"):
        gate._read_one(tmp_path, item)


def test_explicit_missing_inputs_and_output_preservation(tmp_path: Path, capsys):
    out = tmp_path / "r.json"
    assert gate._run(tmp_path, out, now=gate.READY) == 2
    assert not out.exists()
    assert "ROTATION_INPUT_OR_OUTPUT_REFUSED" in capsys.readouterr().err
    out.write_text("do not replace")
    assert gate._run(tmp_path, out, now=gate.READY) == 2
    assert out.read_text() == "do not replace"
    assert "will not overwrite" in capsys.readouterr().err


def test_exact_manifest_and_positive_full_synthetic_archive_path(tmp_path: Path):
    items = gate.MANIFEST
    assert len(items) == 20
    assert {item.symbol for item in items} == set(SYMBOLS)
    for item in items:
        put(tmp_path, item)
    market, hashes = gate._load(tmp_path)
    assert len(hashes) == len(items) == 20
    for bars in market.values():
        assert bars[0].ts == epoch("2027-03-01")
        assert bars[-1].ts == epoch("2027-07-01")
    out = tmp_path / "r.json"
    assert gate._run(tmp_path, out, now=gate.READY) == 0
    assert "ROTATION_REVIEW_REPORT_NO_PROMOTION" in out.read_text()


def test_output_created_during_scoring_is_not_replaced(monkeypatch, tmp_path: Path):
    output = tmp_path / "report.json"
    monkeypatch.setattr(gate, "_load", lambda _: ({}, {}))

    def racy_compare(*args):
        output.write_text("concurrent writer")
        return {}

    monkeypatch.setattr(gate, "compare", racy_compare)
    assert gate._run(tmp_path, output, now=gate.READY) == 2
    assert output.read_text() == "concurrent writer"
