import json
from pathlib import Path

import pytest

from scripts.research import phase3a_development as dev
from scripts.research.phase2_backtest import Hour


def test_rehearsal_only_requests_frozen_phase2_development_files(monkeypatch, tmp_path: Path):
    requests = []

    def archive(cache, symbol, month, download):
        requests.append((symbol, month, download))
        return [Hour(0, 1, 1, 1, 1, 1)], "verified"

    reference = {f"{s}:{m}": "verified" for s in dev.SYMBOLS for m in dev.MONTHS}
    artifact = tmp_path / "reference.json"
    artifact.write_text(json.dumps({"provenance": {"sha256": reference}}))
    monkeypatch.setattr(dev, "REFERENCE", artifact)
    monkeypatch.setattr(dev, "archive_month", archive)
    with pytest.raises((KeyError, ValueError)):
        dev.rehearse(tmp_path)
    assert len(requests) == 32
    assert {month for _, month, _ in requests} == {
        "2024-06",
        "2024-07",
        "2024-08",
        "2024-09",
        "2024-10",
        "2024-11",
        "2024-12",
        "2025-01",
    }
    assert all(not flag for _, _, flag in requests)
