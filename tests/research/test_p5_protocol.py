"""P5.0 registration and training/holdout guard tests."""
from __future__ import annotations

import json
import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.research.evaluation.p5_protocol import (
    ProtocolGuardError,
    register_candidate,
    require_protocol,
    tb3_degeneracy,
)

ROOT = Path(__file__).resolve().parents[2]


def _copy_protocol_set(tmp_path: Path) -> Path:
    p5 = tmp_path / "artifacts/p5"
    p5.mkdir(parents=True)
    for name in ("track_a_protocol_v1.json", "track_b_protocol_v1.json", "holdout_final_protocol_v1.json"):
        shutil.copy2(ROOT / "artifacts/p5" / name, p5 / name)
    # The live registry now also holds real Track B candidate registrations (P5B). The budget test
    # needs a fresh family, so candidate registrations are not copied; every other line is.
    lines = [line for line in (ROOT / "artifacts/p5/experiment_registry_v1.jsonl").read_text("utf-8").splitlines()
             if line.strip() and json.loads(line).get("status") != "CANDIDATE_REGISTRATION"]
    (p5 / "experiment_registry_v1.jsonl").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return tmp_path


def test_t111c_tb3_constant_prediction_and_track_a_bagging_frequency() -> None:
    assert tb3_degeneracy(np.full(20, 0.5), [2, 4])
    assert tb3_degeneracy(np.linspace(0, 1, 20), [1, 1])
    assert not tb3_degeneracy(np.linspace(0, 1, 20), [2, 3])
    protocol = json.loads((ROOT / "artifacts/p5/track_a_protocol_v1.json").read_text("utf-8"))
    assert protocol["model"]["lightgbm_grid"]["fixed"]["bagging_freq"] == 1


def test_t112_protocol_files_hash_and_registration_precede_any_training() -> None:
    verdict = json.loads((ROOT / "artifacts/p5/P5_0_VERDICT.json").read_text("utf-8"))
    registry = [json.loads(line) for line in (ROOT / "artifacts/p5/experiment_registry_v1.jsonl")
                .read_text("utf-8").splitlines() if line.strip()]
    registrations = [e for e in registry if e.get("status") == "PROTOCOL_REGISTRATION"]
    training = [e for e in registry if str(e.get("status", "")).startswith("TRAINING")]
    assert {e["config"]["track"] for e in registrations} == {"A", "B", "holdout"}
    assert all(e["timestamp_utc"] < t["timestamp_utc"] for e in registrations for t in training)
    for entry in registrations:
        name = Path(entry["config"]["protocol_file"]).name
        assert verdict["protocol_sha256"][name] == entry["config"]["protocol_sha256"]


def test_t113_registry_budget_and_hash_guards(tmp_path: Path) -> None:
    repo = _copy_protocol_set(tmp_path)
    for i in range(18):
        register_candidate("A", f"a{i}", repo=repo)
    with pytest.raises(ProtocolGuardError, match="budget exhausted"):
        register_candidate("A", "a18", repo=repo)
    for i in range(6):
        register_candidate("B", f"b{i}", repo=repo)
    with pytest.raises(ProtocolGuardError, match="budget exhausted"):
        register_candidate("B", "b6", repo=repo)
    protocol_path = repo / "artifacts/p5/track_a_protocol_v1.json"
    protocol_path.write_text(protocol_path.read_text("utf-8") + " ", encoding="utf-8")
    with pytest.raises(ProtocolGuardError, match="hash mismatch"):
        require_protocol("A", repo=repo)


def test_t114_frozen_p4b_artifacts_unchanged_and_v12_is_seeded() -> None:
    frozen = json.loads((ROOT / "artifacts/p4b/v1_frozen_hashes.json").read_text("utf-8"))
    for name, expected in frozen["files"].items():
        actual = hashlib.sha256((ROOT / "artifacts/p4b" / name).read_bytes()).hexdigest()
        assert actual == expected, name
    changed = subprocess.run(["git", "diff", "--name-only", "--", "artifacts/p4b"], cwd=ROOT,
                             check=True, capture_output=True, text=True).stdout
    assert not changed.strip()
    v12 = json.loads((ROOT / "artifacts/p5/portfolio_results_v1_2.json").read_text("utf-8"))
    assert v12["version"] == "portfolio_sim_v1.2"
    assert v12["deterministic"] is True
    assert v12["seeds"]["random"] == 20260402
