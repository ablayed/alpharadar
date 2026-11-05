from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.research.evaluation import p5a_protocol as P


def test_registered_candidate_family_and_lightgbm_settings() -> None:
    candidates = P.candidate_family()
    assert len(candidates) == 18
    lgb = [x["config"] for x in candidates if x["config"]["family"] == "lightgbm"]
    assert len(lgb) == 16
    assert all(c["bagging_fraction"] == 0.8 and c["bagging_freq"] == 1
               and c["deterministic"] is True and c["num_threads"] == 1 and c["seed"] == 42
               for c in lgb)


def test_t122_budget_guard_refuses_nineteenth_primary_candidate(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    registry = tmp_path / "registry.jsonl"
    registry.write_text("".join(json.dumps({"status": "RUN_STARTED", "primary_cell": True,
                                             "run_id": f"p5a-candidate-c{i}-v1",
                                             "candidate_id": f"c{i}"}) + "\n"
                             for i in range(18)), encoding="utf-8")
    monkeypatch.setattr(P, "REGISTRY", registry)
    with pytest.raises(RuntimeError, match="budget is 18"):
        P.enforce_candidate_budget("candidate-19")


def test_t122_modified_protocol_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    changed = tmp_path / "protocol.json"
    changed.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(P, "TRACK_A", changed)
    with pytest.raises(RuntimeError, match="protocol changed"):
        P.verify_track_a_protocol()
