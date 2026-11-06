"""T143: candidate budget, frozen protocol hashes and the append-only registry."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.research.p5b import clarify as CL
from src.research.p5b import protocol as P


def started(candidate: str, attempt: str = "v1") -> dict[str, str]:
    return {"run_id": f"{P.CANDIDATE_RUN_PREFIX}{candidate}-{attempt}", "candidate_id": candidate,
            "status": "RUN_STARTED"}


def test_t143_seventh_candidate_and_unknown_names_are_refused(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    for cid in P.CANDIDATES:
        P.enforce_candidate_budget(cid, registry)
        P.append_registry(started(cid), registry)
    with pytest.raises(RuntimeError, match="not a registered Track B candidate"):
        P.enforce_candidate_budget("TB7", registry)
    with pytest.raises(RuntimeError):
        P.enforce_candidate_budget("hyper_tuned_TB3", registry)
    P.enforce_candidate_budget("TB3", registry)                    # a registered one may rerun (new attempt)


def test_t143_budget_counts_distinct_candidates_even_if_registry_is_full(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    for cid in P.CANDIDATES:
        P.append_registry(started(cid), registry)
    assert len({r["candidate_id"] for r in P.registry_rows(registry)}) == P.CANDIDATE_BUDGET == 6


def test_t143_protocol_hashes_are_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    hashes = P.verify_protocols()
    assert hashes[str(P.TRACK_B)] == P.EXPECTED_TRACK_B
    assert hashes[str(P.HOLDOUT_PROTOCOL)] == P.EXPECTED_HOLDOUT
    assert hashes[str(P.TRACK_A)] == P.EXPECTED_TRACK_A
    monkeypatch.setattr(P, "EXPECTED_TRACK_B", "0" * 64)
    with pytest.raises(RuntimeError, match="frozen protocol changed"):
        P.verify_protocols()


def test_t143_registry_is_append_only(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    registry.write_bytes(b'{"run_id": "old", "status": "RUN_COMPLETED"}\n')
    before = registry.read_bytes()
    P.append_registry({"run_id": "new", "status": "RUN_STARTED"}, registry)
    after = registry.read_bytes()
    assert after.startswith(before) and after.count(b"\n") == 2
    assert [r["run_id"] for r in P.registry_rows(registry)] == ["old", "new"]


def test_t143_clarification_is_deterministic_and_changes_nothing_frozen(tmp_path: Path) -> None:
    doc = CL.document()
    assert doc["substantive_changes_to_frozen_protocols"] == []
    assert {f"B{i}" for i in range(1, 16)} <= set(doc["decisions"])
    assert all(v["relation"] and v["source"] for v in doc["decisions"].values())
    assert P.canonical_bytes(doc) == P.canonical_bytes(CL.document())
    registry = tmp_path / "registry.jsonl"
    registry.write_bytes(b"")
    out = tmp_path / "clar.json"
    first = CL.register(out, registry)
    second = CL.register(out, registry)
    assert first == second and len(P.registry_rows(registry)) == 1
    out.write_text(json.dumps({"changed": True}), "utf-8")
    with pytest.raises(RuntimeError, match="different content"):
        CL.register(out, registry)


def test_registered_clarification_matches_the_committed_artifact() -> None:
    path = CL.OUTPUT
    if path.exists():
        assert path.read_bytes() == P.canonical_bytes(CL.document())


def test_clarification_v2_extends_v1_without_changing_it() -> None:
    v1, v2 = CL.document(), CL.document_v2()
    assert v2["decisions"] == v1["decisions"]
    assert set(v1["implementation_clarifications"]) < set(v2["implementation_clarifications"])
    assert all(v1["implementation_clarifications"][k] == v2["implementation_clarifications"][k]
               for k in v1["implementation_clarifications"])
    assert v2["supersedes"]["sha256"] == P.sha256_bytes(P.canonical_bytes(v1))
    assert v2["substantive_changes_to_frozen_protocols"] == []
    if CL.OUTPUT_V2.exists():
        assert CL.OUTPUT_V2.read_bytes() == P.canonical_bytes(v2)
