"""T144 (one-time opening guard) and T145 (protected-value access). Fixtures only: no real holdout data,
no production registry write, artificial tokens."""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from src.research.history.store import Layout
from src.research.p5c import constants as K
from src.research.p5c import guard as G
from src.research.p5c.access import (
    AccessDenied,
    DataAccess,
    Mode,
    cap_slot,
    check_outcome_cap,
    classify_path,
    protected_read_trap,
)

TOKEN = "artificial-test-token"
REQ = {"start": "2026-03-01", "end": "2026-09-30"}


def _setup(tmp: Path, *, auth: bool = True, token: str = TOKEN) -> dict[str, Any]:
    (tmp / "code").mkdir()
    code = tmp / "code" / "mod.py"
    code.write_text("x = 1\n", "utf-8")
    spec = tmp / "spec.json"
    spec.write_text(json.dumps({"windows": {"holdout": REQ}}), "utf-8")
    manifest = tmp / "manifest.json"
    manifest.write_text(json.dumps({"created_utc": "2026-11-06T10:00:00Z", "environment": {},
                                    "files": {"code/mod.py": {"sha256": hashlib.sha256(code.read_bytes()).hexdigest()}}}), "utf-8")
    registry = tmp / "registry.jsonl"
    rows: list[dict[str, Any]] = [{"run_id": "old", "status": "RUN_COMPLETED"}]
    if auth:
        rows.append({"run_id": "p5c2-authorisation", "status": "HOLDOUT_AUTHORISATION", "config": {
            "token_sha256": G.token_hash(token), "authorised_utc": "2026-11-07T00:00:00Z",
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest()}})
    registry.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    return {"root": tmp, "manifest_path": manifest, "spec_path": spec, "registry": registry,
            "claim_path": tmp / "claim.json", "environment_check": lambda m: None,
            "now": "2026-11-08T00:00:00Z"}


def _open(kw: dict[str, Any], token: str = TOKEN, requested: dict[str, Any] | None = None) -> Any:
    return G.open_holdout(token, requested or REQ, **kw)


def test_t144_success_creates_durable_claim_and_never_stores_plaintext(tmp_path: Path) -> None:
    kw = _setup(tmp_path)
    claim = _open(kw)
    assert kw["claim_path"].exists() and claim.claim_id
    registry_text = kw["registry"].read_text("utf-8")
    assert "HOLDOUT_OPENING_RESERVED" in registry_text
    assert TOKEN not in registry_text and TOKEN not in kw["claim_path"].read_text("utf-8")
    with pytest.raises(G.OpeningRefused):          # second attempt fails closed
        _open(kw)


@pytest.mark.parametrize("case", ["missing_manifest", "hash_mismatch", "too_late", "no_authorisation",
                                  "wrong_token", "empty_token", "prior_record", "prior_claim", "bad_dates",
                                  "auth_hash_mismatch"])
def test_t144_refusals(tmp_path: Path, case: str) -> None:
    kw = _setup(tmp_path, auth=case != "no_authorisation")
    token, requested = TOKEN, dict(REQ)
    if case == "missing_manifest":
        kw["manifest_path"].unlink()
    elif case == "hash_mismatch":
        (tmp_path / "code" / "mod.py").write_text("x = 2\n", "utf-8")
    elif case == "too_late":
        kw["now"] = "2026-11-06T09:00:00Z"
    elif case == "wrong_token":
        token = "other"
    elif case == "empty_token":
        token = ""
    elif case == "prior_record":
        with kw["registry"].open("a", encoding="utf-8") as f:
            f.write(json.dumps({"status": "HOLDOUT_OPENING_RESERVED"}) + "\n")
    elif case == "prior_claim":
        kw["claim_path"].write_text("{}", "utf-8")
    elif case == "bad_dates":
        requested["end"] = "2026-10-01"
    elif case == "auth_hash_mismatch":
        kw["spec_path"].write_text(json.dumps({"windows": {"holdout": REQ}, "x": 1}), "utf-8")
    with pytest.raises(G.OpeningRefused):
        _open(kw, token, requested)
    if case != "prior_claim":
        assert not kw["claim_path"].exists()


def test_t144_concurrent_attempts_exactly_one_wins(tmp_path: Path) -> None:
    kw = _setup(tmp_path)
    barrier = threading.Barrier(2)
    results: list[str] = []

    def attempt() -> None:
        barrier.wait()
        try:
            _open(kw)
            results.append("claimed")
        except G.OpeningRefused:
            results.append("refused")

    threads = [threading.Thread(target=attempt) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["claimed", "refused"]
    rows = [json.loads(x) for x in kw["registry"].read_text("utf-8").splitlines()]
    assert sum(r.get("status") == "HOLDOUT_OPENING_RESERVED" for r in rows) == 1


def test_t144_crash_after_claim_before_read_stays_potentially_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kw = _setup(tmp_path)

    def boom(*a: Any, **k: Any) -> None:
        raise OSError("simulated crash after the claim file")

    monkeypatch.setattr(G, "append_durable", boom)
    with pytest.raises(OSError):
        _open(kw)
    assert kw["claim_path"].exists()
    assert json.loads(kw["claim_path"].read_text("utf-8"))["state"] == "RESERVED_POTENTIALLY_OPENED"
    monkeypatch.undo()
    with pytest.raises(G.OpeningRefused, match="claim"):   # never retried automatically
        _open(kw)


def test_t144_environment_contract_mismatch_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kw = _setup(tmp_path)
    kw["manifest_path"].write_text(json.dumps({"created_utc": "2026-11-06T10:00:00Z",
                                               "environment": {"numpy": "0.0.0"}, "files": {}}), "utf-8")
    kw["environment_check"] = G.default_environment_check
    monkeypatch.setattr(G.P, "verify_locked_environment", lambda: {"numpy": "2.4.2"})
    with pytest.raises(G.OpeningRefused, match="environment"):
        _open(kw)


def test_t144_production_state_is_untouched() -> None:
    assert not K.CLAIM_PATH.exists()
    rows = [json.loads(x) for x in K.REGISTRY.read_text("utf-8").splitlines() if x.strip()]
    assert not any(str(r.get("status", "")).startswith("HOLDOUT_OPENING") for r in rows)
    assert not Path("artifacts/p4a/holdout_access_log.jsonl").exists()


def test_t144_holdout_entrypoint_refuses_without_manifest(tmp_path: Path) -> None:
    from src.research.p5c.evaluate import holdout_entrypoint
    kw = _setup(tmp_path)
    kw["manifest_path"].unlink()
    with pytest.raises(G.OpeningRefused):
        holdout_entrypoint(TOKEN, REQ, **kw)
    assert not kw["claim_path"].exists()


# ------------------------------------------------------------------------------------ T145
@pytest.mark.parametrize("path,expected", [
    ("data/research/labels/labels_v1_holdout_locked.parquet", "PROTECTED"),
    ("data/research/canonical/candles_1h_v4/symbol=BTCUSDT/year=2026/month=03/part.parquet", "PROTECTED"),
    ("data/research/canonical/candles_1h_v4/symbol=BTCUSDT\\year=2026\\month=10\\part.parquet", "PROTECTED"),
    ("data/raw/BTCUSDT-1h-2026-05.zip", "PROTECTED"),
    ("data/research/canonical/candles_1h_v4/symbol=BTCUSDT/year=2026/month=02/part.parquet", "DEVELOPMENT"),
    ("data/research/labels/labels_v1.parquet", "DEVELOPMENT"),
    ("data/research/universe/universe_membership_v2.parquet", "MIXED_UNKNOWN"),
])
def test_t145_path_classification(path: str, expected: str) -> None:
    assert classify_path(path) == expected


def test_t145_rehearsal_refuses_protected_paths_and_maturity(tmp_path: Path) -> None:
    access = DataAccess(Mode.REHEARSAL, layout=Layout(tmp_path))
    with pytest.raises(AccessDenied):
        access.check_path(K.LABELS_LOCKED, "HA_POPULATION")
    with pytest.raises(AccessDenied):
        access.check_path("x/year=2026/month=03/part.parquet", "HB_MARKET")
    with pytest.raises(AccessDenied):       # a label whose maturity is on/after 2026-03-01
        access.read_labels(["day"], 14, K.day_idx(K.REHEARSAL_START), K.PROTECTED_FIRST_DAY - 14)
    with pytest.raises(AccessDenied):       # bar open on 2026-03-01 00:00 in rehearsal
        access.load_market_series("BTCUSDT", "HB_MARKET", 0, K.PROTECTED_FIRST_DAY * 24)
    assert access.log.protected_reads() == []


def test_t145_holdout_mode_requires_claim_and_obeys_role_caps(tmp_path: Path) -> None:
    with pytest.raises(AccessDenied):
        DataAccess(Mode.HOLDOUT)
    access = DataAccess(Mode.HOLDOUT, claim=object(), layout=Layout(tmp_path))
    oct1 = K.slot_of(K.CAP_HB_MARKET)
    with pytest.raises(AccessDenied):
        access.load_market_series("BTCUSDT", "HB_MARKET", 0, oct1)          # 2026-10-01 00:00 bar refused
    with pytest.raises(AccessDenied):
        access.load_market_series("BTCUSDT", "HA_FEATURES", 0, oct1)
    with pytest.raises(AccessDenied):
        access.load_market_series("BTCUSDT", "HA_OUTCOME", 0, 0)            # outcome role never reads bars
    assert access.load_market_series("BTCUSDT", "HB_MARKET", 0, oct1 - 1) is None   # 09-30 23:00 passes the cap
    with pytest.raises(AccessDenied):
        access.check_path("x/symbol=BTCUSDT/year=2026/month=10/part.parquet", "HB_MARKET")
    with pytest.raises(AccessDenied):
        access.read_labels(["day"], 14, K.PROTECTED_FIRST_DAY - 1, K.day_idx(K.HOLDOUT_END))
    with pytest.raises(AccessDenied):
        access.read_labels(["day"], 14, K.PROTECTED_FIRST_DAY, K.day_idx(K.HOLDOUT_END) + 1)


def test_t145_outcome_tail_cap_boundary() -> None:
    last_ok = K.slot_of(K.CAP_HA_OUTCOME) - 1               # bar opening 2026-10-13 23:00
    check_outcome_cap(np.array([last_ok]))
    with pytest.raises(AccessDenied):
        check_outcome_cap(np.array([last_ok + 1]))           # bar opening 2026-10-14 00:00
    assert cap_slot("HA_OUTCOME") == K.slot_of(K.CAP_HA_OUTCOME)


def test_t145_trap_blocks_accidental_protected_reads(tmp_path: Path) -> None:
    fake = tmp_path / "symbol=X" / "year=2026" / "month=05"
    fake.mkdir(parents=True)
    target = fake / "part.parquet"
    pq.write_table(pa.table({"a": [1]}), target)             # artificial fixture, not real data
    locked = tmp_path / "labels_v1_holdout_locked.parquet"
    locked.write_bytes(b"artificial")
    with protected_read_trap(Mode.REHEARSAL) as denied:
        for fn in (lambda: pq.read_table(target), lambda: pq.ParquetFile(target),
                   lambda: pq.read_metadata(target), lambda: open(locked, "rb"),
                   lambda: Path(locked).read_bytes(), lambda: Path(target).open("rb")):
            with pytest.raises(AccessDenied):
                fn()
        ok = tmp_path / "dev.txt"
        ok.write_text("fine", "utf-8")
        assert ok.read_text("utf-8") == "fine"
    assert len(denied) == 6
    assert pq.read_table(target).num_rows == 1                # trap removed afterwards


def _freeze_rows(tmp: Path, kw: dict[str, Any], superseded_first: bool = True) -> None:
    """Two registered freezes: an older (superseded) manifest A and the live manifest B."""
    manifest_b = hashlib.sha256(kw["manifest_path"].read_bytes()).hexdigest()
    old = tmp / "old_manifest.json"
    old.write_text(json.dumps({"created_utc": "2026-11-05T10:00:00Z", "environment": {}, "files": {}}), "utf-8")
    manifest_a = hashlib.sha256(old.read_bytes()).hexdigest()
    spec = "spec.json"
    rows = [{"run_id": "p5c1-freeze-v1", "status": "P5C_FREEZE_REGISTRATION",
             "config": {"manifest_path": "old_manifest.json", "manifest_sha256": manifest_a, "spec_path": spec}},
            {"run_id": "p5c1-freeze-v2", "status": "P5C_FREEZE_REGISTRATION",
             "config": {"manifest_path": "manifest.json", "manifest_sha256": manifest_b, "spec_path": spec}}]
    if superseded_first:
        rows.append({"run_id": "p5c1-freeze-v1-superseded", "status": "P5C_FREEZE_SUPERSEDED",
                     "config": {"superseded_manifest_sha256": manifest_a}})
    with kw["registry"].open("a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))


def test_guard_resolves_the_authoritative_v2_manifest_from_the_registry(tmp_path: Path) -> None:
    kw = _setup(tmp_path)
    _freeze_rows(tmp_path, kw)
    live = G.authoritative_freeze(kw["registry"])
    assert live is not None and live["manifest_path"] == "manifest.json"
    kw.pop("manifest_path")
    kw.pop("spec_path")                      # resolved from the registry, not hardcoded to a version
    claim = _open(kw)
    assert claim.manifest_sha256 == hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()


def test_guard_refuses_a_superseded_or_non_authoritative_manifest(tmp_path: Path) -> None:
    kw = _setup(tmp_path)
    _freeze_rows(tmp_path, kw)
    kw["manifest_path"] = tmp_path / "old_manifest.json"        # the superseded v1-style manifest
    with pytest.raises(G.OpeningRefused, match="authoritative"):
        _open(kw)
    assert not kw["claim_path"].exists()


def test_guard_refuses_when_every_registered_freeze_is_superseded(tmp_path: Path) -> None:
    kw = _setup(tmp_path)
    _freeze_rows(tmp_path, kw)
    manifest_b = hashlib.sha256(kw["manifest_path"].read_bytes()).hexdigest()
    with kw["registry"].open("a", encoding="utf-8") as f:
        f.write(json.dumps({"status": "P5C_FREEZE_SUPERSEDED", "config": {"superseded_manifest_sha256": manifest_b}}) + "\n")
    with pytest.raises(G.OpeningRefused, match="superseded"):
        G.authoritative_freeze(kw["registry"])


def test_guard_without_any_registered_freeze_cannot_resolve_a_manifest(tmp_path: Path) -> None:
    kw = _setup(tmp_path)
    kw.pop("manifest_path")
    kw.pop("spec_path")
    with pytest.raises(G.OpeningRefused, match="no registered freeze"):
        _open(kw)
