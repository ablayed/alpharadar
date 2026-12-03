"""T144 (one-time opening guard, P5C-1c hardening) and T145 (protected-value access). Fixtures only: no real
holdout data, no production registry write, artificial 64-hex tokens."""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import json
import os
import sys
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
from src.research.p5c import opening as OP
from src.research.p5c import testing_api as TA
from src.research.p5c.access import (
    AccessDenied,
    DataAccess,
    Mode,
    cap_slot,
    check_outcome_cap,
    classify_path,
    protected_read_trap,
)

pytestmark = pytest.mark.usefixtures("p5c_tripwire")

TOKEN = "0123456789abcdef" * 4
NONCE = "fedcba9876543210" * 2
REQ = {"start": "2026-03-01", "end": "2026-09-30"}
RISK = "synthetic accepted risks"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _mini(tmp: Path, *, auth: int = 1, token: str = TOKEN, nonce: str = NONCE,
          readiness: Any = lambda ctx: [{"name": "stub", "status": "PASS", "detail": ""}]) -> dict[str, Any]:
    (tmp / "code").mkdir()
    code = tmp / "code" / "mod.py"
    code.write_text("x = 1\n", "utf-8")
    spec = tmp / "spec.json"
    spec.write_text(json.dumps({"windows": {"holdout": REQ}}), "utf-8")
    manifest = tmp / "manifest.json"
    manifest.write_text(json.dumps({"created_utc": "2026-11-06T10:00:00Z", "environment": {},
                                    "files": {"code/mod.py": {"sha256": _sha(code)}}}), "utf-8")
    registry = tmp / "registry.jsonl"
    registry.write_bytes(b'{"run_id": "old", "status": "RUN_COMPLETED"}\n')
    ctx = TA.make_context(tmp, registry=registry, claim_path=tmp / "claim.json", out_dir=tmp / "out",
                          layout=Layout(tmp / "data"), labels_locked=tmp / "locked.parquet",
                          hourly_manifest=tmp / "h.json", identity_record=tmp / "i.json",
                          amendment_path=tmp / "a.json", readiness=readiness, spec_path=spec, manifest_path=manifest)
    for _ in range(auth):
        G.append_authorisation(ctx, token=token, run_nonce=nonce, now="2026-11-07T00:00:00Z",
                               manifest_sha256=_sha(manifest), spec_sha256=_sha(spec), window=REQ, risk_text=RISK)
    return {"ctx": ctx, "manifest": manifest, "spec": spec, "registry": registry, "claim": tmp / "claim.json",
            "now": "2026-11-08T00:00:00Z", "tmp": tmp}


def _open(m: dict[str, Any], token: Any = TOKEN, requested: Any = None, nonce: str = NONCE) -> Any:
    return G.open_core(m["ctx"], token, REQ if requested is None else requested, nonce, now=m["now"])


def _rows(m: dict[str, Any]) -> list[dict[str, Any]]:
    return [json.loads(x) for x in m["registry"].read_text("utf-8").splitlines() if x.strip()]


# ------------------------------------------------------------------------------------------ success
def test_t144_success_creates_a_durable_claim_and_never_stores_the_token(tmp_path: Path) -> None:
    m = _mini(tmp_path)
    claim = _open(m)
    assert m["claim"].exists() and claim.claim_id
    text = m["registry"].read_text("utf-8")
    assert "HOLDOUT_OPENING_RESERVED" in text and TOKEN not in text and TOKEN not in m["claim"].read_text("utf-8")
    assert hashlib.sha256(TOKEN.encode()).hexdigest() in text           # only the hash is recorded
    assert b"\r" not in m["registry"].read_bytes() + m["claim"].read_bytes()     # LF on Windows (O_BINARY)
    with pytest.raises(G.OpeningRefused):                                # single use
        _open(m)


# ------------------------------------------------------------------------------- PRE_CLAIM refusals
def _mut_missing_manifest(m: dict[str, Any]) -> None:
    m["manifest"].unlink()


def _mut_hash_mismatch(m: dict[str, Any]) -> None:
    (m["tmp"] / "code" / "mod.py").write_text("x = 2\n", "utf-8")


def _mut_dir_listed(m: dict[str, Any]) -> None:
    m["manifest"].write_text(json.dumps({"created_utc": "2026-11-06T10:00:00Z", "files": {"code": {"sha256": "0" * 64}}}), "utf-8")


def _mut_entry_no_sha(m: dict[str, Any]) -> None:
    m["manifest"].write_text(json.dumps({"created_utc": "2026-11-06T10:00:00Z", "files": {"code/mod.py": {}}}), "utf-8")


def _mut_corrupt_registry(m: dict[str, Any]) -> None:
    with m["registry"].open("ab") as f:
        f.write(b"{not json\n")


def _mut_late(m: dict[str, Any]) -> None:
    m["now"] = "2026-11-06T09:00:00Z"


def _mut_prior_opening(m: dict[str, Any]) -> None:
    with m["registry"].open("ab") as f:
        f.write(b'{"status": "HOLDOUT_OPENING_RESERVED"}\n')


def _mut_prior_claim(m: dict[str, Any]) -> None:
    m["claim"].write_text("{}", "utf-8")


def _mut_shadow_authorisation(m: dict[str, Any]) -> None:
    other = "f" * 64
    G.append_authorisation(m["ctx"], token=other, run_nonce="a" * 32, now="2026-11-07T01:00:00Z",
                           manifest_sha256=_sha(m["manifest"]), spec_sha256=_sha(m["spec"]), window=REQ, risk_text=RISK)


def _mut_edit_auth(key: str, value: Any) -> Any:
    def mutate(m: dict[str, Any]) -> None:
        rows = _rows(m)
        rows[-1]["config"][key] = value
        m["registry"].write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())
    return mutate


def _mut_drop_auth_field(m: dict[str, Any]) -> None:
    rows = _rows(m)
    del rows[-1]["config"]["token_sha256"]
    m["registry"].write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())


def _mut_no_readiness(m: dict[str, Any]) -> None:
    m["ctx"] = dataclasses.replace(m["ctx"], readiness=None)


def _mut_failing_readiness(m: dict[str, Any]) -> None:
    m["ctx"] = dataclasses.replace(m["ctx"], readiness=lambda c: [{"name": "locked_input", "status": "FAIL", "detail": "x"}])


def _mut_raising_readiness(m: dict[str, Any]) -> None:
    def boom(c: Any) -> list[Any]:
        raise PermissionError("synthetic")
    m["ctx"] = dataclasses.replace(m["ctx"], readiness=boom)


def _mut_env(m: dict[str, Any]) -> None:
    m["manifest"].write_text(json.dumps({"created_utc": "2026-11-06T10:00:00Z", "environment": {"numpy": "0.0.0"},
                                         "files": {}}), "utf-8")
    m["ctx"] = dataclasses.replace(m["ctx"], environment_check=G.default_environment_check)


def _mut_claim_parent_is_file(m: dict[str, Any]) -> None:
    (m["tmp"] / "afile").write_text("x", "utf-8")
    m["ctx"] = dataclasses.replace(m["ctx"], claim_path=m["tmp"] / "afile" / "claim.json")


PRE = {
    "missing_manifest": (_mut_missing_manifest, {}), "hash_mismatch": (_mut_hash_mismatch, {}),
    "manifest_lists_a_directory": (_mut_dir_listed, {}), "manifest_entry_without_sha": (_mut_entry_no_sha, {}),
    "corrupt_registry": (_mut_corrupt_registry, {}), "manifest_created_after_attempt": (_mut_late, {}),
    "prior_opening_row": (_mut_prior_opening, {}), "prior_claim_file": (_mut_prior_claim, {}),
    "shadowing_second_authorisation": (_mut_shadow_authorisation, {}),
    "no_authorisation_record": (None, {"auth": 0}),
    "auth_wrong_manifest_hash": (_mut_edit_auth("manifest_sha256", "0" * 64), {}),
    "auth_wrong_spec_hash": (_mut_edit_auth("spec_sha256", "0" * 64), {}),
    "auth_wrong_window": (_mut_edit_auth("window_end", "2026-10-01"), {}),
    "auth_predates_manifest": (_mut_edit_auth("authorised_utc", "2026-11-06T09:00:00Z"), {}),
    "auth_dated_after_attempt": (_mut_edit_auth("authorised_utc", "2026-11-09T00:00:00Z"), {}),
    "auth_written_by_another_run_nonce": (_mut_edit_auth("run_nonce", "a" * 32), {}),
    "auth_written_by_another_process": (_mut_edit_auth("process_id", os.getpid() + 1), {}),
    "auth_missing_token_hash_field": (_mut_drop_auth_field, {}),
    "readiness_hook_missing": (_mut_no_readiness, {}), "readiness_failed": (_mut_failing_readiness, {}),
    "readiness_raises": (_mut_raising_readiness, {}), "environment_mismatch": (_mut_env, {}),
    "claim_parent_is_a_file": (_mut_claim_parent_is_file, {}),
    "token_wrong": (None, {"token": "1" * 64}),
    "token_short_63_hex": (None, {"token": TOKEN[:63]}), "token_long_65_hex": (None, {"token": TOKEN + "0"}),
    "token_uppercase": (None, {"token": TOKEN.upper()}), "token_not_hex": (None, {"token": "g" * 64}),
    "token_empty": (None, {"token": ""}), "token_none": (None, {"token": None}), "token_bytes": (None, {"token": TOKEN.encode()}),
    "nonce_wrong_format": (None, {"nonce": "zz"}),
    "dates_differ": (None, {"requested": {"start": "2026-03-01", "end": "2026-10-01"}}),
    "dates_extra_key": (None, {"requested": {**REQ, "x": 1}}),
}


@pytest.mark.parametrize("case", sorted(PRE))
def test_t144_every_pre_claim_failure_is_classified_and_never_consumes_the_holdout(tmp_path: Path, case: str) -> None:
    mutate, opts = PRE[case]
    m = _mini(tmp_path, auth=opts.get("auth", 1))
    if mutate:
        mutate(m)
    before = m["registry"].read_bytes()
    pre_claim = m["claim"].exists()
    with pytest.raises(G.OpeningError) as caught:
        _open(m, opts.get("token", TOKEN), opts.get("requested"), opts.get("nonce", NONCE))
    assert type(caught.value) is G.OpeningRefused and caught.value.classification == "PRE_CLAIM"
    tok = opts.get("token", TOKEN)
    assert not (isinstance(tok, str) and tok and tok in str(caught.value))      # a token is never echoed in a message
    assert m["registry"].read_bytes() == before and m["claim"].exists() == pre_claim
    assert not issubclass(type(caught.value), G.ClaimConsumed)


def test_t144_pre_claim_refusal_by_a_permission_error_on_the_claim_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = _mini(tmp_path)
    real = G.os.open

    def deny(path: Any, flags: int, *a: Any, **k: Any) -> int:
        if Path(path) == m["claim"]:
            raise PermissionError(13, "synthetic")
        return real(path, flags, *a, **k)
    monkeypatch.setattr(G.os, "open", deny)
    before = m["registry"].read_bytes()
    with pytest.raises(G.OpeningRefused, match="PermissionError"):
        _open(m)
    assert not m["claim"].exists() and m["registry"].read_bytes() == before


def test_t144_concurrent_attempts_exactly_one_wins(tmp_path: Path) -> None:
    m = _mini(tmp_path)
    barrier, results = threading.Barrier(6), []
    lock = threading.Lock()

    def attempt() -> None:
        barrier.wait()
        try:
            _open(m)
            r = "claimed"
        except G.OpeningError:
            r = "refused"
        except Exception as exc:
            r = f"error:{type(exc).__name__}"
        with lock:
            results.append(r)
    threads = [threading.Thread(target=attempt) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("claimed") == 1 and not [r for r in results if r.startswith("error")]
    assert sum(r.get("status") == "HOLDOUT_OPENING_RESERVED" for r in _rows(m)) == 1


# --------------------------------------------------------------------------------- POST_CLAIM
def _from_guard() -> bool:
    return sys._getframe(2).f_globals.get("__name__") == G.__name__


@pytest.mark.parametrize("case", ["claim_write_fails", "claim_fsync_fails", "registry_append_fails", "registry_partial_line"])
def test_t144_post_claim_failures_keep_the_claim_and_are_never_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                        case: str) -> None:
    m = _mini(tmp_path)
    real_write, real_fsync, n = os.write, os.fsync, {"w": 0}

    def write(fd: int, data: bytes) -> int:
        if _from_guard():
            n["w"] += 1
            if case == "claim_write_fails" and n["w"] == 1:
                raise OSError(28, "synthetic disk full")
            if case == "registry_partial_line" and n["w"] == 2:
                real_write(fd, data[: len(data) // 2])
                raise OSError(28, "synthetic disk full mid line")
        return real_write(fd, data)

    def fsync(fd: int) -> None:
        if case == "claim_fsync_fails" and _from_guard():
            raise OSError(5, "synthetic fsync failure")
        real_fsync(fd)
    with monkeypatch.context() as mp:
        mp.setattr(G.os, "write", write)
        mp.setattr(G.os, "fsync", fsync)
        if case == "registry_append_fails":
            mp.setattr(G, "append_durable", lambda *a, **k: (_ for _ in ()).throw(OSError("synthetic")))
        with pytest.raises(G.ClaimConsumed) as caught:
            _open(m)
    assert caught.value.classification == "POST_CLAIM" and m["claim"].exists()
    assert "never retried automatically" in str(caught.value)
    with pytest.raises((G.OpeningRefused, json.JSONDecodeError, G.OpeningError)):    # a retry is refused
        _open(m)


def test_t144_keyboard_interrupt_after_the_claim_leaves_it_in_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = _mini(tmp_path)
    monkeypatch.setattr(G, "append_durable", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        _open(m)
    assert m["claim"].exists()


def test_t144_no_retry_construct_anywhere_in_the_opening_path() -> None:
    from src.research.p5c import open_holdout as LA
    from src.research.p5c import runner as RN
    guarded = {"open_core", "append_authorisation", "run_and_record", "run_gates", "evaluate_ha", "evaluate_hb"}
    for fn in (G.open_core, G.preclaim_checks, LA.execute, RN.run_and_record):
        tree = ast.parse(inspect.getsource(fn).lstrip())
        for node in ast.walk(tree):
            assert not isinstance(node, (ast.While, ast.AsyncFor)), fn.__name__
            if isinstance(node, ast.For):
                names = {n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
                         for n in ast.walk(node) if isinstance(n, ast.Call)}
                assert not names & guarded, (fn.__name__, names & guarded)


# --------------------------------------------------------------------- production rules (no override)
def test_t144_the_production_context_is_recognised_and_every_override_is_refused_outside_the_harness(
        monkeypatch: pytest.MonkeyPatch) -> None:
    prod = OP.PRODUCTION_CONTEXT
    assert G.is_production(prod) and prod.claim_path == K.CLAIM_PATH and prod.readiness is not None
    overrides = {
        "environment_check_replaced": dataclasses.replace(prod, environment_check=lambda manifest: None),
        "readiness_none": dataclasses.replace(prod, readiness=None),
        "readiness_replaced": dataclasses.replace(prod, readiness=lambda c: []),
        "claim_path_other": dataclasses.replace(prod, claim_path=Path("elsewhere/claim.json")),
        "registry_other": dataclasses.replace(prod, registry=Path("elsewhere.jsonl")),
        "manifest_supplied": dataclasses.replace(prod, manifest_path=Path("artifacts/p5c/holdout_model_manifest_v2.json")),
        "root_other": dataclasses.replace(prod, root=Path("elsewhere")),
        "cwd_check_off": dataclasses.replace(prod, enforce_repo_cwd=False)}
    for name, ctx in overrides.items():
        assert not G.is_production(ctx), name
    G.assert_context(prod)                                                 # production passes
    monkeypatch.delitem(sys.modules, "pytest")                              # emulate a non-test process
    for name, ctx in overrides.items():
        with pytest.raises(G.OpeningRefused, match="non-production"):
            G.assert_context(ctx)
        with pytest.raises(G.OpeningRefused):
            G.open_core(ctx, TOKEN, REQ, NONCE)
    monkeypatch.setitem(sys.modules, "pytest", pytest)


def test_t144_the_test_only_api_refuses_to_import_outside_the_harness() -> None:
    code = "import src.research.p5c.testing_api"
    import subprocess
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                       cwd=Path(__file__).resolve().parents[2], env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])})
    assert r.returncode != 0 and "test-only" in r.stderr


def test_t144_production_state_is_untouched() -> None:
    assert not K.CLAIM_PATH.exists()
    rows = [json.loads(x) for x in K.REGISTRY.read_text("utf-8").splitlines() if x.strip()]
    assert not any(str(r.get("status", "")).startswith("HOLDOUT_") for r in rows)
    assert not Path("artifacts/p4a/holdout_access_log.jsonl").exists()


def test_t144_old_entrypoint_with_override_arguments_no_longer_exists() -> None:
    from src.research.p5c import evaluate as EV
    assert not hasattr(EV, "holdout_entrypoint") and not hasattr(G, "open_holdout")
    assert list(inspect.signature(G.open_core).parameters) == ["ctx", "token", "requested", "run_nonce", "now"]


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


def _freeze_rows(m: dict[str, Any], superseded_first: bool = True) -> None:
    """Two registered freezes: an older (superseded) manifest A and the live manifest B."""
    manifest_b = _sha(m["manifest"])
    old = m["tmp"] / "old_manifest.json"
    old.write_text(json.dumps({"created_utc": "2026-11-05T10:00:00Z", "environment": {}, "files": {}}), "utf-8")
    manifest_a = _sha(old)
    rows = [{"run_id": "p5c1-freeze-v1", "status": "P5C_FREEZE_REGISTRATION",
             "config": {"manifest_path": "old_manifest.json", "manifest_sha256": manifest_a, "spec_path": "spec.json",
                        "spec_sha256": _sha(m["spec"])}},
            {"run_id": "p5c1-freeze-v2", "status": "P5C_FREEZE_REGISTRATION",
             "config": {"manifest_path": "manifest.json", "manifest_sha256": manifest_b, "spec_path": "spec.json",
                        "spec_sha256": _sha(m["spec"])}}]
    if superseded_first:
        rows.append({"run_id": "p5c1-freeze-v1-superseded", "status": "P5C_FREEZE_SUPERSEDED",
                     "config": {"superseded_manifest_sha256": manifest_a}})
    with m["registry"].open("ab") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows).encode())


def test_guard_resolves_the_authoritative_manifest_from_the_registry(tmp_path: Path) -> None:
    m = _mini(tmp_path)
    # the authorisation was written before the freeze rows; appending them keeps exactly one authorisation record
    _freeze_rows(m)
    live = G.authoritative_freeze(m["registry"])
    assert live is not None and live["manifest_path"] == "manifest.json"
    m["ctx"] = dataclasses.replace(m["ctx"], manifest_path=None, spec_path=None)
    claim = _open(m)
    assert claim.manifest_sha256 == _sha(tmp_path / "manifest.json")


def test_guard_refuses_a_superseded_or_non_authoritative_manifest(tmp_path: Path) -> None:
    m = _mini(tmp_path)
    _freeze_rows(m)
    m["ctx"] = dataclasses.replace(m["ctx"], manifest_path=tmp_path / "old_manifest.json")
    with pytest.raises(G.OpeningRefused, match="authoritative"):
        _open(m)
    assert not m["claim"].exists()


def test_guard_refuses_when_the_spec_differs_from_the_registered_freeze(tmp_path: Path) -> None:
    m = _mini(tmp_path)
    _freeze_rows(m)
    m["spec"].write_text(json.dumps({"windows": {"holdout": REQ}, "x": 1}), "utf-8")
    with pytest.raises(G.OpeningRefused, match="differs from the registered freeze"):
        _open(m)


def test_guard_refuses_when_every_registered_freeze_is_superseded(tmp_path: Path) -> None:
    m = _mini(tmp_path)
    _freeze_rows(m)
    with m["registry"].open("ab") as f:
        f.write((json.dumps({"status": "P5C_FREEZE_SUPERSEDED",
                             "config": {"superseded_manifest_sha256": _sha(m["manifest"])}}) + "\n").encode())
    with pytest.raises(G.OpeningRefused, match="superseded"):
        _open(m)


def test_guard_without_any_registered_freeze_cannot_resolve_a_manifest(tmp_path: Path) -> None:
    m = _mini(tmp_path)
    m["ctx"] = dataclasses.replace(m["ctx"], manifest_path=None, spec_path=None)
    with pytest.raises(G.OpeningRefused, match="no registered freeze"):
        _open(m)
