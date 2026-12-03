"""P5C-1c: end-to-end launcher tests on SYNTHETIC fixtures (temporary registry/claim/data paths through the
test-only API). Only the H_A/H_B mathematics is stubbed; guard, gates, access layer, read trap and durable
writers run for real. The tripwire fails any touch of the real data tree, claim or registry."""
from __future__ import annotations

import ast
import hashlib
import inspect
import io
import json
import os
import re
import secrets
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
from _p5c_fixtures import (
    FIRST,
    LAST,
    REPO,
    SYMS,
    World,
    bar_rows,
    default_label_rows,
    label_columns,
    tree_state,
)

from src.research.p5b import engine as E
from src.research.p5c import constants as K
from src.research.p5c import evaluate as EV
from src.research.p5c import hb as HB
from src.research.p5c import guard as G
from src.research.p5c import open_holdout as LAUNCHER
from src.research.p5c import preclaim as PC
from src.research.p5c import runner as RN
from src.research.p5c import testing_api as TA
from src.research.p5c.access import AccessDenied, DataAccess, Mode

pytestmark = pytest.mark.usefixtures("p5c_tripwire")

TOKEN = "ab" * 32
NONCE = "cd" * 16
PHRASE = K.CONFIRMATION_PHRASE


def _rows(world: World) -> list[dict[str, Any]]:
    return [json.loads(x) for x in world.registry.read_text("utf-8").splitlines() if x.strip()]


def _statuses(world: World) -> list[str]:
    return [str(r.get("status")) for r in _rows(world)]


def _fix_secrets(monkeypatch: pytest.MonkeyPatch, *, forbid_token: bool = False) -> list[int]:
    real, seen = secrets.token_hex, []

    def fake(n: int | None = None) -> str:
        seen.append(n or 0)
        if n == 32:
            if forbid_token:
                raise AssertionError("a token was generated")
            return TOKEN
        if n == 16:
            return NONCE
        return real(n)
    monkeypatch.setattr(secrets, "token_hex", fake)
    return seen


class Stubs:
    def __init__(self) -> None:
        self.ha_calls = self.hb_calls = 0
        self.max_day_seen: int | None = None


def _stub_math(monkeypatch: pytest.MonkeyPatch, *, ha_exc: BaseException | None = None,
               hb_exc: BaseException | None = None) -> Stubs:
    st = Stubs()

    def ha(access: Any, models: Any, win: Any) -> dict[str, Any]:
        st.ha_calls += 1
        labels = access.read_labels(["day", "horizon"], 14, win["first_day"], win["last_day"])
        st.max_day_seen = int(labels["day"].max())
        if ha_exc is not None:
            raise ha_exc
        return {"decision": "DO_NOT_REJECT", "p_joint": 0.5}

    def hb(access: Any, win: Any, claim: Any = None) -> Any:
        st.hb_calls += 1
        if hb_exc is not None:
            raise hb_exc
        return ({"decision": "NON_REJECTION_OR_GATE_FAILED", "p_one_sided": 0.5, "condition_p_below_alpha": False,
                 "condition_observed_drawdown_not_worse": True}, {}, None)
    monkeypatch.setattr(EV, "evaluate_ha", ha)
    monkeypatch.setattr(EV, "evaluate_hb", hb)
    return st


def _run(world: World, *, dry_run: bool = False, answer: str = PHRASE, ctx: Any = None) -> tuple[int, str]:
    out = io.StringIO()
    code = TA.run_launcher(ctx or world.context(), dry_run=dry_run, input_fn=lambda prompt: answer, out=out)
    return code, out.getvalue()


def _all_bytes(world: World) -> bytes:
    return b"".join(p.read_bytes() for p in world.root.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl"))


def _created_bytes(world: World) -> bytes:
    """Only what the launcher itself writes: registry, claim and the output directory."""
    parts = [world.registry.read_bytes()]
    parts += [p.read_bytes() for p in ([world.claim] if world.claim.exists() else [])]
    parts += [p.read_bytes() for p in sorted(world.out_dir.glob("*"))] if world.out_dir.exists() else []
    return b"".join(parts)


# ------------------------------------------------------------------------------------ phrase / dry run
@pytest.mark.parametrize("answer", ["", "j'autorise l'ouverture unique du holdout", PHRASE + " ", " " + PHRASE, "yes"])
def test_wrong_phrase_exits_pre_claim_and_writes_nothing(p5c_world: World, monkeypatch: pytest.MonkeyPatch,
                                                         answer: str) -> None:
    _fix_secrets(monkeypatch, forbid_token=True)
    before = tree_state(p5c_world.root)
    code, out = _run(p5c_world, answer=answer)
    assert code == LAUNCHER.EXIT_PRE and "did not match" in out
    assert tree_state(p5c_world.root) == before and not p5c_world.claim.exists()


def test_dry_run_writes_nothing_generates_no_token_and_reports_not_executed(p5c_world: World,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    _fix_secrets(monkeypatch, forbid_token=True)
    before = tree_state(p5c_world.root)
    code, out = _run(p5c_world, dry_run=True)
    assert code == 0
    assert tree_state(p5c_world.root) == before                         # no record, no claim, no probe leftovers
    assert out.count("[NOT_EXECUTED]") == 2 and "authorisation-record validation" in out and "post-claim gates" in out
    assert "PRECLAIM_TECHNICAL_CHECKS_PASS" in out and "does not mean the protected data are complete" in out
    assert "[PASS] protected_inputs_exist_by_name_only" in out
    assert not any(s.startswith("HOLDOUT_") for s in _statuses(p5c_world))


def test_dry_run_fails_on_a_missing_protected_input_and_still_writes_nothing(p5c_world: World) -> None:
    p5c_world.locked.unlink()
    before = tree_state(p5c_world.root)
    code, out = _run(p5c_world, dry_run=True)
    assert code == LAUNCHER.EXIT_PRE and "PRECLAIM_TECHNICAL_CHECKS_FAILED" in out and "locked label file" in out
    assert tree_state(p5c_world.root) == before


def test_an_inconsistent_registered_dataset_digest_is_refused_before_the_claim(p5c_world: World) -> None:
    body = json.loads(p5c_world.hourly_manifest.read_text("utf-8"))
    body["dataset_hash"] = "0" * 64
    p5c_world.hourly_manifest.write_text(json.dumps(body), "utf-8")
    p5c_world.write_manifest()
    before = tree_state(p5c_world.root)
    code, out = _run(p5c_world, dry_run=True)
    assert code == LAUNCHER.EXIT_PRE and "registered dataset digest does not match" in out
    assert tree_state(p5c_world.root) == before


@pytest.mark.parametrize("missing", ["BTCUSDT/year=2026/month=10", "ETHUSDT/year=2026/month=03"])
def test_readiness_requires_btc_eth_partitions_month_03_to_10_by_name(p5c_world: World, missing: str) -> None:
    import shutil
    sym, year, month = missing.split("/")
    shutil.rmtree(p5c_world.layout.dataset_dir("candles_1h_v4") / f"symbol={sym}" / year / month)
    code, out = _run(p5c_world, dry_run=True)
    assert code == LAUNCHER.EXIT_PRE and f"{sym} {month}" in out


def test_dry_run_refuses_when_a_previous_authorisation_or_claim_exists(p5c_world: World) -> None:
    p5c_world.seed_registry([{"run_id": "x", "status": "HOLDOUT_AUTHORISATION", "config": {}}])
    code, out = _run(p5c_world, dry_run=True)
    assert code == LAUNCHER.EXIT_PRE and "HOLDOUT_AUTHORISATION records" in out
    p5c_world.seed_registry()
    p5c_world.claim.parent.mkdir(parents=True, exist_ok=True)
    p5c_world.claim.write_text("{}", "utf-8")
    code, out = _run(p5c_world, dry_run=True)
    assert code == LAUNCHER.EXIT_PRE and "claim already exists" in out


# ------------------------------------------------------------------------------ successful opening
def test_successful_synthetic_opening_persists_every_result_and_records_hashes(p5c_world: World,
                                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    _fix_secrets(monkeypatch)
    stubs = _stub_math(monkeypatch)
    sequence: list[int] = []

    def counting(ctx: Any) -> list[dict[str, Any]]:
        sequence.append(sum(r.get("status") == "HOLDOUT_AUTHORISATION" for r in _rows(p5c_world)))
        return PC.run_checks(ctx)
    ctx = p5c_world.context(readiness=counting)
    code, out = _run(p5c_world, ctx=ctx)
    assert code == 0, out
    # every pre-claim check ran again right before the authorisation record AND once more inside the guard
    assert sequence == [0, 0, 1]
    names = [f"holdout_{k}_{K.FREEZE_VERSION}.json" for k in ("gates", "HA", "HB", "summary")]
    assert all((p5c_world.out_dir / n).exists() for n in names) and not (p5c_world.out_dir / "deficiency_record.json").exists()
    statuses = _statuses(p5c_world)
    assert statuses[-3:] == ["HOLDOUT_AUTHORISATION", "HOLDOUT_OPENING_RESERVED", "HOLDOUT_RESULT_RECORDED"]
    assert statuses.count("HOLDOUT_AUTHORISATION") == 1
    recorded = _rows(p5c_world)[-1]["config"]
    assert recorded["state"] == RN.COMPLETE and set(recorded["output_sha256"]) == set(names)
    for n in names:
        assert hashlib.sha256((p5c_world.out_dir / n).read_bytes()).hexdigest() == recorded["output_sha256"][n]
    summary = json.loads((p5c_world.out_dir / names[3]).read_text("utf-8"))
    assert summary["evidence_label"] == "HOLDOUT_CONFIRMATORY_RESULT" and summary["attempt_state"] == RN.COMPLETE
    gates = json.loads((p5c_world.out_dir / names[0]).read_text("utf-8"))
    assert gates["order"] == ["locked_label_identity", "bar_identity", "bar_coverage", "value_gate", "tail_gate"]
    assert gates["locked_label_identity"]["ok"] and gates["bar_identity"]["symbols_verified"] == len(SYMS)
    # the evaluator saw only authorised-window labels (the integrity read returns a digest only)
    assert stubs.ha_calls == stubs.hb_calls == 1 and stubs.max_day_seen == LAST
    auth = _rows(p5c_world)[-3]["config"]
    assert auth["run_nonce"] == NONCE and auth["process_id"] == os.getpid()
    assert auth["token_sha256"] == hashlib.sha256(TOKEN.encode()).hexdigest()
    assert "typed local acknowledgement" in auth["confirmation"] and auth["accepted_risk_text"]
    # the token is never printed, stored or logged
    assert TOKEN.encode() not in _all_bytes(p5c_world) and TOKEN not in out
    assert b"\r" not in _all_bytes(p5c_world) and b"\r" not in p5c_world.claim.read_bytes()


def test_the_access_log_records_the_integrity_reads_under_their_own_roles(p5c_world: World,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    _fix_secrets(monkeypatch)
    _stub_math(monkeypatch)
    assert _run(p5c_world)[0] == 0
    paths = json.loads((p5c_world.out_dir / f"holdout_summary_{K.FREEZE_VERSION}.json").read_text("utf-8"))["access"]
    assert paths["protected_value_reads"] > 0 and any("labels_v1_holdout_locked" in p for p in paths["paths"])


# --------------------------------------------------------------------------- claim-phase failures
def test_authorisation_write_failure_is_pre_claim_and_leaves_the_holdout_intact(p5c_world: World,
                                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    _fix_secrets(monkeypatch)
    _stub_math(monkeypatch)
    real = G.append_durable

    def failing(entry: dict[str, Any], registry: Path) -> None:
        if entry.get("status") == "HOLDOUT_AUTHORISATION":
            raise OSError("synthetic registry failure")
        real(entry, registry)
    with monkeypatch.context() as mp:
        mp.setattr(G, "append_durable", failing)
        code, out = _run(p5c_world)
    assert code == LAUNCHER.EXIT_AUTH_WRITE and "AUTHORISATION_WRITE_FAILED" in out
    assert not p5c_world.claim.exists() and "HOLDOUT_AUTHORISATION" not in _statuses(p5c_world)
    assert _run(p5c_world)[0] == 0                                       # nothing was consumed: a clean run succeeds


def test_failure_between_authorisation_and_claim_is_reported_and_blocks_a_second_authorisation(
        p5c_world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _fix_secrets(monkeypatch)
    stubs = _stub_math(monkeypatch)
    real_open = G.os.open

    def deny(path: Any, flags: int, *a: Any, **k: Any) -> int:
        if Path(path) == p5c_world.claim:
            raise PermissionError(13, "synthetic denied")
        return real_open(path, flags, *a, **k)
    with monkeypatch.context() as mp:
        mp.setattr(G.os, "open", deny)
        code, out = _run(p5c_world)
    assert code == LAUNCHER.EXIT_AUTH_NO_CLAIM and "AUTHORISED_NO_CLAIM" in out
    assert "reopening needs a new approved freeze" in out
    assert _statuses(p5c_world).count("HOLDOUT_AUTHORISATION") == 1 and not p5c_world.claim.exists()
    code2, out2 = _run(p5c_world)                                        # no silent second authorisation
    assert code2 == LAUNCHER.EXIT_PRE and "1 HOLDOUT_AUTHORISATION" in out2
    assert _statuses(p5c_world).count("HOLDOUT_AUTHORISATION") == 1 and stubs.ha_calls == 0


def test_registry_append_failure_after_the_claim_consumes_it_and_writes_a_deficiency_record(
        p5c_world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _fix_secrets(monkeypatch)
    stubs = _stub_math(monkeypatch)
    real = G.append_durable

    def failing(entry: dict[str, Any], registry: Path) -> None:
        if entry.get("status") == "HOLDOUT_OPENING_RESERVED":
            raise OSError("synthetic registry failure after the claim")
        real(entry, registry)
    with monkeypatch.context() as mp:
        mp.setattr(G, "append_durable", failing)
        code, out = _run(p5c_world)
    assert code == LAUNCHER.EXIT_CLAIM_FAILED and "CLAIM_CONSUMED_BEFORE_ANY_READ" in out
    assert p5c_world.claim.exists() and stubs.ha_calls == 0               # no protected read happened
    rec = json.loads((p5c_world.out_dir / "deficiency_record.json").read_text("utf-8"))
    assert rec["stage"] == "claim" and rec["error"]["exception_class"] == "ClaimConsumed" and rec["retry"].startswith("NEVER")
    assert "HOLDOUT_DEFICIENCY" in _statuses(p5c_world)
    code2, _ = _run(p5c_world)
    assert code2 == LAUNCHER.EXIT_PRE and stubs.ha_calls == 0             # never reopened


# ------------------------------------------------------------------------- evaluation-stage failures
def _assert_final(world: World, *, state: str, stage: str, outputs: set[str]) -> dict[str, Any]:
    rec = json.loads((world.out_dir / "deficiency_record.json").read_text("utf-8"))
    assert rec["state"] == state and rec["stage"] == stage
    assert set(rec["persisted_outputs"]) == outputs
    for name, digest in rec["persisted_outputs"].items():                 # saved files are preserved byte for byte
        assert hashlib.sha256((world.out_dir / name).read_bytes()).hexdigest() == digest
    assert world.claim.exists() and "HOLDOUT_DEFICIENCY" in _statuses(world)
    assert "HOLDOUT_RESULT_RECORDED" not in _statuses(world)
    return rec


def test_h_b_failure_after_h_a_was_saved_is_labelled_incomplete(p5c_world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _fix_secrets(monkeypatch)
    stubs = _stub_math(monkeypatch, hb_exc=E.IntegrityError("synthetic H_B failure"))
    code, out = _run(p5c_world)
    v = K.FREEZE_VERSION
    assert code == LAUNCHER.EXIT_POST and "INCOMPLETE_POST_CLAIM" in out
    _assert_final(p5c_world, state=RN.INCOMPLETE, stage="H_B", outputs={f"holdout_gates_{v}.json", f"holdout_HA_{v}.json"})
    assert not (p5c_world.out_dir / f"holdout_HB_{v}.json").exists() and not (p5c_world.out_dir / f"holdout_summary_{v}.json").exists()
    code2, _ = _run(p5c_world)
    assert code2 == LAUNCHER.EXIT_PRE and stubs.ha_calls == 1 and stubs.hb_calls == 1   # no retry


def test_keyboard_interrupt_follows_the_same_record_path(p5c_world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _fix_secrets(monkeypatch)
    _stub_math(monkeypatch, hb_exc=KeyboardInterrupt())
    code, out = _run(p5c_world)
    assert code == LAUNCHER.EXIT_INTERRUPT
    rec = _assert_final(p5c_world, state=RN.INCOMPLETE, stage="H_B",
                        outputs={f"holdout_gates_{K.FREEZE_VERSION}.json", f"holdout_HA_{K.FREEZE_VERSION}.json"})
    assert rec["interrupted"] is True and "redacted" in rec["error"]["message"]


def test_h_a_failure_leaves_no_hypothesis_file_and_is_a_deficiency(p5c_world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _fix_secrets(monkeypatch)
    stubs = _stub_math(monkeypatch, ha_exc=ValueError("array([0.123, 0.456]) is a protected value"))
    code, out = _run(p5c_world)
    assert code == LAUNCHER.EXIT_POST
    rec = _assert_final(p5c_world, state=RN.DEFICIENCY, stage="H_A", outputs={f"holdout_gates_{K.FREEZE_VERSION}.json"})
    assert "0.123" not in json.dumps(rec) and "0.123" not in out         # unknown exception text is redacted
    assert stubs.hb_calls == 0


def test_registry_failure_after_all_results_preserves_them_and_a_local_record(p5c_world: World,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    _fix_secrets(monkeypatch)
    _stub_math(monkeypatch)

    def failing(entry: dict[str, Any], registry: Path) -> None:
        raise OSError("synthetic registry failure")
    monkeypatch.setattr(RN, "append_durable", failing)                   # the runner's appends fail; the guard's work
    code, out = _run(p5c_world)
    v = K.FREEZE_VERSION
    assert code == LAUNCHER.EXIT_POST and RN.REGISTRY_FAILED in out
    rec = _assert_final_no_registry(p5c_world, outputs={f"holdout_{k}_{v}.json" for k in ("gates", "HA", "HB", "summary")})
    assert rec["state"] == RN.REGISTRY_FAILED and (p5c_world.out_dir / "deficiency_registry_append_failed.json").exists()


def _assert_final_no_registry(world: World, *, outputs: set[str]) -> dict[str, Any]:
    rec = json.loads((world.out_dir / "deficiency_record.json").read_text("utf-8"))
    assert set(rec["persisted_outputs"]) == outputs and world.claim.exists()
    for name, digest in rec["persisted_outputs"].items():
        assert hashlib.sha256((world.out_dir / name).read_bytes()).hexdigest() == digest
    assert "HOLDOUT_RESULT_RECORDED" not in _statuses(world) and "HOLDOUT_DEFICIENCY" not in _statuses(world)
    return rec


def test_outputs_are_never_overwritten(tmp_path: Path) -> None:
    target = tmp_path / "x.json"
    digest = RN.write_new_atomic(target, b'{"a": 1}\n')
    assert digest == hashlib.sha256(b'{"a": 1}\n').hexdigest()
    with pytest.raises(FileExistsError):
        RN.write_new_atomic(target, b"other")
    assert target.read_bytes() == b'{"a": 1}\n' and not list(tmp_path.glob("*.tmp"))


# --------------------------------------------------------------------------------------- the gates
def _fails_at(world: World, monkeypatch: pytest.MonkeyPatch, stage: str) -> dict[str, Any]:
    _fix_secrets(monkeypatch)
    stubs = _stub_math(monkeypatch)
    code, out = _run(world)
    assert code == LAUNCHER.EXIT_POST and "DEFICIENCY_POST_CLAIM" in out, out
    rec = _assert_final(world, state=RN.DEFICIENCY, stage="gates", outputs=set())
    assert rec["gate_failure"]["stage"] == stage and stubs.ha_calls == 0 and stubs.hb_calls == 0
    assert not list(world.out_dir.glob("holdout_H*")) and not list(world.out_dir.glob("holdout_summary*"))
    return rec


def test_locked_label_identity_mismatch_is_a_deficiency(p5c_world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    cols = label_columns(default_label_rows())
    cols["r"][3] += 1.0                                                   # one value differs from the registered table
    pq.write_table(pa.table(cols), p5c_world.locked)
    rec = _fails_at(p5c_world, monkeypatch, "locked_label_identity")
    report = rec["gate_failure"]["report"]
    assert report["expected_table_hash"] != report["computed_table_hash"]
    assert "r" not in {k for k in report} and len(json.dumps(report)) < 600     # digests only: no value, no count


def test_bar_content_mismatch_is_a_deficiency_even_in_the_outcome_tail_month(p5c_world: World,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    registered = dict(p5c_world.symbol_hashes)
    other = bar_rows("ETHUSDT", (FIRST - 261) * 24, (LAST + 1) * 24 + 47, seed=1)       # same shape, other values
    p5c_world.write_symbol("ETHUSDT", other)
    p5c_world.symbol_hashes["ETHUSDT"] = registered["ETHUSDT"]            # the registered hash is the original
    p5c_world.rewrite_hourly_manifest()
    p5c_world.write_manifest()
    rec = _fails_at(p5c_world, monkeypatch, "bar_identity")
    assert rec["gate_failure"]["report"]["mismatched"] == ["ETHUSDT"]


def test_a_tampered_october_partition_is_detected_by_the_symbol_hash(p5c_world: World,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    path = p5c_world.layout.dataset_dir("candles_1h_v4") / "symbol=BTCUSDT" / "year=2026" / "month=10" / "part.parquet"
    table = pq.read_table(path)
    tampered = table.set_column(table.schema.get_field_index("close"), "close",
                                pa.array(np.asarray(table.column("close").to_numpy()) + 1.0))
    pq.write_table(tampered, path)
    _fails_at(p5c_world, monkeypatch, "bar_identity")


def test_unregistered_symbol_with_partitions_is_unverifiable_and_fatal(p5c_world: World,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    del p5c_world.symbol_hashes["AAAUSDT"]
    p5c_world.rewrite_hourly_manifest()
    p5c_world.write_manifest()
    rec = _fails_at(p5c_world, monkeypatch, "bar_identity")
    assert rec["gate_failure"]["report"]["unregistered_with_partitions"] == ["AAAUSDT"]


def test_eth_without_an_as_of_mark_on_the_first_decision_day_fails_coverage(p5c_world: World,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    p5c_world.write_symbol("ETHUSDT", bar_rows("ETHUSDT", FIRST * 24, (LAST + 1) * 24 + 47))   # starts at the window
    p5c_world.write_manifest()
    rec = _fails_at(p5c_world, monkeypatch, "bar_coverage")
    assert any("ETHUSDT: no as-of mark" in d for d in rec["gate_failure"]["report"]["deficiencies"])


def test_eth_needs_only_the_10_day_preload_not_260_days(p5c_world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    p5c_world.write_symbol("ETHUSDT", bar_rows("ETHUSDT", (FIRST - 12) * 24, (LAST + 1) * 24 + 47))
    p5c_world.write_manifest()
    _fix_secrets(monkeypatch)
    _stub_math(monkeypatch)
    code, out = _run(p5c_world)
    assert code == 0, out


def test_immature_rows_and_a_missing_btc_day_fail_the_value_gate(p5c_world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    p5c_world.write_labels(label_columns(default_label_rows(), censor=lambda d, s, h: 3 if s == "AAAUSDT" and h == 14 else 0))
    p5c_world.write_manifest()
    rec = _fails_at(p5c_world, monkeypatch, "value_gate")
    assert rec["gate_failure"]["report"]["immature_eligible_rows"] > 0


def test_missing_btc_decision_day_fails_the_value_gate(p5c_world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [r for r in default_label_rows() if not (r[1] == "BTCUSDT" and r[0] == FIRST + 40 and r[2] == 14)]
    p5c_world.write_labels(label_columns(rows))
    p5c_world.write_manifest()
    rec = _fails_at(p5c_world, monkeypatch, "value_gate")
    assert rec["gate_failure"]["report"]["missing_btc_days"] == [FIRST + 40]


def test_stranded_final_mark_fails_the_h_b_tail_gate(p5c_world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    last_bar, cap = (LAST + 1) * 24 - 1 - 30, (LAST + 1) * 24
    # the loaded series ends 30 h before the final mark; October bars still exist (and are never loaded)
    p5c_world.write_symbol("BTCUSDT", bar_rows("BTCUSDT", (FIRST - 261) * 24, cap + 47,
                                               skip=lambda slot: last_bar < slot < cap))
    p5c_world.write_manifest()
    rec = _fails_at(p5c_world, monkeypatch, "tail_gate")
    assert rec["gate_failure"]["report"]["symbols"]["BTCUSDT"]["stranded"] is True


def test_the_gate_order_is_identity_before_coverage_before_value_before_tail(p5c_world: World,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    cols = label_columns(default_label_rows(), censor=lambda d, s, h: 3 if h == 14 else 0)   # value gate would fail
    cols["r"][0] += 1.0
    p5c_world.write_labels(label_columns(default_label_rows(), censor=lambda d, s, h: 3 if h == 14 else 0))
    pq.write_table(pa.table(cols), p5c_world.locked)                      # ... and identity fails first
    p5c_world.write_symbol("ETHUSDT", bar_rows("ETHUSDT", FIRST * 24, (LAST + 1) * 24 + 47))
    p5c_world.write_manifest()
    _fails_at(p5c_world, monkeypatch, "locked_label_identity")


def test_legitimate_gaps_stale_marks_and_a_short_btc_lookback_are_not_fatal(p5c_world: World,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    gap = range((FIRST + 60) * 24, (FIRST + 63) * 24)                      # a 3-day interior outage
    rows = bar_rows("BTCUSDT", (FIRST - 100) * 24, (LAST + 1) * 24 + 47, skip=lambda s: s in gap)   # 100 d lookback only
    p5c_world.write_symbol("BTCUSDT", rows)
    p5c_world.write_manifest()
    _fix_secrets(monkeypatch)
    _stub_math(monkeypatch)
    code, out = _run(p5c_world)
    assert code == 0, out
    gates = json.loads((p5c_world.out_dir / f"holdout_gates_{K.FREEZE_VERSION}.json").read_text("utf-8"))
    btc = gates["bar_coverage"]["symbols"]["BTCUSDT"]
    assert btc["missing_hour_slots_informational"] == 160 * 24 + 72        # the absent lookback plus the 72-hour outage
    assert btc["stale_mark_days_informational"] == 3
    assert btc["first_bar_offset_hours_informational"] == 160 * 24 and btc["ma200_available_on_first_day_informational"] is False
    assert gates["bar_coverage"]["ok"] is True


def test_h_b_never_loads_a_bar_at_or_after_the_october_cap(p5c_world: World) -> None:
    claim = G.OpeningClaim("c", "m", "s", "2026-11-08T00:00:00Z")
    access = DataAccess(Mode.HOLDOUT, claim=claim, layout=p5c_world.layout, labels_locked=p5c_world.locked)
    cap = K.slot_of(K.CAP_HB_MARKET)
    with pytest.raises(AccessDenied):
        access.load_market_series("BTCUSDT", "HB_MARKET", 0, cap)
    series = access.load_market_series("BTCUSDT", "HB_MARKET", (FIRST - 260) * 24, cap - 1)
    assert series is not None and int(series.hours.max()) == cap - 1       # the 2026-10 partition exists but is not loaded


# ------------------------------------------------------------- locked-table hash reproduction (P4a)
def test_locked_table_hash_is_reproduced_with_the_original_p4a_function_on_artificial_data(p5c_world: World) -> None:
    from src.research.targets import labels as L
    assert "table_hash(hold)" in inspect.getsource(L.build_labels)       # the function P4a used for the locked file
    cols = label_columns(default_label_rows())
    expected = L.table_hash(cols)                                          # computed on in-memory arrays, as P4a did
    claim = G.OpeningClaim("c", "m", "s", "2026-11-08T00:00:00Z")
    access = DataAccess(Mode.HOLDOUT, claim=claim, layout=p5c_world.layout, labels_locked=p5c_world.locked)
    got = access.integrity_labels_hash()
    assert isinstance(got, str) and got == expected                       # after a Parquet round trip, whole file
    assert hashlib.sha256(p5c_world.locked.read_bytes()).hexdigest() != expected    # NOT a byte-level SHA-256


def test_integrity_readers_exist_only_after_a_claim_in_holdout_mode(p5c_world: World) -> None:
    for mode, claim in ((Mode.REHEARSAL, None),):
        access = DataAccess(mode, claim=claim, layout=p5c_world.layout, labels_locked=p5c_world.locked)
        with pytest.raises(AccessDenied):
            access.integrity_labels_hash()
        with pytest.raises(AccessDenied):
            access.integrity_symbol_hash("BTCUSDT")


# ------------------------------------------------------------------------- overrides / no token paths
@pytest.mark.parametrize("argv", [["--token", "x"], ["--dry-run", "--claim-path", "x"], ["--registry", "x"],
                                  ["--environment-check", "none"], ["--no-readiness"], ["--manifest", "x"]])
def test_the_launcher_accepts_no_option_other_than_dry_run(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        LAUNCHER.main(argv)
    assert exc.value.code == 2


def test_no_token_on_argv_environment_or_prompt(monkeypatch: pytest.MonkeyPatch, p5c_world: World) -> None:
    monkeypatch.setenv("HOLDOUT_TOKEN", "f" * 64)
    for rel in ("guard", "open_holdout", "opening", "runner", "preclaim", "integrity", "access"):
        text = (REPO / f"src/research/p5c/{rel}.py").read_text("utf-8")
        assert not re.search(r"os\.environ|getenv|sys\.argv", text), rel
    prompts: list[str] = []
    _fix_secrets(monkeypatch)
    _stub_math(monkeypatch)
    out = io.StringIO()
    TA.run_launcher(p5c_world.context(), dry_run=False, input_fn=lambda p: prompts.append(p) or PHRASE, out=out)
    assert len(prompts) == 1 and TOKEN not in prompts[0] and "f" * 64 not in _created_bytes(p5c_world).decode("utf-8")
    assert list(inspect.signature(LAUNCHER.execute).parameters) == ["ctx", "dry_run", "input_fn", "out"]


def test_the_launcher_and_production_modules_cannot_reach_the_test_only_api() -> None:
    for rel in ("guard", "open_holdout", "opening", "runner", "preclaim", "integrity", "access", "context"):
        tree = ast.parse((REPO / f"src/research/p5c/{rel}.py").read_text("utf-8"))
        for node in ast.walk(tree):
            names = ([node.module or ""] + [a.name for a in node.names]) if isinstance(node, ast.ImportFrom) else \
                [a.name for a in node.names] if isinstance(node, ast.Import) else []
            assert not any("testing_api" in n for n in names), rel


def test_only_the_guard_creates_the_claim_and_only_the_launcher_authorises() -> None:
    claim_writers, auth_writers = [], []
    for p in (REPO / "src").rglob("*.py"):
        text = p.read_text("utf-8")
        if re.search(r"os\.open\([^)]*claim_path[^)]*O_EXCL", text):
            claim_writers.append(p.name)
        if '"HOLDOUT_AUTHORISATION"' in text and "append_durable" in text:
            auth_writers.append(p.name)
    assert claim_writers == ["guard.py"] and auth_writers == ["guard.py"]
    assert "append_authorisation" in inspect.getsource(LAUNCHER) and "open_core" in inspect.getsource(LAUNCHER)


def test_readiness_names_and_result_filenames_follow_the_freeze_version() -> None:
    assert all(K.FREEZE_VERSION in n or n == "deficiency_record.json" for n in PC.RESULT_NAMES)
    checks = {c for c in PC.run_checks.__code__.co_consts if isinstance(c, str)}
    assert {"frozen_models_policy_and_inputs_dry_load", "protected_inputs_exist_by_name_only",
            "output_directory_writable_and_clean", "claim_location_writable", "registry_appendable",
            "calendar_caps_and_configuration"} <= checks


def test_the_real_h_a_and_h_b_mathematics_run_end_to_end_through_the_launcher_on_synthetic_data(
        p5c_world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing stubbed: real gates, real frozen model, real features, real simulator and bootstrap."""
    _fix_secrets(monkeypatch)
    code, out = _run(p5c_world)
    assert code == 0 and f"STATE: {RN.COMPLETE}" in out, out
    v = K.FREEZE_VERSION
    ha = json.loads((p5c_world.out_dir / f"holdout_HA_{v}.json").read_text("utf-8"))
    hb = json.loads((p5c_world.out_dir / f"holdout_HB_{v}.json").read_text("utf-8"))
    assert ha["hypothesis"] == "H_A" and ha["decision"] in ("REJECT_NULL", "DO_NOT_REJECT")
    assert hb["hypothesis"] == "H_B" and hb["calendar"]["monday_decisions"] == len(HB.mondays(FIRST, LAST)) == 31
    assert ha["evidence_label"] == hb["evidence_label"] == "HOLDOUT_CONFIRMATORY_RESULT"
    assert ha["window"] == hb["window"] == {"start": "2026-03-01", "end": "2026-09-30"}
    assert ha["bootstrap"]["seed"] == 20274201 and hb["b13"]["n_days"] > 200
    assert _statuses(p5c_world)[-1] == "HOLDOUT_RESULT_RECORDED" and p5c_world.claim.exists()
