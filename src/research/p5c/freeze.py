"""Evaluation spec, immutable model manifest and the import-closure hash coverage (H3 freeze)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from ..features import features_v1 as FV
from ..p5b import protocol as P
from . import constants as K

ROOT_PKG = Path("src/research")
ENTRY_DIR = ROOT_PKG / "p5c"
VERSION = "v1"


def import_closure(entries: list[Path]) -> list[str]:
    """Every ``src/research`` module file statically imported (transitively) from ``entries``."""
    seen: set[Path] = set()
    stack = list(entries)

    def add_module(parts: list[str]) -> None:
        base = Path(*parts)
        for cand in (base.with_suffix(".py"), base / "__init__.py"):
            if cand.exists():
                stack.append(cand)
        # package ancestors execute their __init__ as well
        for i in range(2, len(parts)):
            init = Path(*parts[:i]) / "__init__.py"
            if init.exists():
                stack.append(init)

    while stack:
        path = stack.pop()
        if path in seen or not path.exists():
            continue
        seen.add(path)
        tree = ast.parse(path.read_text("utf-8"))
        pkg = list(path.parent.parts)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    base = pkg[:len(pkg) - (node.level - 1)]
                    mod = base + (node.module.split(".") if node.module else [])
                elif node.module and node.module.startswith("src.research"):
                    mod = node.module.split(".")
                else:
                    continue
                add_module(mod)
                for alias in node.names:
                    add_module(mod + [alias.name])
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("src.research"):
                        add_module(alias.name.split("."))
    return sorted(str(p).replace("\\", "/") for p in seen)


def entry_modules() -> list[Path]:
    return sorted(p for p in ENTRY_DIR.glob("*.py"))


def build_spec() -> dict[str, Any]:
    meta = json.loads(K.META_H14.read_text("utf-8"))
    b3 = json.loads(K.B3_H14.read_text("utf-8"))
    cov = str(K.HA["coverage"])
    return {
        "version": "p5c_holdout_evaluation_spec_v1",
        "windows": {"holdout": {"start": K.HOLDOUT_START.isoformat(), "end": K.HOLDOUT_END.isoformat()},
                    "rehearsal_stand_in": {"start": K.REHEARSAL_START.isoformat(),
                                           "end": K.REHEARSAL_END.isoformat(),
                                           "label": "REHEARSAL_NOT_EVIDENCE"}},
        "hypotheses": {
            "H_A": {"candidate": K.HA["candidate"], "model": str(K.MODEL_H14).replace("\\", "/"),
                    "comparator": "in-house B3 h14", "alpha_one_sided": 0.025,
                    "statistic": "p_joint = max(p_controlled, p_natural)", "reject_when": "p_joint < 0.025",
                    "non_rejection_wording": "insufficient evidence of superiority; not equivalence"},
            "H_B": {"candidate": "TB1", "policy": str(K.TB1_POLICY).replace("\\", "/"),
                    "comparator": "BTC-TREND (P4b BtcSwitch)", "alpha_one_sided": 0.025,
                    "statistic": "B13 = mean(daily paired net log-return difference) * 365",
                    "success": "p_one_sided < 0.025 AND observed TB1 max drawdown <= BTC-TREND max drawdown",
                    "drawdown_condition": "observed gate recorded separately; not a non-inferiority test",
                    "known_low_power": "accepted before opening (TB1 ~ BTC-TREND in development)"},
            "familywise": "no alpha transfer; neither hypothesis is dropped"},
        "ha": {
            "decision_dates": "every UTC day 2026-03-01..2026-09-30 inclusive (214 days) with eligible "
                              "labelled rows; missing dates are never inserted (D4)",
            "population": "evaluation.run.rows_for(labels, h=14, N=100, class_primary): reason==0, "
                          "censor==0, finite r, class>=0; quality==0 rows form the estimand",
            "label_maturity": {
                "function": "targets.labels.endpoint_arrays / history.valuation.endpoint_slots_v2",
                "endpoint_slot": "24*(D+14)-1 (close of the last canonical bar known at t+14)",
                "last_permitted_outcome_bar_open": "2026-10-13T23:00:00Z",
                "outcome_tail_exclusive_bar_open": "2026-10-14T00:00:00Z",
                "censoring": "registered label_spec_v1 codes; censored rows never reach metrics",
                "post_september_values": "outcomes only; never features/scores/decisions/eligibility/fitting",
                "insufficient_coverage": "fail closed after the claim; never shorten the window or change the test"},
            "features": {"builder": "p5c.features.build_features (features_v1 formulas, explicit cap)",
                         "cap_bar_open_exclusive": "2026-10-01T00:00:00Z",
                         "feature_order": list(FV.NAMES),
                         "feature_definition_sha256": meta["feature_definition_sha256"]},
            "scores": {"candidate": "softmax(raw_score(best_iteration)/temperature)[UP]",
                       "temperature": meta["temperature"], "best_iteration": meta["best_iteration"],
                       "b3": "B3Model.predict_calibrated(r28, r90, z28)[UP]"},
            "thresholds": {"coverage": K.HA["coverage"], "candidate": meta["coverage_thresholds"][cov],
                           "b3": b3["coverage_thresholds"][cov],
                           "equality": "score >= threshold selects (p5a_evaluate._meets_threshold)",
                           "source": "frozen model metadata; never recomputed"},
            "episode": {"anchor": "2026-03-01", "rule": "(day - 20513) % 14 == 0", "episodes": 16,
                        "last_episode_date": "2026-09-27",
                        "grid": "np.unique(day) of the full scored panel BEFORE the episode mask"},
            "controlled": "p5a_evaluate.paired_controlled(candidate_specific=False): k per date = B3 "
                          "natural selected count on paired rows; both pick top-k on the same rows",
            "natural": "p5a_evaluate.natural_comparison: own thresholds; missing score = abstention; "
                       "realised coverage reported, never forced to 10%",
            "bootstrap": {"implementation": "evaluation.metrics.block_weights via p5a_bootstrap.reference_weights",
                          "block_positions": 28, "replicates": 1000,
                          "seed": 20260101 + 1000 * 14 + 100, "seed_rule": "SEED + 1000*horizon + N"},
            "inference": "p5a_stats.component_p: z=lift/bootstrap_SE, p=norm.sf(z), zero/non-finite SE -> p=1",
            "tie_rules": {
                "controlled_topk": "evaluation.compare.topk_mask (np.lexsort((0, -score)) is stable); "
                                   "ties resolved by input row order; rows are ordered (day, symbol) "
                                   "codepoint ascending, the historical order",
                "natural_threshold": "p5a_evaluate._meets_threshold (equality selects)",
                "no_new_tolerance_or_secondary_key": True}},
        "hb": {
            "initial_capital_usdt": 2000, "long_only_spot_zero_yield_cash": True,
            "first_day": "2026-03-01", "first_decision": "2026-03-02 (Monday)",
            "last_monday_decision": "2026-09-28", "last_day": "2026-09-30",
            "final_mark_asof": K.FINAL_MARK_ASOF,
            "bar_open_cap_exclusive": "2026-10-01T00:00:00Z",
            "execution": "next hourly bar open after the D 00:15 decision; sells before buys",
            "marking": "daily as-of D 00:15; STALE, unavailable-market, partial-fill and gap rules unchanged",
            "simulator": "portfolio_sim_v1.2 (unchanged); costs: Config() P4b primary "
                         "(kraken_entry taker 0.80%, 15 bp slippage, 1% volume caps, 24 h entry expiry)",
            "config_note": "HoldoutConfig drops only the frozen 'window may not reach the holdout' check",
            "equity_series": "SimResult.equity['b'] (identical for BTC/ETH-only runs)",
            "bootstrap": {"block_days": 14, "replicates": 1000, "seed": 20260303,
                          "implementation": "p5b.stats.paired_b13 over the contiguous daily equity axis"},
            "p_value": "norm.sf(B13 / bootstrap_SE_annualised); SE <= 1e-12 -> p = 1",
            "drawdown_tolerance": 1e-12,
            "tb1": {"policy_file": str(K.TB1_POLICY).replace("\\", "/"),
                    "REL": "NOT_USED_BY_SELECTED_CANDIDATE", "tau": "NOT_USED_BY_SELECTED_CANDIDATE"}},
        "read_caps": {"HA_FEATURES": "bar open < 2026-10-01T00:00Z", "HB_MARKET": "bar open < 2026-10-01T00:00Z",
                      "HA_OUTCOME": "labels only; endpoint bar open < 2026-10-14T00:00Z; October partitions "
                                    "are never opened by the engine"},
        "opening_guard": {"preconditions": [
            "final manifest exists and parses", "all file hashes and environment contracts match",
            "manifest created before the attempt", "registry has no earlier opening record",
            "no durable claim file", "valid HOLDOUT_AUTHORISATION record", "token hash matches",
            "requested dates equal windows.holdout", "metadata readiness gate"],
            "claim": "exclusive O_EXCL claim file + fsync'd registry reservation before the first protected read",
            "interrupted_attempt": "stays potentially opened; never retried automatically",
            "post_claim_value_gate": ["all 214 decision days present for BTCUSDT in the h14 labels",
                                      "no eligible row censored IMMATURE",
                                      "locked-file table_hash equals artifacts/p4a/holdout_protocol_v1.json",
                                      "BTCUSDT/ETHUSDT bars cover first_day-260d .. 2026-09-30 23:00 under the STALE rules"],
            "on_deficiency": "write deficiency record, no result, no retry without a new decision"},
        "outputs": ["H_A result", "H_B result", "overall summary"],
        "evidence_labels": {"REHEARSAL": "REHEARSAL_NOT_EVIDENCE", "HOLDOUT": "HOLDOUT_CONFIRMATORY_RESULT"},
    }


def spec_bytes() -> bytes:
    return P.canonical_bytes(build_spec())


def build_manifest(spec_sha: str, supersedes: dict[str, Any] | None = None) -> dict[str, Any]:
    files: dict[str, dict[str, str]] = {}

    def add(path: str | Path, role: str) -> None:
        key = str(path).replace("\\", "/")
        files[key] = {"sha256": P.sha256_file(Path(key)), "role": role}

    a5, b5 = K.ART5A_FINAL, K.ART5B_FINAL
    for name, role in (("selected_lgb_l15_m1000_l20_raw_h14.txt", "p5a_h14_lightgbm_model"),
                       ("selected_lgb_l15_m1000_l20_raw_h14.json", "p5a_h14_model_metadata_thresholds"),
                       ("b3_inhouse_h14.json", "b3_h14_model_thresholds"),
                       ("final_models_manifest_v1.json", "p5a_final_models_manifest")):
        add(a5 / name, role)
    add(b5 / "trading_policy_final.json", "tb1_final_policy")
    add(b5 / "final_models_manifest_v1.json", "p5b_final_models_manifest")
    for name in ("track_a_protocol_v1", "track_b_protocol_v1", "holdout_final_protocol_v1"):
        add(f"artifacts/p5/{name}.json", "frozen_protocol")
    for p, role in (("artifacts/p5a/bootstrap_axis_clarification_v1.json", "p5a_clarification"),
                    ("artifacts/p5a/protocol_amendment_v1.json", "p5a_amendment"),
                    ("artifacts/p5b/protocol_clarification_v1.json", "p5b_clarification"),
                    ("artifacts/p5b/protocol_clarification_v2.json", "p5b_clarification"),
                    (K.AMENDMENT_PATH, "p5c_prospective_clarifications"),
                    (K.CORRECTION_PATH, "p5c_value_gate_correction"),
                    (K.SPEC_AMENDMENT_PATH, "p5c_spec_amendment"),
                    (K.SPEC_PATH, "holdout_evaluation_spec"),
                    ("artifacts/p4a/holdout_protocol_v1.json", "locked_file_identity_record"),
                    ("data/research/features/features_v1_manifest.json", "feature_definition_manifest"),
                    ("data/research/features/features_v1.parquet", "development_features"),
                    ("data/research/labels/labels_v1.parquet", "development_labels"),
                    ("data/research/manifests/content/dataset_candles_1h_v4.json", "hourly_dataset_manifest"),
                    ("requirements-research.lock.txt", "dependency_lock")):
        add(p, role)
    add("src/__init__.py", "source")
    for mod in import_closure(entry_modules()):
        add(mod, "source")
    a5m = json.loads((a5 / "final_models_manifest_v1.json").read_text("utf-8"))
    b5m = json.loads((b5 / "final_models_manifest_v1.json").read_text("utf-8"))
    meta = json.loads(K.META_H14.read_text("utf-8"))
    return {
        "version": f"p5c_holdout_model_manifest_{K.FREEZE_VERSION}", "created_utc": P.utc_now(),
        "spec_sha256": spec_sha, "files": dict(sorted(files.items())),
        "environment": P.verify_locked_environment(),
        "frozen_models": {"track_a": {"candidate": K.HA["candidate"], "h14_model": str(K.MODEL_H14).replace("\\", "/"),
                                      "coverage_thresholds": meta["coverage_thresholds"],
                                      "feature_definition_sha256": meta["feature_definition_sha256"]},
                          "track_b": {"candidate": "TB1", "REL": "NOT_USED_BY_SELECTED_CANDIDATE",
                                      "tau": "NOT_USED_BY_SELECTED_CANDIDATE"}},
        "training_windows": {"track_a": a5m["training_windows"], "track_b": b5m["training_windows"]},
        "protected_inputs_not_hashed": {
            "labels_v1_holdout_locked.parquet": "after the claim, an integrity-only read (role HA_IDENTITY) reproduces "
                                                "P4a's table_hash over the whole file and compares it with "
                                                "artifacts/p4a/holdout_protocol_v1.json; only the digest is used",
            "candles_1h_v4 partitions": "after the claim, an integrity-only read (role BAR_IDENTITY) recomputes the "
                                        "registered per-symbol content hash of every consumed symbol (BTCUSDT, ETHUSDT "
                                        "and all symbols of the authorised h14 labels) against "
                                        "dataset_candles_1h_v4.json; symbols outside that set are not verified",
            "amendment": "artifacts/p5c/spec_amendment_v1.json records both exceptions and the coverage rule"},
        "excluded_from_hashing": ["this manifest (no self-hash)",
                                  "artifacts/p5/experiment_registry_v1.jsonl (append-only, changing)"],
        "supersedes": supersedes}


def write_spec() -> str:
    body = spec_bytes()
    K.SPEC_PATH.parent.mkdir(parents=True, exist_ok=True)
    K.SPEC_PATH.write_bytes(body)
    return P.sha256_bytes(body)


def write_manifest(spec_sha: str, supersedes: dict[str, Any] | None = None) -> str:
    if K.MANIFEST_PATH.exists():
        raise RuntimeError("this manifest version exists; create a new versioned manifest that supersedes it")
    body = P.canonical_bytes(build_manifest(spec_sha, supersedes))
    K.MANIFEST_PATH.write_bytes(body)
    return P.sha256_bytes(body)


def register_freeze(spec_sha: str, manifest_sha: str, version: str = K.FREEZE_VERSION,
                    supersedes: dict[str, Any] | None = None) -> None:
    """Registry entry holding the final spec and manifest hashes (the manifest never contains its own)."""
    P.append_registry({"run_id": f"p5c1-freeze-{version}", "status": "P5C_FREEZE_REGISTRATION", "track": "P5C",
                       "timestamp_utc": P.utc_now(), "git_sha": P.git_sha(),
                       "config": {"spec_path": str(K.SPEC_PATH).replace("\\", "/"), "spec_sha256": spec_sha,
                                  "manifest_path": str(K.MANIFEST_PATH).replace("\\", "/"),
                                  "manifest_sha256": manifest_sha, "version": version, "supersedes": supersedes}})


def freeze_main() -> dict[str, str]:
    """v3 freeze: the evaluation spec is preserved byte for byte; the v2 manifest is explicitly superseded."""
    spec_sha = P.sha256_file(K.SPEC_PATH)
    v2_sha = P.sha256_file(K.MANIFEST_V2_PATH)
    rows = P.registry_rows(K.REGISTRY)
    registered = [r["config"] for r in rows
                  if r.get("status") == "P5C_FREEZE_REGISTRATION" and r["config"].get("manifest_sha256") == v2_sha]
    if not registered or registered[-1]["spec_sha256"] != spec_sha:
        raise RuntimeError("the preserved spec or the v2 manifest differs from its registered hash")
    amendment_sha = P.sha256_file(K.SPEC_AMENDMENT_PATH)
    if not any(r.get("run_id") == "p5c1c-spec-amendment-v1" and r["config"]["sha256"] == amendment_sha for r in rows):
        raise RuntimeError("the specification amendment must be registered before manifest v3")
    supersedes = {"manifest_path": str(K.MANIFEST_V2_PATH).replace("\\", "/"), "manifest_sha256": v2_sha,
                  "reason": "P5C-1c: single user-run launcher, post-claim identity and coverage gates, durable "
                            "staged outputs (scientific specification unchanged)",
                  "amendment_sha256": amendment_sha}
    manifest_sha = write_manifest(spec_sha, supersedes)
    register_freeze(spec_sha, manifest_sha, K.FREEZE_VERSION, supersedes)
    P.append_registry({"run_id": "p5c1c-freeze-v2-superseded", "status": "P5C_FREEZE_SUPERSEDED", "track": "P5C",
                       "timestamp_utc": P.utc_now(), "git_sha": P.git_sha(),
                       "config": {"superseded_manifest_sha256": v2_sha, "superseded_by_manifest_sha256": manifest_sha,
                                  "spec_sha256_unchanged": spec_sha, "retained_artifact": supersedes["manifest_path"],
                                  "for_p5c2": "the v2 manifest must not be used"}})
    return {"spec_sha256": spec_sha, "manifest_sha256": manifest_sha, "superseded_manifest_sha256": v2_sha}


if __name__ == "__main__":
    print(json.dumps(freeze_main(), indent=2))
