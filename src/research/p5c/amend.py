"""Versioned specification amendment (P5C-1c): written and registered BEFORE manifest v3.

It records, prospectively and without any protected access, (1) the narrowly scoped after-claim
integrity-only reads, (2) the ETH lookback finding that supersedes the spec wording, (3) the coverage
rule, (4) the gate order and (5) the launcher, persistence and failure semantics. The evaluation spec
itself (``holdout_evaluation_spec_v1.json``) is NOT modified; its hash is preserved.
"""
from __future__ import annotations

from typing import Any

from ..p5b import protocol as P
from . import constants as K

RUN_ID = "p5c1c-spec-amendment-v1"

ACCEPTED_RISKS = (
    "1. The final h14 model is coarse (best_iteration=1, three class trees): the rehearsal showed a median of "
    "4 distinct candidate scores per date over about 100 rows, and about 87% of controlled picks are decided by "
    "the deterministic alphabetical-symbol tie rule. This is unchanged and was accepted before opening.\n"
    "2. H_B compares two nearly identical policies (TB1 vs BTC-TREND; development B13 -0.0003). Its low power "
    "was known and is accepted. Neither alpha (0.025 each) is transferable.\n"
    "3. A non-rejection is not evidence of equivalence or of no harm.\n"
    "4. Any post-claim deficiency (identity mismatch, insufficient coverage, IMMATURE outcome tail, missing "
    "BTC decision-date record, H_B final-mark tail) consumes the single claim: no result is produced, the "
    "window is never shortened, nothing is retried, and any further opening needs a new decision.\n"
    "5. A hypothesis result persisted before a later failure is kept, but the attempt is then labelled "
    "INCOMPLETE_POST_CLAIM and is not a two-hypothesis confirmation.\n"
    "6. After the claim, integrity-only reads digest the whole locked label file and every partition of the "
    "consumed symbols (including months after 2026-09) solely to reproduce registered hashes; those values are "
    "never given to the evaluator. Bar content of symbols outside the consumed set is not verified.\n"
    "7. HOLDOUT-mode code cannot run end to end without protected data; it shares every calculation with the "
    "development rehearsal and is covered by synthetic fixtures. A forced kill or power loss may prevent the "
    "deficiency record from being written; the durable claim file is then the final fail-closed evidence.\n"
    "8. The typed confirmation phrase is a local human acknowledgement, not a cryptographic identity check.")


def document() -> dict[str, Any]:
    return {
        "version": "p5c_spec_amendment_v1", "kind": "PROSPECTIVE_SPECIFICATION_AMENDMENT",
        "approved_by": ("user (explicit written instruction after the P5C-2 pre-opening audit: GAP 1 approved; "
                        "GAP 2 conditionally approved subject to the source audit recorded here; GAP 3 approved "
                        "only as an after-claim integrity-only verification)"),
        "protected_data_accessed_for_this_document": False,
        "spec_sha256_unchanged": P.sha256_file(K.SPEC_PATH),
        "spec_wording_superseded": {
            "spec_text": "BTCUSDT/ETHUSDT bars cover first_day-260d .. 2026-09-30 23:00 under the STALE rules",
            "replacement": "BTCUSDT bars from first_day-260d and ETHUSDT bars from first_day-10d through "
                           "2026-09-30 23:00, as the registered engine loads them, under the STALE rules",
            "reason": "the frozen H_B engine preloads 260 days for BTC and 10 days for ETH (p5b.engine.build_world "
                      "and p5c.hb.load_world); nothing else in the registered path needs more ETH history",
            "no_other_change": True},
        "eth_history_source_audit": {
            "conclusion": "ETH needs no history beyond the 10-day preload",
            "evidence": [
                "p5b.engine.candidate_signal: TB1 always selects asset=BTC; rel_pred/REL is used only by TB4-TB6",
                "economics.policies.BtcSwitch (BTC-TREND) reads BTC moving averages only",
                "ETH is never held by TB1 or BTC-TREND; it appears only in ASSETS for marks, execution bars and "
                "the stranded/equity integrity checks",
                "economics.market.Market.median_qv uses liq_lookback_days=7 (168 hours) <= 10 days",
                "btc_moving_averages and rolling_sigma use the BTC series only (d0 = first_day - 260)"]},
        "G1_exception_locked_label_identity": {
            "role": "HA_IDENTITY", "when": "after the durable claim only",
            "what": "one read of the COMPLETE frozen locked label file (every row, every column, all horizons, "
                    "including decision days after 2026-09-30) solely to reproduce P4a's original table_hash",
            "function": "src.research.targets.labels.table_hash applied to the columns read from the Parquet file "
                        "(the same function P4a used; round-trip reproduction verified on the development file)",
            "expected": "artifacts/p4a/holdout_protocol_v1.json::locked_file_content_sha256",
            "output_boundary": "only the digest and a boolean leave the reader; no row, count, statistic or value "
                               "outside the authorised evaluation window is passed to the evaluator, logged or reported",
            "scope": "narrow exception to G1; the H_A evaluation read caps are unchanged",
            "on_mismatch": "DEFICIENCY"},
        "G2_exception_bar_content_identity": {
            "role": "BAR_IDENTITY", "when": "after the durable claim and after the locked-label identity gate",
            "what": "recompute the registered per-symbol content hash over every partition of each consumed symbol",
            "function": "src.research.history.store.content_hash with DATASET_COLUMNS['candles_1h_v4'] over "
                        "read_parquet rows (the P3b-4 build function; reproduced on 25 of 25 development-only symbols)",
            "expected": "data/research/manifests/content/dataset_candles_1h_v4.json::symbol_hashes (hashed in the "
                        "manifest); the registered dataset digest is also re-derived from the registered symbol hashes",
            "consumed_set": "BTCUSDT, ETHUSDT and every symbol of the authorised horizon-14 label rows "
                            "(the symbols whose partitions the H_A feature builder reads)",
            "reads_beyond_caps": "partitions at or after 2026-10-01 are digested because the registered hash covers "
                                 "them; their values are discarded and never reach features, H_B or any evaluation role",
            "not_verified": "symbols outside the consumed set",
            "on_mismatch_or_unverifiable": "DEFICIENCY"},
        "bar_coverage_gate": {
            "lookback_days": {"BTCUSDT": 260, "ETHUSDT": 10},
            "fatal": ["series cannot be loaded", "a loaded bar opens at or after 2026-10-01 00:00Z",
                      "no as-of mark on the first decision day 2026-03-01"],
            "tail_gate": "the frozen H_B final-mark check at last_day+1 runs as its own later gate",
            "reported_only": ["bar count", "missing hour slots", "STALE-mark days", "first-bar offset",
                              "BTC MA200 availability on the first day"],
            "not_fatal": "interior gaps, STALE marks, short lookback (moving averages use full windows only), censoring",
            "no_new_contract": True},
        "gate_order": ["locked_label_identity", "bar_identity", "bar_coverage", "value_gate", "tail_gate", "evaluation"],
        "launcher": {
            "command": "python -m src.research.p5c.open_holdout [--dry-run]",
            "dry_run": "writes nothing; authorisation-record validation and post-claim gates are reported NOT_EXECUTED; "
                       "PRECLAIM_TECHNICAL_CHECKS_PASS does not mean the protected data are complete",
            "authorisation": "exact phrase through input(); 256-bit token generated in memory only (never printed, "
                             "logged, stored, or passed through argv/environment); exactly one HOLDOUT_AUTHORISATION "
                             "record bound to this run's nonce and PID and appended after every pre-claim check passed",
            "limitation": "the phrase is a local human acknowledgement, not a cryptographic identity check",
            "single_record_rule": "the guard refuses unless exactly one authorisation record exists and it was "
                                  "written by this process run; a later record can never shadow it",
            "authorised_no_claim": "if a crash leaves an authorisation record without a claim, the state is reported "
                                   "AUTHORISED_NO_CLAIM, no second authorisation is created, and reopening needs a new "
                                   "approved freeze"},
        "persistence": {
            "order": "H_A -> persist -> H_B -> persist -> summary -> persist -> HOLDOUT_RESULT_RECORDED",
            "write": "temporary file, flush, fsync, atomic replace, LF JSON, never overwrite",
            "states": ["COMPLETE_TWO_HYPOTHESES", "INCOMPLETE_POST_CLAIM", "DEFICIENCY_POST_CLAIM",
                       "RESULTS_PERSISTED_REGISTRY_RECORD_FAILED"],
            "failure": "sanitised deficiency_record.json + HOLDOUT_DEFICIENCY row; saved hypothesis files are preserved; "
                       "the claim remains; no retry"},
        "accepted_risk_text": ACCEPTED_RISKS,
    }


def amendment_bytes() -> bytes:
    return P.canonical_bytes(document())


def register() -> str:
    """Write the amendment (refuses to overwrite) and append its registry record."""
    if K.SPEC_AMENDMENT_PATH.exists():
        raise RuntimeError("the amendment already exists; create a new versioned amendment instead")
    body = amendment_bytes()
    K.SPEC_AMENDMENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    K.SPEC_AMENDMENT_PATH.write_bytes(body)
    sha = P.sha256_bytes(body)
    P.append_registry({"run_id": RUN_ID, "status": "PROSPECTIVE_CLARIFICATION", "track": "P5C",
                       "timestamp_utc": P.utc_now(), "git_sha": P.git_sha(),
                       "config": {"path": str(K.SPEC_AMENDMENT_PATH).replace("\\", "/"), "sha256": sha,
                                  "spec_sha256_unchanged": P.sha256_file(K.SPEC_PATH),
                                  "protected_data_accessed": False}})
    return sha


if __name__ == "__main__":
    print(register())
