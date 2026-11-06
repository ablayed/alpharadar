"""Prospective clarifications approved before any P5C implementation (G1-G4, path, anchor)."""
from __future__ import annotations

from typing import Any

from ..p5b import protocol as P
from . import constants as K

RUN_ID = "p5c1-prospective-clarifications-v1"


def document() -> dict[str, Any]:
    return {
        "version": "p5c_prospective_clarifications_v1", "kind": "PROSPECTIVE_CLARIFICATION",
        "approved_by": "user (explicit written instruction, P5C-1 resolution of G1-G3 and G4 audit order)",
        "protected_data_accessed_for_this_document": False,
        "frozen_protocol_sha256": {"track_a": P.EXPECTED_TRACK_A, "track_b": P.EXPECTED_TRACK_B,
                                   "holdout": P.EXPECTED_HOLDOUT},
        "G1_ha_outcome_tail": {
            "decision_dates": [K.HOLDOUT_START.isoformat(), K.HOLDOUT_END.isoformat(), "inclusive"],
            "outcome_only_tail_exclusive_bar_open": "2026-10-14T00:00:00Z",
            "last_outcome_bar_open": "2026-10-13T23:00:00Z",
            "use": "post-September values may only determine mature outcomes of authorised decisions",
            "forbidden_for_post_september_values": ["features", "scores", "trading decisions",
                                                    "eligibility", "model fitting"],
            "censoring": "registered label_spec_v1 censoring and missing-data rules are preserved",
            "insufficient_coverage": "P5C-2 fails closed; the window is never shortened and the "
                                     "statistical test is never modified",
            "p5c1_inspects_outcome_availability": False},
        "G2_hb_final_mark": {
            "last_day": K.HOLDOUT_END.isoformat(), "final_asof_mark": K.FINAL_MARK_ASOF,
            "last_trading_decision": K.LAST_MONDAY.isoformat(),
            "last_permitted_hourly_bar_open": "2026-09-30T23:00:00Z",
            "refuse_bar_open_at_or_after": "2026-10-01T00:00:00Z",
            "role_caps": {"HA_FEATURES": "bar open < 2026-10-01T00:00Z",
                          "HB_MARKET": "bar open < 2026-10-01T00:00Z",
                          "HA_OUTCOME": "outcome endpoint bar open < 2026-10-14T00:00Z; labels only"},
            "loader_finding": "frozen economics.market.load_market_series keeps hours <= last_slot and "
                              "build_world passes last_slot=(last_day+1)*24 (the 2026-10-01 00:00 bar) "
                              "and month_paths then opens the October partition. The evaluator passes "
                              "last_slot=(last_day+1)*24-1 explicitly through build_world(series=...); "
                              "frozen files are not modified and development reproduction is tested."},
        "G3_hypotheses": {
            "H_A": "Track A lgb_l15_m1000_l20_raw (h14 model) versus in-house B3, one-sided alpha 0.025",
            "H_B": "Track B TB1 versus BTC-TREND, one-sided alpha 0.025",
            "no_dropping_merging_replacement_or_alpha_reallocation": True,
            "known_low_power_of_H_B": "TB1 and BTC-TREND were nearly identical in development "
                                      "(B13 -0.0003); this low power was known and accepted before "
                                      "the protected holdout was opened"},
        "G4_tie_rules": {
            "model": {"trees": 3, "boosting_iterations": 1, "classes": 3, "leaves_per_tree": [15, 15, 15],
                      "note": "best_iteration=1 is one iteration of three class trees, not one tree"},
            "controlled_topk": "evaluation.compare.topk_mask: np.lexsort((tiebreak, -score)) with a zero "
                               "tiebreak; ties keep input row order (stable). Historical input order is "
                               "day ascending then symbol ascending by code point (rows_for lexsort), "
                               "verified on the stored P4A_PURGED_TEST frame",
            "natural_threshold": "p5a_evaluate._meets_threshold: finite score and score >= frozen "
                                 "threshold (equality selects); thresholds are quantiles with "
                                 "method='higher' of calibration scores",
            "order_dependence": "topk_mask itself depends on input row order; the evaluator canonically "
                                "sorts rows by (day, symbol) before selection, which reproduces the "
                                "historical order exactly; no new tie rule or tolerance is introduced",
            "tie_diagnostics_reported_in_rehearsal": True},
        "manifest_path": {
            "frozen_protocol_path": "artifacts/p5/holdout_model_manifest_v1.json",
            "approved_path": str(K.MANIFEST_PATH).replace("\\", "/"),
            "reason": "artifacts/p5 holds frozen hashed files; the user approved artifacts/p5c for "
                      "preparation. The frozen protocol text is unchanged; this is a prospective "
                      "versioned amendment of the location only. All hashes_required entries are "
                      "satisfied by the p5c manifest (REL and tau recorded NOT_USED_BY_SELECTED_CANDIDATE "
                      "for TB1; Track A coverage thresholds required)."},
        "episode_anchor": {"rule": "(day - 2026-03-01) % 14 == 0", "first": "2026-03-01",
                           "last": "2026-09-27", "episodes": 16,
                           "rehearsal_rule": "(day - 2025-06-02) % 14 == 0 (stand-in only)"},
        "authorisation_schema": {
            "registry_status": "HOLDOUT_AUTHORISATION",
            "fields": ["token_sha256", "manifest_sha256", "spec_sha256", "window_start", "window_end",
                       "authorised_utc"],
            "plaintext_token_stored": False},
    }


def register() -> str:
    body = P.canonical_bytes(document())
    path = K.AMENDMENT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    sha = P.sha256_bytes(body)
    P.append_registry({"run_id": RUN_ID, "status": "PROSPECTIVE_CLARIFICATION", "track": "P5C",
                       "timestamp_utc": P.utc_now(), "git_sha": P.git_sha(),
                       "config": {"path": str(path).replace("\\", "/"), "sha256": sha,
                                  "protected_data_accessed": False}})
    return sha


if __name__ == "__main__":
    print(register())
