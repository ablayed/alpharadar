"""H1: complete dependency audit of every P5B requirement against the repository.

Only data, hash and structure checks run here; no model is fitted and no candidate result exists.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from ..evaluation import run as RUN
from ..features.features_v1 import FEATURE_HASH, NAMES
from ..validation import folds as F
from ..validation import holdout as H
from . import data as D
from . import protocol as P

BASELINE_LOG = Path(".tmp/p5b_baseline_clean.txt")
OUTPUT = P.OUT / "dependency_audit.json"

READY, IMPL, GAP, CONFLICT, UNAVAILABLE = ("READY", "IMPLEMENTATION_REQUIRED", "SPECIFICATION_GAP",
                                           "CONFLICT", "UNAVAILABLE")

# (requirement, status, repository mapping / note)
REQUIREMENTS: list[tuple[str, str, str, str]] = [
    ("1", "TB1 trend plus 60-day volatility target", IMPL,
     "Fully specified (B8). BTC 200-day trend flag and contiguous 60-day sigma already exist "
     "(economics.market.btc_moving_averages, targets.panel.rolling_sigma); weight rule is new code."),
    ("1", "TB2-TB6 definitions", IMPL,
     "Fully specified in track_b_protocol_v1.json plus B1-B8; no existing implementation."),
    ("2", "TB2 binary logistic, C=1, train-only standardisation, complete cases", READY,
     "Protocol + pre-resolved list; sklearn LogisticRegression/StandardScaler already used in "
     "evaluation.p5a_train with the same lbfgs/max_iter=5000 convention (C1)."),
    ("3", "TB3 LightGBM binary configuration and early stopping", READY,
     "All hyperparameters listed in protocol and pre-resolved list; early stopping on selection "
     "window binary_logloss, patience 100, max 2000 rounds (p5a_train convention)."),
    ("4", "REL ridge alpha=1, 7 inputs, train-only standardisation", READY,
     "Protocol lists model, alpha, inputs, missing rule and 'search: none'."),
    ("5", "Labels, maturity, point-in-time features, BTC/ETH join", READY,
     "labels_v1 / features_v1 carry BTC and ETH rows for every development day; join by day is new "
     "code (p5b.data). Stored rel_outcome verified equal to the as-of log ratio (atol 1e-12)."),
    ("5", "ETH/BTC ratio vs 200-day SMA and 60-day volatility ratio", IMPL,
     "Not stored in features_v1; computed from the shared as-of daily reference (formulas in B7)."),
    ("6", "14 folds, partitions, purge 29 d, embargo", READY,
     "artifacts/p4a/folds_v1.json via evaluation.run.load_folds / validation.folds.purge."),
    ("6", "Per-fold fits for TB2, TB3, REL", IMPL, "p5b.models.fit_fold."),
    ("7", "Full-calendar OOS forecasts incl. purge tail", IMPL,
     "Pattern exists in p5a_train (P4B_FULL_TEST_CALENDAR); BTC/ETH binary version is new."),
    ("8", "Weekly BTC-TREND and BTC-50/200", READY,
     "economics.policies.BtcSwitch; reproduced to ~1e-12 against the P4b v1 daily equity curves."),
    ("9", "Simulator fills, fees, slippage, volume caps, partial fills, entry expiry", READY,
     "economics.sim.Simulator (portfolio_sim_v1.2), multi-symbol, sells-before-buys, Decimal ledger."),
    ("9", "BTC/ETH/cash target weights, 25 pp band, 12 round trips per asset per year", IMPL,
     "No band or round-trip cap exists in the simulator; implemented as a policy "
     "(p5b.engine.TargetWeightPolicy) without touching simulator source."),
    ("10", "Causal BTC and ETH marks and execution hour", READY,
     "Market.asof / first_bar; ETHUSDT hourly candles load alongside BTCUSDT."),
    ("11", "Daily equity returns and paired B13", IMPL,
     "economics.stats.paired_difference is arithmetic with 28-day blocks; B13 (log, 14-day, seed "
     "20260303) is new in p5b.stats."),
    ("12", "Moving-block bootstrap, dates and seeds", READY,
     "evaluation.metrics.block_weights reused; 14-day blocks, 1000 replicates, seed 20260303."),
    ("13", "EXPO-MATCH-CAUSAL", READY, "economics.policies.ExpoMatchCausal reused per candidate "
     "with that candidate's planned exposure as the source."),
    ("13", "RANDOM-TIMING per candidate", IMPL,
     "P4b RandomTiming picks altcoin baskets; the BTC/ETH analogue keeps its rate-plus-empirical-pool "
     "convention and seed vector [20260402, 2, seed]. Resolved by the pre-authorised rule "
     "'match each candidate's realised exposure rate' (clarification I13); not a new statistical test."),
    ("14", "Degeneracy and mechanical selection", IMPL,
     "evaluation.p5_protocol.tb3_degeneracy reused; B14 selection is new (p5b.stats)."),
    ("15", "Final pre-holdout fit and serialisation", IMPL, "Pattern: evaluation.p5a_final."),
    ("16", "Registry, candidate budget, hashes, holdout guards", READY,
     "Append-only registry, p5_protocol.register_candidate (budget 6, cap 8), validation.holdout."),
    ("17", "Tests, ruff, mypy, output files", READY, "Tooling installed in .venv; tests T131-T143 are new."),
]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def _baseline_summary() -> dict[str, Any]:
    text = BASELINE_LOG.read_text("utf-8", errors="replace")
    summary = re.findall(r"(\d+ failed, \d+ passed(?:, \d+ skipped)?) in ([\d.]+)s", text)
    failed = sorted(set(re.findall(r"FAILED (tests/[^\s]+)", text)))
    return {"summary": summary[-1][0] if summary else None, "seconds": summary[-1][1] if summary else None,
            "failed_tests": failed,
            "known_unrelated_failure": "tests/test_llm.py::test_parse_llm_json_extracts_wrapped_array",
            "only_known_failure": failed == ["tests/test_llm.py::test_parse_llm_json_extracts_wrapped_array"]}


def run_audit() -> dict[str, Any]:
    protocols = P.verify_protocols()
    env = P.verify_locked_environment()
    expected = P.frozen_input_hashes()
    actual_inputs = {"features_v1": P.sha256_file(D.FEATURES_PATH), "labels_v1": P.sha256_file(D.LABELS_PATH),
                     "feature_manifest": P.sha256_file(D.FEATURE_MANIFEST),
                     "folds_v1": json.loads(D.FOLDS_PATH.read_text("utf-8"))["folds_sha256"],
                     "feature_definition": FEATURE_HASH}
    for key, value in actual_inputs.items():
        if expected[key] != value:
            raise RuntimeError(f"frozen input differs from the P5A registration: {key}")
    sims = P.frozen_simulator_hashes()
    sim_now = {name: P.sha256_file(Path(name)) for name in sims}
    if sim_now != sims:
        raise RuntimeError("simulator source differs from the P5A economic-check registration")
    folds = RUN.load_folds()
    tests = [f.part("test") for f in folds]
    tiled = all(a.end == b.start for a, b in zip(tests[:-1], tests[1:], strict=True))
    calendar_days = tests[-1].end - tests[0].start
    views = D.build_views()
    days = views.days
    cal = (days >= tests[0].start) & (days < tests[-1].end)
    mondays = cal & ((days + 3) % 7 == 0)
    x = views.btc[list(NAMES)].to_numpy(np.float64)
    complete = np.isfinite(x).all(axis=1)
    xr = views.eth[list(D.REL_FEATURES)].to_numpy(np.float64)
    rel_ok = np.isfinite(xr).all(axis=1)
    max_label_day = int(days.max())
    status = _git("status", "--short", "--untracked-files=all")
    registry = P.registry_rows()
    audit: dict[str, Any] = {
        "version": "p5b_dependency_audit_v1", "created_utc": P.utc_now(),
        "repository": {"branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
                       "head": _git("rev-parse", "--short", "HEAD"),
                       "expected_start_head": "9f74f00",
                       "tracked_changes_at_audit": [line for line in status.splitlines()
                                                    if not line.startswith("??")],
                       "tree_at_session_start": "clean on phase/p5a-track-a at 9f74f00; branch "
                                                "phase/p5b-track-b created from it",
                       "gitattributes": "artifacts/** text eol=lf; *.parquet binary; no rule for "
                                        "artifacts/p5b/final/*.txt, so LightGBM models are stored "
                                        "inside LF JSON (model string) to stay byte-stable"},
        "environment": env,
        "lock_check": "numpy/pandas/pyarrow/scikit-learn/lightgbm/scipy equal requirements-research.lock.txt; "
                      "mypy, ruff and pytest are not pinned in the lock and are recorded separately",
        "protocol_sha256": protocols,
        "frozen_input_sha256": actual_inputs,
        "simulator_source_sha256_equals_p5a_registration": True,
        "baseline_tests": _baseline_summary(),
        "calendar": {"folds": len(folds), "test_windows_tile_without_gaps": bool(tiled),
                     "first_decision_day": F.from_index(tests[0].start).isoformat(),
                     "last_decision_day": F.from_index(tests[-1].end - 1).isoformat(),
                     "decision_days": int(calendar_days), "p5a_reported_decision_days": 1280,
                     "matches_p5a": bool(calendar_days == 1280), "mondays": int(mondays.sum())},
        "data_checks": {
            "btc_eth_rows_per_day": int(len(days)), "first_label_day": int(days.min()),
            "max_label_day": max_label_day,
            "max_label_date": F.from_index(max_label_day).isoformat(),
            "holdout_start": F.HOLDOUT_START.isoformat(),
            "holdout_decision_rows_present": bool(max_label_day >= D.HOLDOUT_START),
            "b6_rel_target": views.checks,
            "tb2_incomplete_feature_days_in_calendar": int((cal & ~complete).sum()),
            "tb2_incomplete_feature_mondays": int((mondays & ~complete).sum()),
            "rel_incomplete_input_days_in_calendar": int((cal & ~rel_ok).sum()),
            "rel_incomplete_input_mondays": int((mondays & ~rel_ok).sum()),
            "btc_rows_not_eligible_in_calendar": int((cal & (views.btc["lab_reason"] != 0)).sum()),
            "btc_quality_flagged_rows": int((views.btc["lab_quality"] != 0).sum()),
            "relative_strength_columns_constant_zero_for_btc": bool(
                (views.btc[["relative_strength_btc_7d", "relative_strength_btc_28d",
                            "relative_strength_btc_90d"]].dropna() == 0).all().all())},
        "holdout_guard": {"access_log_entries": H.access_count(),
                          "locked_file_opened_by_p5b_audit": False},
        "registry": {"rows": len(registry),
                     "p5b_entries": sum(1 for r in registry
                                        if str(r.get("run_id", "")).startswith("p5b-")),
                     "track_b_candidate_registrations": sum(
                         1 for r in registry if r.get("status") == "CANDIDATE_REGISTRATION"
                         and r.get("config", {}).get("track") == "B")},
        "requirements": [{"group": g, "requirement": req, "status": st, "note": note}
                         for g, req, st, note in REQUIREMENTS],
        "specification_gaps": [], "conflicts": [], "unavailable": [],
        "interpretations_requiring_registration": [
            "I1 all 30 features_v1 columns of the BTC row feed TB2/TB3 (the protocol text 'features_v1 "
            "BTC rows plus breadth and dispersion' is read literally; breadth and dispersion are "
            "columns of that row)",
            "I2 tau is computed from selection-window decision days with an eligible BTC row (and "
            "complete inputs for TB2), a population defined without outcomes",
            "I3 a Monday with no TB2 score (incomplete inputs) is cash: 'otherwise cash'",
            "I4 DEGENERATE is evaluated per candidate with the existing tb3_degeneracy helper on the "
            "pooled purged test-window P(DOWN) and all fold trees; per-fold flags are reported",
        ],
        "classification_counts": {},
        "decision": "PROCEED: no specification gap, conflict or unavailable critical input remains",
    }
    counts: dict[str, int] = {}
    for _, _, st, _ in REQUIREMENTS:
        counts[st] = counts.get(st, 0) + 1
    audit["classification_counts"] = counts
    if not audit["baseline_tests"]["only_known_failure"] or audit["registry"]["p5b_entries"]:
        raise RuntimeError("baseline test result or registry state is not as expected")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(P.canonical_bytes(audit))
    return audit


if __name__ == "__main__":
    print(json.dumps(run_audit()["classification_counts"], sort_keys=True))
