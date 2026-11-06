"""H2: version, hash and register the P5B decisions before any candidate result exists."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import protocol as P

OUTPUT = P.OUT / "protocol_clarification_v1.json"
RUN_ID = "p5b-clarification-v1"

CONSISTENT = "CONSISTENT_WITH_FROZEN_PROTOCOL"
INTERPRETATION = "INTERPRETATION_OF_FROZEN_TEXT"
ADDITION = "ADDITION_NOT_CONTRADICTING_FROZEN_PROTOCOL"


def _d(text: str, source: str, relation: str, ref: str = "") -> dict[str, str]:
    return {"text": text, "source": source, "relation": relation, "frozen_reference": ref}


TASK = "P5B_TASK_PROMPT"
PRE = "P5B_TASK_PRE_RESOLVED_LIST"
FROZEN = "track_b_protocol_v1.json"

DECISIONS: dict[str, Any] = {
    "B1": _d("TB2, TB3 and REL use the 14 frozen P4a folds with the registered partitions, 29-day purge "
             "and embargo. Models are fitted on allowed rows only. Forecasts cover the full test "
             "calendar of each fold including the purge tail; tail forecasts never enter training, "
             "tau or statistical populations. REL is fitted once per fold and shared by TB4-TB6.",
             TASK, CONSISTENT, "REL: 'per fold on train only with the same purge'"),
    "B2": _d("Economic calendar = the P5A economic-check calendar 2022-07-01..2025-12-31 (1,280 "
             "decision days, 1,281 daily marks). Targets are computed on Mondays at D 00:15 UTC; "
             "executed positions are held and marked daily between Mondays.",
             TASK, CONSISTENT, "setup.cadence = every Monday"),
    "B3": _d("TB2/TB3 target y = 1 when the stored BTC h=28 class_primary is DOWN (0), else 0. "
             "Censored, ineligible, unmature or quality-flagged label rows are not used for training "
             "or early stopping. The DOWN definition is unchanged.",
             TASK, CONSISTENT, "target: P(DOWN at 28 days) on BTC"),
    "B4": _d("TB2: complete cases only, StandardScaler fitted on train rows only. TB3: LightGBM native "
             "missing-value handling. No future-normalised or outcome-derived feature filling.",
             TASK, CONSISTENT, "TB2.standardisation = train only"),
    "B5": _d("tau = np.quantile(selection-window P(DOWN) scores, 0.70, method='higher'), frozen per "
             "fold before the test window is scored. Risky only when P(DOWN) < tau; equality, a "
             "missing score and NaN belong to cash.",
             TASK, INTERPRETATION, "tau.value 0.7, uses_outcomes false (method 'higher' and '<' added)"),
    "B6": _d("REL target = log(ETH_{D+28}/ETH_D) - log(BTC_{D+28}/BTC_D) from the as-of daily "
             "reference. The stored labels_v1 rel_outcome (h=28, ETHUSDT row) is used and verified "
             "against the recomputed log ratio at atol=1e-12.",
             TASK, CONSISTENT, "REL.target = P4a stored relative outcome"),
    "B7": _d("REL inputs: ETH-minus-BTC log returns 7/28/90d (features_v1 relative strength), "
             "log(ratio/SMA200(ratio)) of the daily ETH/BTC reference ratio (all 200 values required, "
             "current day included), ETH/BTC ratio of 60-day contiguous volatilities (ddof=1), "
             "breadth, BTC above 200-day mean. Predicted 28-day ETH-minus-BTC LOG return is compared "
             "directly with 0.038 (2 x 1.9%): > 0.038 selects ETH, otherwise BTC. No log/simple "
             "conversion. Any missing REL input means no signal and BTC. An unfitted REL model "
             "raises an error and is never replaced by the BTC default.",
             PRE, CONSISTENT, "TB4: 'REL predicted return > 2 x round-trip cost (3.8%)'"),
    "B8": _d("sigma = sample SD (ddof=1) of the last 60 contiguous BTC daily log returns x sqrt(365); "
             "weight = min(1, 0.6/sigma) while BTC is above its 200-day mean, otherwise cash. "
             "Insufficient or non-finite volatility history -> cash; sigma == 0 -> weight 1.0 (limit "
             "of the formula, never infinite). TB6 uses this BTC-volatility weight for the chosen "
             "risky asset.",
             TASK, CONSISTENT, "TB1/TB6 definitions"),
    "B9": _d("Rebalance eligibility per asset: |target - current executed weight| >= 25 percentage "
             "points, judged on one pre-trade snapshot (as-of mark x executed quantity / as-of "
             "equity). Smaller differences, including price drift, produce no trade.",
             TASK, INTERPRETATION, "rebalance_threshold_percentage_points = 25"),
    "B10": _d("At most 12 completed round trips per asset per UTC calendar year. A round trip is an "
              "entry from zero holdings and the later fill that brings holdings to zero, counted in "
              "the year of the exit fill; partial exits do not count. After 12, exposure-increasing "
              "orders in that asset are blocked until the next calendar year while exits continue. "
              "Counts come from actual fills; blocked orders are logged with the target-versus-"
              "executed shortfall.",
              TASK, INTERPRETATION, "turnover_cap_round_trips_per_year_per_asset = 12"),
    "B11": _d("portfolio_sim_v1.2 with P4b primary costs (Config() defaults: 2,000 USDT, kraken_entry "
              "taker 0.80%, 15 bp slippage, 1% volume caps, 24 h entry expiry, delay 0). Orders fill "
              "no earlier than the first hourly open after the decision; sells are processed before "
              "buys; unfilled or partial orders leave the portfolio away from target. Simulator "
              "source is not modified.",
              TASK, CONSISTENT, "simulator.version = portfolio_sim_v1.2, costs = P4b primary costs"),
    "B12": _d("Maximum drawdown = max(1 - equity_t / running peak) on daily as-of net equity marks "
              "with the initial anchor, expressed as a non-negative fraction.",
              TASK, CONSISTENT, "selection.risk_constraint"),
    "B13": _d("d_t = log(E_cand,t/E_cand,t-1) - log(E_BTC-TREND,t/E_BTC-TREND,t-1) on the contiguous "
              "daily equity-date axis; B13 = mean(d_t) x 365. Moving-block bootstrap of paired "
              "differences: 14-day blocks, 1,000 replicates, seed 20260303; one-sided p = "
              "scipy.stats.norm.sf(B13/SE_boot); non-positive or non-finite SE gives p = 1 with a "
              "diagnostic. The p-value is reference information only and is not a selection rule. "
              "No Holm correction and no extra search.",
              TASK, ADDITION, "selection.metric = paired annualised as-of log-return difference"),
    "B14": _d("Eligible = valid run, not DEGENERATE, max drawdown <= BTC-TREND max drawdown + 0.05. "
              "Select the highest B13; ties -> lower turnover -> lower candidate number. If none is "
              "eligible record NO_ELIGIBLE_TRACK_B_CANDIDATE, select no fallback and build no Track B "
              "holdout model. The holdout protocol's two-hypothesis plan is not rewritten; a "
              "separate reconciliation and explicit authorisation would be required.",
              TASK, ADDITION, "selection.ties = lower turnover; holdout hypotheses unchanged"),
    "B15": _d("If a candidate is selected, fit only its required models on the anchored windows "
              "(train 2022-05-01..2025-04-30, selection 2025-05-01..2025-10-31, calibration "
              "2025-11-01..2026-01-31) with the 29-day terminal purge of each partition, freeze "
              "configuration, coefficients/trees, tau, REL objects and hashes, verify label "
              "maturity < 2026-03-01 and produce no holdout prediction. Otherwise write a "
              "NO_SELECTION manifest.",
              TASK, CONSISTENT, "holdout_final_protocol_v1.required_manifest"),
}

CLARIFICATIONS: dict[str, Any] = {
    "I1": _d("TB2/TB3 inputs are all 30 features_v1 columns of the BTCUSDT row (breadth and "
             "dispersion are columns of that row). Columns that are constant for BTC (the three "
             "BTC-relative strengths) are kept; the scaler gives them zero variance and LightGBM "
             "ignores them. No feature selection.", "AUDIT", INTERPRETATION,
             "TB2.inputs = features_v1 BTC rows plus breadth and dispersion"),
    "I2": _d("The tau score population is every selection-partition decision day (after the 29-day "
             "purge) with an eligible BTC row (reason == 0) and, for TB2, complete inputs. It is "
             "defined without outcomes. Early stopping uses the labelled subset of the same days.",
             "AUDIT", INTERPRETATION, "tau.uses_outcomes = false"),
    "I3": _d("A Monday on which TB2 has no score (incomplete inputs) is cash, following 'BTC if "
             "below tau, otherwise cash'. The number of such Mondays is reported.", "AUDIT",
             INTERPRETATION, "TB2.decision"),
    "I4": _d("DEGENERATE uses the existing tb3_degeneracy helper per model-based candidate: pooled "
             "purged test-window P(DOWN) over the 14 folds (empty or SD < 1e-4) or every tree of "
             "every fold model with fewer than 2 leaves. The SD rule is also applied to TB2/TB4; "
             "TB4 inherits TB2, TB5 inherits TB3, TB1/TB6 are not applicable. Per-fold flags are "
             "reported.", "AUDIT", INTERPRETATION, "TB3.degeneracy"),
    "I5": _d("TB3 parameters are exactly objective=binary, metric=binary_logloss, num_leaves=7, "
             "min_data_in_leaf=50, lambda_l2=5, learning_rate=0.05, bagging_fraction=0.8, "
             "bagging_freq=1, seed=42, deterministic=true, num_threads=1; feature_fraction is not "
             "set (library default). Up to 2,000 rounds, early stopping patience 100 on the "
             "selection-window binary_logloss; predictions use the best iteration and are raw "
             "probabilities (no calibration).", PRE, CONSISTENT, "TB3.settings"),
    "I6": _d("TB2 uses sklearn LogisticRegression(C=1, penalty=l2, solver=lbfgs, max_iter=5000) on "
             "StandardScaler-transformed complete-case train rows.", PRE, CONSISTENT, "TB2"),
    "I7": _d("REL = sklearn Ridge(alpha=1.0, intercept) on StandardScaler-transformed REL inputs "
             "fitted on train-partition ETH rows with finite inputs, mature uncensored targets and "
             "quality OK; no search, one fit per fold.", PRE, CONSISTENT, "REL"),
    "I8": _d("Labelled rows = horizon 28, reason 0, censor 0, finite r, class >= 0, quality 0 (the "
             "rows_for convention plus the P5A quality filter).", "AUDIT", INTERPRETATION, "B3"),
    "I9": _d("Targets are non-negative weights summing to at most 1; cash is the residual. TB2-TB5 "
             "use weight 1 in the chosen asset.", TASK, CONSISTENT, "candidates"),
    "I10": _d("Full-weight buys use the simulator's 'all available cash' notional (as BTC-TREND "
              "does); fractional buys use (target - executed weight) x as-of equity; reductions are "
              "TRIM with a quantity or EXIT of the whole holding.", "AUDIT", ADDITION, "B9/B11"),
    "I11": _d("The round-trip cap is checked at each Monday decision against fills completed before "
              "that decision (calendar year of the decision day); exits and ongoing positions are "
              "never blocked.", "AUDIT", INTERPRETATION, "B10"),
    "I12": _d("Metrics: total net return = E_T/E_0 - 1; CAGR = (E_T/E_0)^(365/1280) - 1; annualised "
              "volatility = SD(simple daily returns, ddof=1) x sqrt(365); Sharpe = mean/SD x "
              "sqrt(365) with rf = 0; turnover = gross traded / mean equity (also per year); "
              "exposures are means over the daily marks of the as-of value share of equity; cost "
              "totals = fees + slippage cost of executed fills.", "AUDIT", ADDITION, "required metrics"),
    "I13": _d("RANDOM-TIMING per candidate: each Monday draw u then a pool member with the P4b seed "
              "vector [20260402, 2, seed], seeds 0-999. The rate is the candidate's share of "
              "Mondays with a risky target and the pool its empirical (asset, weight) targets, so "
              "expected risky exposure matches the candidate's; the same engine applies the band and "
              "the round-trip cap. Achieved exposure distribution and the candidate's percentile "
              "are reported; this is not a registered significance test.", PRE, INTERPRETATION,
              "benchmarks: RANDOM-TIMING at the same exposure rate"),
    "I14": _d("EXPO-MATCH-CAUSAL per candidate reuses the unchanged P4b class with that candidate's "
              "planned exposure as source (BTC only, 5% band); BTC-TREND, BTC-50/200 and BH-BTC reuse "
              "P4b policies unchanged; Cash is a constant 2,000 USDT.", "AUDIT", CONSISTENT, "benchmarks"),
    "I15": _d("The B13 95% interval is point +/- 1.959964 bootstrap SE (the repository's "
              "evaluation_v1.1 convention); the percentile interval is reported descriptively.",
              "AUDIT", ADDITION, "B13"),
    "I16": _d("A run is valid when the ledger reconciles, every replay and fill check passes (cash "
              ">= 0, holdings >= 0, equity identity, fees and slippage once, causal fill times, "
              "Monday-only orders), equity is finite and positive, the calendar is 1,280 days, "
              "in-loop and fill-derived round trips agree, and no holdout date is touched.",
              "AUDIT", ADDITION, "B14.valid"),
    "I17": _d("Tie tolerance for B13 and turnover and the drawdown boundary is 1e-12 (float noise).",
              "AUDIT", ADDITION, "B14"),
    "I18": _d("Each candidate registers with the existing register_candidate guard (budget 6, "
              "cap 8; a seventh is refused) and a p5b-candidate-TBx-v1 RUN_STARTED entry before any "
              "fit; RUN_COMPLETED carries output hashes. A failed run stays in the registry and a "
              "rerun needs a new version suffix.", "AUDIT", ADDITION, "registry"),
    "I19": _d("All Track B development findings are EXPLORATORY: the design was informed by P4b, "
              "the same period was consulted before, and the p-values are reference information.",
              TASK, CONSISTENT, "development_label"),
    "I20": _d("No holdout date is read, scored, traded or reported. Final models are fitted on rows "
              "whose 28-day label matures before 2026-03-01 only.", TASK, CONSISTENT,
              "holdout_state = LOCKED"),
}


CLARIFICATIONS_V2: dict[str, Any] = {
    "I21": _d("Finding before any candidate result existed: the first real-data fit failed because "
              "features_v1 volume features are mostly missing for BTC before 2022 (about 88-92% of "
              "2018-2019 rows), so TB2's complete-case train sets are small (130 of 1,067 labelled rows "
              "in fold 0), fold 0 has no complete-case selection row at all, and only 8.8% of fold-3 "
              "test days are scoreable. A TB2 fold with no usable (two-class) complete-case train rows "
              "or no complete-case selection row cannot fit or freeze tau and therefore abstains: no "
              "scores, tau undefined, cash on every day of its test calendar. This is the convention "
              "P5A applied when a fold had no complete-case calibration rows "
              "(NO_COMPLETE_CASE_CALIBRATION_ROWS -> no natural-policy calls). No imputation, no "
              "row-count minimum and no other change to TB2 or TB3.",
              "AUDIT", INTERPRETATION, "TB2.inputs / B4 'complete cases only'; I3"),
    "I22": _d("TB2/TB4 coverage is reported prominently: per-fold status, complete-case train and "
              "selection rows, share of test-calendar days with a score and the number of Mondays held "
              "in cash only because no score existed. These cash Mondays are a limitation of the "
              "registered complete-case rule, not a finding about the signal.", "AUDIT", ADDITION,
              "B4"),
    "I23": _d("scikit-learn deprecates the explicit penalty argument (1.8); TB2 uses the default L2 "
              "penalty, which is the registered penalty, with C=1, lbfgs, max_iter=5000. This restates "
              "I6 without changing any behaviour.", "AUDIT", CONSISTENT, "TB2"),
}


def document_v2() -> dict[str, Any]:
    """v1 content plus I21-I23; v1 stays on disk, hashed and registered, and is superseded."""
    doc = document()
    doc["clarification_id"] = "p5b_protocol_clarification_v2"
    doc["supersedes"] = {"clarification_id": "p5b_protocol_clarification_v1",
                         "file": "artifacts/p5b/protocol_clarification_v1.json",
                         "sha256": "e4080c434857833e819d1a62f33bdddc14023de95a015443bc8e06a2da6784b8",
                         "reason": "I21-I23 added after a real-data fit failure and before any "
                                   "candidate result existed; no v1 decision is changed"}
    doc["implementation_clarifications"] = {**CLARIFICATIONS, **CLARIFICATIONS_V2}
    return doc


def document() -> dict[str, Any]:
    return {
        "clarification_id": "p5b_protocol_clarification_v1",
        "status": "REGISTERED_BEFORE_ANY_P5B_CANDIDATE_RESULT",
        "basis_sha256": {str(P.TRACK_B): P.EXPECTED_TRACK_B, str(P.HOLDOUT_PROTOCOL): P.EXPECTED_HOLDOUT,
                         str(P.TRACK_A): P.EXPECTED_TRACK_A},
        "authority": "P5B task statement under explicit user authorisation; frozen files are unmodified",
        "relation_legend": {CONSISTENT: "restates frozen text", INTERPRETATION:
                            "chooses between readings of frozen text without changing its intent",
                            ADDITION: "adds a rule the frozen text does not contain; no contradiction"},
        "substantive_changes_to_frozen_protocols": [],
        "development_status": "EXPLORATORY",
        "decisions": DECISIONS, "implementation_clarifications": CLARIFICATIONS,
    }


def register(path: Path = OUTPUT, registry: Path = P.REGISTRY) -> dict[str, str]:
    P.verify_protocols()
    body = P.canonical_bytes(document())
    if path.exists() and path.read_bytes() != body:
        raise RuntimeError("protocol_clarification_v1.json exists with different content; use v2")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    digest = P.sha256_bytes(body)
    if not any(row.get("run_id") == RUN_ID for row in P.registry_rows(registry)):
        P.append_registry({
            "status": "PROTOCOL_CLARIFICATION", "run_id": RUN_ID, "timestamp_utc": P.utc_now(),
            "git_sha": P.git_sha(), "metrics_sha256": digest,
            "config": {"track": "B", "protocol_sha256": P.EXPECTED_TRACK_B,
                       "holdout_protocol_sha256": P.EXPECTED_HOLDOUT,
                       "clarification_file": str(OUTPUT).replace("\\", "/"),
                       "clarification_sha256": digest, "substantive_changes": [],
                       "decision_ids": sorted(DECISIONS) + sorted(CLARIFICATIONS)},
            "versions": {"clarification": "p5b_protocol_clarification_v1"}}, registry)
    return {"sha256": digest, "path": str(path)}


OUTPUT_V2 = P.OUT / "protocol_clarification_v2.json"
RUN_ID_V2 = "p5b-clarification-v2"


def register_v2(path: Path = OUTPUT_V2, registry: Path = P.REGISTRY) -> dict[str, str]:
    P.verify_protocols()
    body = P.canonical_bytes(document_v2())
    if path.exists() and path.read_bytes() != body:
        raise RuntimeError("protocol_clarification_v2.json exists with different content; use v3")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    digest = P.sha256_bytes(body)
    if not any(row.get("run_id") == RUN_ID_V2 for row in P.registry_rows(registry)):
        P.append_registry({
            "status": "PROTOCOL_CLARIFICATION", "run_id": RUN_ID_V2, "timestamp_utc": P.utc_now(),
            "git_sha": P.git_sha(), "metrics_sha256": digest,
            "config": {"track": "B", "protocol_sha256": P.EXPECTED_TRACK_B,
                       "holdout_protocol_sha256": P.EXPECTED_HOLDOUT,
                       "clarification_file": str(OUTPUT_V2).replace("\\", "/"),
                       "clarification_sha256": digest, "supersedes_run_id": RUN_ID,
                       "substantive_changes": [], "added_ids": sorted(CLARIFICATIONS_V2),
                       "candidate_results_existing_at_registration": False},
            "versions": {"clarification": "p5b_protocol_clarification_v2"}}, registry)
    return {"sha256": digest, "path": str(path)}


if __name__ == "__main__":
    print(json.dumps(register(), sort_keys=True))
    print(json.dumps(register_v2(), sort_keys=True))
