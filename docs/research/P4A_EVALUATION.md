# P4a: labels, splits, statistical baselines, metrics and power

Branch `phase/p4a-evaluation` from the merge commit `33c6f27`. Local only, nothing committed, **no
network used**. Evidence: `artifacts/p4a/`. Inputs: `candles_1h_v4`, `price_disputed_days`,
`universe_membership_v2` (top 100, flag for top 50), `availability_v1`. Nothing committed was changed.

**What this is.** A measuring stick. The baseline results below are a **ruler, not a strategy**. No
economic claim is made, and no portfolio or cost model exists yet (P4b).

## Verdict

**status PASSED_WITH_LIMITATIONS.** Tests: 424 passed, exactly the one known failure
(`test_llm::test_parse_llm_json_extracts_wrapped_array`) before and after (399 passed before; 25 new
tests T63-T77). `ruff` and `mypy` are clean for `src/research`. The holdout was opened **0 times**.

## Labels and eligibility (VERIFIED)

- `label_spec_v1` was written and hashed before any metric (`8465ed03...bf995a8`). `labels_v1`: 708,870
  development rows (236,290 per horizon), 491 symbols, hash `15770fab...3b96`. The 73,800 rows from
  2026-03-01 on are in a separate locked file and appear in no summary.
- Decision at D 00:15; reference price = close of the bar that opens D-1 23:00, the bar before it may
  stand in. Per decision day (rows are per horizon, so divide by 3): 1,692 `INSUFFICIENT_HISTORY`
  (needs 91 contiguous daily reference prices and 200 days of BTC history), 511 `STALE_INPUT`.
- Censoring is kept with its code and never reaches metrics. Horizon 28: 52 `CENSORED_BY_GAP`, 666
  `CENSORED_END_OF_SERIES`, 0 `IMMATURE` among eligible rows (7 d: 12 / 181; 14 d: 26 / 350).
- `asof_eligible` and `evaluation_quality` are separate. A `PRICE_DISPUTED` day changes only
  `evaluation_quality` (T65). 143 eligible-and-observed rows are excluded from primary scoring (75
  reference, 68 endpoint). They are more volatile than the scored rows (mean sigma_past 0.079 vs 0.063,
  mean |r| 0.246 vs 0.176) and skew negative (mean r -0.182 vs -0.016). The sensitivity run that includes
  them is in `baseline_metrics.json` (`sensitivity_including_disputed`).
- Hand audit: 29 traces (25 seeded random plus LUNA May 2022, FTT November 2022, a delisted coin's final
  window, and a disputed day) were recomputed with plain Python loops and match `labels_v1` in every
  case. LUNA's and FTT's endpoints are `CENSORED_BY_GAP` (263 and 91 missing hour slots); OMNI's is
  `CENSORED_END_OF_SERIES`.
- **LIMITATION:** the endpoint counts staleness in whole hour slots from t+h because the decision is at
  00:15; this differs slightly from `valuation.label_endpoint` (documented in `labels.py`).

## Splits and holdout (VERIFIED)

- 36/6/3/3 months, one-quarter step, first anchor 2018-10-01 (BTC's 200-day lookback). **14 development
  folds**; the first test quarter is **2022-07** and the last ends 2025-12-31. Folds 14-16 are
  **excluded** for touching the holdout (never trimmed). Every partition drops its last 29 days
  (28-day label tail plus embargo); a protocol too short to do this raises an error.
- `holdout_protocol_v1` (sha256 `3b8722ef...565e9`) was written before the first evaluation and the
  evaluation checks it. Decisions 2026-03-01 to 2026-09-30 are protected from predictive evaluation and
  model selection. This is not a claim that nobody has seen 2026 information: the data work inspected
  its coverage.
- **LIMITATION (consulted periods):** earlier projects inspected BTC daily history through 2026-02, so
  the development folds are not unseen. Only the holdout and prospective logging after the freeze are.

## Baselines (VERIFIED, with INFERENCE where stated)

Refit per fold on train only; calibration order as specified. The temperature (fit on the calibration
window) and the thresholds (quantiles of calibration scores, no outcomes) are frozen before scoring.

- Primary label, N = 100, non-overlapping episodes: mean log loss by horizon (7 / 14 / 28 d):
  B1 1.054 / 1.061 / 1.063; B2 1.075 / 1.090 / 1.127; B3 raw 1.047 / 1.053 / 1.068; B3 calibrated
  1.063 / 1.080 / 1.097. **INFERENCE:** the temperature fit on the calibration window did not carry
  over to the test window (calibrated is worse than raw), and B2 is worse than the unconditional B1.
  Both are reported as they are.
- **B2 as a selector carries no within-date information.** Every coin of a date shares one regime, so
  a B2 call selects all coins of a date or none: its realised coverage is 60% at a 10% target and its
  paired lift over the date-matched UP rate is exactly 0 (VERIFIED, by construction).
- B3 at 10% coverage (calibrated), paired lift over the date-matched UP rate, 95% interval:
  7 d N=100 +1.9 pp [0.8, 2.9]; 14 d N=100 +1.5 pp [0.3, 2.8]; 28 d N=100 +0.7 pp [-1.4, 2.8]
  (`INSUFFICIENT_EVIDENCE`). Across the 18 primary B3 cells, 10 are `LIFT_DETECTED` and 8
  `INSUFFICIENT_EVIDENCE` (all 18 B2 cells are `INSUFFICIENT_EVIDENCE`); none is
  `NEGATIVE_LIFT_DETECTED`. **LIMITATION:** these are 18 looks at one
  split with overlapping universes (N=50 is inside N=100) and consulted periods, so they are not 18
  independent confirmations. `experiment_registry.jsonl` counts **42** entries, which P5 inherits.
- Against B2's predicted UP probability on the same rows, the practical lift is positive but mostly
  within its intervals (7 d N=100 at 10%: +2.5 pp).
- Daily metrics are reported and labelled overlapping; the block length sensitivity (14, 56) and all
  h start offsets are stored for every cell.

## Power (VERIFIED)

- Under the conditional null (same number of random eligible rows per date, 1,000 replicates per cell),
  the paired-lift test rejects in **4.3% to 6.7%** of cells' replicates (two-sided), inside [2%, 9%].
  **Method note:** a percentile bootstrap interval was anti-conservative (up to 10%, outside bounds in
  one cell). Every interval in `evaluation_v1` is therefore the point estimate +- 1.96 bootstrap standard
  errors; the check was re-run with that interval.
- Against B2's predicted UP probability as the comparator, the same null rejects in 0.0% of replicates in
  every cell: B2 is close to calibrated on average, so its miscalibration alone produces no spurious lift
  here (T77 shows the effect on a fixture where B2 is badly miscalibrated).
- **Smallest detectable paired lift (80% power, two-sided 0.05):** 1.2 to 1.9 pp at 7 days (N=100),
  1.4 to 2.5 pp at 14 days, 2.2 to 3.8 pp at 28 days; larger for N=50 (up to 5.3 pp at 28 days and 5%
  coverage). Effective independent observations are about 40 to 180 per cell. A lift smaller than the
  figure for its cell is `INSUFFICIENT_EVIDENCE`, not model failure (`power_plain_language.md`).
- **RECOMMENDATION:** P5 should plan around the 14 and 28 day horizons only if it expects lifts of
  2 to 4 pp or more; the 7-day horizon has the most power. P5 should also count its own looks against
  the registry.

## Limitations

Baselines are a ruler; early dates are `INSUFFICIENT_HISTORY` so evidence starts in 2022-07; the
`PRICE_DISPUTED` list covers only P3b-3 and P3b-4 days; rows are UNSCREENED; no portfolio, cost or
economic evaluation exists (P4b).

## P4a.1: closure before commit

**Single endpoint rule (VERIFIED).** `valuation.label_endpoint_v2` is now the only implementation;
`labels.py` calls its vectorised core and its private copy is gone; `label_endpoint` (v1) is unchanged
and marked deprecated. T78 reproduces every endpoint hour, price and censoring code of all 708,870 rows
of `labels_v1`, and a rebuild gives the identical content hash. Contract:
`artifacts/p4a/P4_DATA_CONTRACT_P4A.md`.

**Protocol amendment (VERIFIED, recorded in the registry).** `evaluation_v1 -> evaluation_v1.1`:
percentile bootstrap -> point +- 1.96 bootstrap standard errors. Trigger: the conditional-null
false-positive rate was above 9% under percentile intervals. **Correction to the P4a text above, which
said one cell:** three cells were out of bounds (h14/N100/20% coverage 10.0%, h28/N50/10% 9.4%,
h28/N100/20% 9.2%); the standard-error interval gives 4.3%-6.7% everywhere. **Chronology, stated
plainly:** real-data results *had* already been computed with percentile intervals (a full first
evaluation, and one earlier single-cell run) before the switch. The method was chosen by re-running only
the null experiment (random selections) for both interval types; no real-data interval was compared to
choose it. **Rule from now on:** an interval method may change only in response to null-calibration
evidence, never to real-data results. `evaluation_v1.1` is frozen for P5's primary evaluation.

**MDE consistency (VERIFIED; `mde_consistency.csv`).** The paired SE of the lift is 2.6 to 10.3 times
smaller than the SE of the selected precision against a fixed base rate (the unpaired SE). Pairing
works because the UP rate moves strongly from date to date with the market; the date-matched
comparator subtracts that shared movement, which the unpaired statistic cannot, so the small MDEs
(1.2-3.8 pp) are consistent with 40-180 effective observations. The 2.8 x SE cross-check is within 15%
of the injection MDE in 12 of 18 cells. **Flagged (INFERENCE only, not investigated further):** six
cells where 2.8 x SE exceeds the injection MDE by 16%-32% (h7/N50/20%, h7/N100/20%, h14/N100/5%,
h28/N50/10%, h28/N50/20%, h28/N100/20%), and three with |skewness| > 0.5 where a +-1.96 SE interval may
have poor coverage (h7/N50/5% 0.62, h28/N50/10% 0.55, h28/N100/5% 0.77). The injection MDE stays
authoritative.

**Absolute numbers, B3 at 10% coverage (VERIFIED; `absolute_numbers.csv`).** Fraction of selected UP
calls that were actually UP under the 2% / 0.5 sigma threshold, with the date-matched rate and the
unconditional UP rate of all eligible rows in brackets: 7 d 29.8% (28.0%, 23.4%); 14 d 30.6% (29.1%,
22.9%); 28 d 21.5% (20.8%, 20.1%) for N=100, and 28.9%, 31.7%, 25.2% for N=50. Class shares of eligible
rows are about 20-24% UP, 45-47% SIDEWAYS and 29-35% DOWN. So at these settings roughly 70-79% of
selected UP calls were not UP.

**Disputed-row sensitivity (VERIFIED; `disputed_sensitivity.csv`).** All 143 excluded rows lie in
2020-02 to 2021-12, before the first test quarter (2022-07), so including them in test scoring changes
nothing by construction (0 rows). The informative run includes them in train, selection and calibration:
the largest precision change in any cell is 0.1 pp, the lift changes by at most 0.1 pp, and **no
classification changes**.

**X-versus-B3 harness (VERIFIED; `xvsb3_validation.json`).** Equal-skill null (two independent noisy
copies of the B3 score, noise sd = 1.0 x the score sd, declared in advance): the controlled comparison
rejects in 5.4% of 1,000 replicates and the sign-flip permutation check in 3.9%, both inside 2%-9%. B3
against itself gives exactly 0 with a zero-width interval. A random-within-date selector against B3 is
reported as power: B3's advantage is detected in 37.8% of replicates in the primary cell. Demonstration
with B2 as X (no within-date information) at 14 d / N=100 / 10%: controlled difference -1.7 pp
(`NEGATIVE_LIFT_DETECTED`); natural policy: B2 covers 61% of rows against 21% for B3, precision 19.0%
against 30.6%, and 14 dates are selected only by B2 and 20 only by B3.

**P5 gate, pre-registered (`p5_gate_v1.json`).** Primary comparison: 14 days, N = 100, 10% target
coverage; other horizons do not move this choice. Primary test: a model must beat B3 in the controlled
comparison after a Bonferroni correction using the registry count (42 configuration entries plus 1
amendment at this freeze, plus P5's own); the natural-policy result is co-primary evidence. Secondary:
7 and 28 days, N = 50, other coverages. B2 stays a regime and timing diagnostic only.
