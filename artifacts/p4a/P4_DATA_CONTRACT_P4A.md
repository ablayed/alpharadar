# P4 data contract: P4a addendum

Extends the P3a to P3b-4 contracts, which all still apply.

## One endpoint rule: `label_endpoint_v2`

`src/research/history/valuation.label_endpoint_v2` (vectorised core `endpoint_slots_v2`) is the **single
rule** for a label endpoint. P4b (portfolio simulation) and P5 (models) must use it and must not
re-implement it. `label_endpoint` (v1) stays only because committed tests use it and is deprecated.

- Decision at t = D 00:15 UTC. Under `availability_v1` the latest usable bar opens at D-1 23:00, so the
  endpoint of horizon h is the close of the last canonical bar at hour slot `24*(d+h) - 1`. The bar that
  opens at D+h 00:00 is still in progress and is never the endpoint.
- Staleness is counted in whole missing hour slots between the endpoint bar and that slot. More than G
  (24) -> `CENSORED_BY_GAP`. No bar at or after the slot -> `CENSORED_END_OF_SERIES`. A slot after the
  last complete data -> `IMMATURE`. A censored endpoint has no price; nothing is filled or stitched.
- T78 checks that this function reproduces every endpoint hour, price and censoring code of all
  708,870 rows of `labels_v1`.
- Label censoring applies to forecast evaluation only. Portfolio simulation keeps every position
  through gaps, censored periods and series ends, and books its eventual observed or terminal-scenario
  outcome (`valuation.position_outcome`).

## Eligibility, quality, labels, folds

- `asof_eligible` uses only information at t: universe membership, a fresh reference bar (the exact bar
  or the one before it), 91 contiguous daily reference prices and 200 days of BTC history. Reason codes:
  `ELIGIBLE`, `STALE_INPUT`, `INSUFFICIENT_HISTORY`.
- `evaluation_quality` is retrospective and never feeds eligibility, inputs or selection:
  `OK`, `REFERENCE_PRICE_DISPUTED`, `ENDPOINT_PRICE_DISPUTED`. Primary scoring uses `OK` rows only; a
  declared sensitivity run includes the others.
- `label_spec_v1`: primary theta = max(0.02, 0.5 * sigma_past * sqrt(h)); registered secondary k = 0.25
  (reported, never used to pick a winner). Class codes DOWN 0, SIDEWAYS 1, UP 2.
- `split_protocol_v1`: 36/6/3/3 months, one-quarter step, last 29 days of every partition dropped, the
  holdout 2026-03-01 to 2026-09-30 is `HOLDOUT_LOCKED`. The locked file is readable only with
  `--open-holdout` and a reason, and each access is logged.

## Intervals and the protocol amendment

`evaluation_v1.1` (point +- 1.96 moving-block-bootstrap standard errors, block 28 days, sensitivity 14
and 56) is the method for P5's primary evaluation. It replaced percentile intervals during P4a after the
conditional-null check showed false-positive rates above 9% in three cells; the amendment is recorded in
`experiment_registry.jsonl` (`PROTOCOL_AMENDMENT`), including that real-data results had already been
computed before the switch. **An interval method may change only in response to null-calibration
evidence, never to real-data results.**

## Comparing a model X with B3 (`compare_v1`) and the P5 gate

`evaluation/compare.py` runs two comparisons and reports both: the controlled selection (same number of
coins per date, difference in selected-UP precision) and the natural policy (own frozen thresholds,
including dates selected by only one selector). It was validated with an equal-skill null (two noisy
copies of the B3 score), a sign-flip permutation check, the identity case and a power check
(`xvsb3_validation.json`). The gate is pre-registered in `p5_gate_v1.json`: primary comparison 14 days,
N = 100, 10% coverage; primary test = beat B3 in the controlled comparison after a Bonferroni
correction using the registry count; natural policy is co-primary evidence; B2 is a regime and timing
diagnostic only.

## Frozen and unchanged

Every committed dataset, universe, registry and artifact is unchanged. `labels_v1` was rebuilt after the
endpoint refactor and its content hash is identical.
