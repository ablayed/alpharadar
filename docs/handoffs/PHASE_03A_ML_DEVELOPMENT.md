# Phase 3A-ML: calibrated breakout abstention, development only

**Objective:** Can a small classifier skip low-quality entries better than cash and the
unchanged breakout after costs and approval delay? This is separate from the frozen
Jan–Mar 2027 Phase 3A primary and from P5C. It cannot promote models or submit orders.

## Fixed design before opening this spike

- **Inputs:** Local, cached public Phase 2 spot archives for TAO/PENDLE/SOL/AAVE,
  June–December 2024 plus the January 1, 2025 boundary mark. Verify exchange checksum
  and published Phase 2 SHA-256 for all 32 archives. No network option; no Phase 2
  Jan–Jun 2026, P5C or prospective data. Read only the January 1 opening into the
  replay, not January's later prices.
- **Examples:** Only eligible Phase 2 4-hour breakout decisions. Five features from
  already-closed bars: breakout distance, 4- and 24-hour log returns, hourly realized
  volatility, and log quote volume. No prediction from the current open or future data.
- **Labels:** Positive if a standalone simulated entry at the next hourly open after
  one extra hour (in addition to Phase 2's structural one-hour lag) has positive net
  return. Original 2%/4% stop/target and 24-hour maximum holding, hourly opens only;
  both sides charged at 15 bps. The label ignores whether another position is already
  open; the portfolio replay still enforces original occupancy.
- **Chronology:** Outcome-free decision cutoff (strict 27h purge, covering all label
  and stress horizons) before each boundary. Train expansion from July 1 up to the
  purge ahead of the final 21-day calibration window; calibrate only on that trailing
  window, stopping before the purge ahead of October, November or December tests.
  No fold tuning or test labels used in fit/calibration; no entry in the final 27h of
  each test month for any strategy. If any fold lacks ≥50/15 per train sample/class,
  ≥20/8 per calibration sample/class or ≥20/5 per test sample/class, report
  insufficient evidence and fit nothing.
- **Models:** Standardized logistic regression (C=1), shallow LightGBM (depth 2,
  3 leaves, 40 iterations, 1 CPU thread), seed 7301, each with a separate sigmoid
  calibration on past scores. No model search, no threshold sweep. Score a breakout
  only when calibrated probability ≥0.55. Baseline calibration predictor: training
  class prevalence. Report fold and pooled out-of-fold Brier scores and 10-bin ECE.
- **Replay:** Same permitted decisions, portfolio sizing, execution rules and calendar
  per fold for cash, unchanged breakout and each model. 15/35 bps each side crossed
  with 0/1/2h additional delay; flat monthly resets. Compare both benchmarks and all
  four leave-one-asset-out variants at 15 bps/+1h and 35 bps/+2h. No selection of assets
  or offsets from this development sample. Hourly-open approximations cannot establish
  a 15-minute executable fill. No empirical result until the cache and folds pass.
- **Stop rule:** Do not extend the method if either model has fewer than 25 completed
  test trades, does not improve pooled Brier over prevalence, fails either benchmark
  at primary or stress assumptions, or loses the primary edge when any asset is
  removed. Even passing all diagnostics on reused data is not promotion evidence:
  lock a separate forward protocol before collecting independent outcomes.

## Run and verify

```sh
python -m pip install scikit-learn==1.7.2 lightgbm==4.6.0
python -m scripts.research.phase3a_ml --cache .local/phase3a-dev-cache --output .local/phase3a-ml.json
```

The cache is the one created by the separate known-data rehearsal. Keep private
scratch files out of the repository. Missing or invalid data produces an explicit
preflight result; the CLI does not silently acquire substitute data. Synthetic tests
check chronology, net-return labeling, calibration and CPU predictions for both models.
