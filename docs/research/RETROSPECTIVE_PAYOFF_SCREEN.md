# Conditional net payoff and downside — retrospective 2025

Frozen analytical experiment, not a live order path or a portfolio return.
The previously consulted 2025 development results motivated this experiment;
significance, profitable-edge and forward-performance claims are out of scope.

- Same five approved markets, 15-minute availability delay, Q2–Q4
  expanding folds, candidate features (4h and 24h returns, 24h hourly
  return volatility) and 100-USDT one-day round trips as the prior screen.
  Exclude labels touching train/test endpoints and price gaps. Train-only
  feature and target scaling for the regularized linear pair. No fold
  sees data from a later fold; models are not re-fit on evaluation days.
- Target is net base-friction payoff, not likelihood of going up. Compare
  pooled trailing empirical mean and 20th percentile, conditional
  symbol-specific trailing estimates with a pooled fallback below 15 prior
  eligible cases, regularized linear mean and
  pinball heads, and optional locally installed LightGBM mean/quantile heads
  with depth 2, four leaves, 32 trees each, one CPU thread and fixed seed.
  The trailing window is 60 calendar days, re-frozen before each evaluation
  fold; it does not re-fit on the evaluation tape. A missing booster is
  explicit; do not install it to complete a run.
- Once per day, choose the maximum forecast mean among candidates with
  mean > 0 and q20 >= -2 USDT, stable symbol tie-break. No threshold search,
  filtering by unknown exit, or retrying another name after an execution
  failure. Reuse the fixed 0.1%-of-prior-volume participation rule and prior
  bar volume caps; this remains an open-price stress proxy, not actual fills.
- Report cash, mean MAE/RMSE, lower quantile pinball loss and observed
  strict-below frequency, scored/unknown coverage, actions, unresolved exits,
  completed gross/net/friction/turnover and adverse completed outcome across
  the original low/base/stress execution scenarios. Missing exits are not zero.
  Pair losses by date and symbol, averaging within each UTC date before
  reporting descriptive cross-date means/medians. Expected gains/losses and
  profit frequency use the matched trailing outcomes for empirical models
  and centered training-residual shifts for learned means (not calibrated).
  A separately labelled forced-pick diagnostic ranks on every candidate day,
  ignoring action thresholds; report all failure counts. Compare each chosen
  policy or forced pick with a same-day, same-notional BTC reference only
  when both trips complete; no replacement asset. Report paired and uncovered
  counts separately from cash and unpaired observations.
  An aggregate of separately sized completed trips is not portfolio equity,
  realized portfolio risk or a guarantee that capital was always available.
  An exit-only cash-curve diagnostic does not substitute for marked drawdown.
- Preserving every tested variant matters. A model cannot be promoted merely
  for having smaller forecast error, or for one favorable period.
