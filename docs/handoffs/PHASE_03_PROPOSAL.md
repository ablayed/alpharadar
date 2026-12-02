# Phase 3 proposal: earn each layer of complexity
Status: protocol proposal; no new strategy experiment run. Research is local CPU
only. Do not access any separate project's protected holdout or modify its registry.

## What we learned
The Phase 2 four-asset historical comparison found that cash beat all three
rules in the locked January-June 2026 window after modeled costs. Relative
momentum traded 451 times and was especially cost-sensitive. That window
is now seen; never reuse it to validate parameters chosen afterward.

## Phase 3A: lower turnover and calibrated abstention
- Question: does a no-trade band or slower decision cadence help a fixed
  reference rule after costs, and does a small calibrated supervised model add value?
- Before opening a new evaluation window, register assets, source checksums,
  time boundaries, execution assumptions, and one primary comparison. Freeze
  all thresholds using development data only. Use a separate truly unseen
  window or prospectively collect quotes. If neither exists, report inconclusive.
- Compare cash, a passive exposure comparator, the fixed price-only rule,
  the same rule with a transaction-cost-aware no-trade band, calibrated
  regularized logistic regression, and then LightGBM.
- Use past-only features such as trailing returns, volatility, volume and
  spread where genuinely observed. Predict probability of clearing
  round-trip costs rather than nominal up/down. Check calibration by period.
  Use purged chronological splits wherever training labels overlap validation.
- Use next eligible executable observations, explicit fees/spread/slippage,
  and a logged or stressed approval delay. Report net return, turnover,
  max marked drawdown, committed versus passed entries, calibration, and
  uncertainty via time-block resampling. Show per-asset and calendar-period
  results. Count failed trials to avoid cherry-picking.
- Gate: keep cash as the fallback. Do not progress on an in-sample win alone,
  on thin evidence, or if the advantage vanishes under cost stress.

## Phase 3B: events as an incremental signal
Collect first-seen timestamps for source-linked, deduplicated official news.
Keep rumors separate and store raw provenance. Compare price-only versus
price-plus-events on the same forward data; do not pay for historical social
feeds before showing incremental value. Agent output is evidence, not an order.

## Phase 3C: reinforcement learning as a decision challenger
RL has a reason to exist only where position, cooldown and switching costs
make today's decision depend on yesterday's. Compare a small discrete
flat/hold/exit policy against the same calibrated signal with fixed sizing and
no-trade rules. Keep all risk limits outside the policy. Test several seeds,
unseen regimes and pessimistic fill assumptions. Show whether RL improves
the same after-cost outcome, not just a reward it was trained to maximize.
No deep policy, GPU or paid training until the simpler comparison warrants it.

## Hosting is independent
Any deployment is paper-only and never promotes a research result to a live
signal. An isolated pilot must not poll a token that another deployment may
be polling. No account secrets, brokerage integration or order execution.

## Sources
- [Novy-Marx and Velikov: turnover and trading costs](https://www.nber.org/papers/w20721)
- [Bailey et al.: probability of backtest overfitting](https://escholarship.org/uc/item/4w1110bb)
- [FinRL-Meta: benchmark and environment design](https://papers.neurips.cc/paper_files/paper/2022/file/0bf54b80686d2c4dc0808c2e98d430f7-Paper-Datasets_and_Benchmarks.pdf)
- [Moody and Saffell: direct reinforcement in trading](https://pubmed.ncbi.nlm.nih.gov/18249919/)
