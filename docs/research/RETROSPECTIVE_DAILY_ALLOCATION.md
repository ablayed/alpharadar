# Frozen retrospective daily allocation ablation

This is a new trading-allocation mechanism on the same previously consulted,
explicitly approved 2025 paths. It is not confirmatory and cannot promote a
policy. No parameter search or change after observing these outputs.

**Question:** does moving more slowly towards the same target improve
after-cost outcomes, not just reduce market exposure? [Gârleanu and
Pedersen](https://www.nber.org/papers/w15205) motivate partial adjustment
under transaction costs. Their framework is not implemented here; this
experiment uses fixed, transparent proxies with no fitted parameters.

- Every variant uses the same 24h momentum signal (registered ex-ante base
  round-trip threshold), same decisions at daily 00:15 UTC and subsequent
  01:00 open references. Daily cadence matches the signal lookback instead
  of re-trading largely overlapping signals; cadence is not tuned or itself
  ablated here. Input must be contiguous and available with 15m lag.
- Instant target is the control: 16% of equity per qualifying asset, at most
  80% total. Partial adjusts halfway from current risk weight to target.
  Persistence adopts each on/off state only after two consecutive daily
  confirmations (invalid days break the streak, do not force liquidation).
  Penalty soft-thresholds target change by four times the fixed base one-way
  cost (1.4 or 2.4 percentage points): the illustrative tracking objective
  0.5 × squared weight deviation plus that coefficient × absolute turnover.
  Combined uses persistence, then penalty, then partial adjustment. All
  proposed weights are clipped to the same caps; realised exposure can
  drift between marks or differ after limited execution.
- Equal initial 1,000 USDT, long-only, same Q2–Q4 reset boundaries,
  terminal reference and execution data. Evaluate all variants under the
  three existing named modeled cost scenarios; schedule and forecast hurdle
  do not depend on cost scenario. Gross order cap is 0.1% of prior
  observable hourly quote volume; no later volume decides fills.
- Controls: cash, one-time static five-asset equal-weight at first valid
  decision, and a separate equal-weight control for each variant with the
  same planned total exposures. Exposure matching is on planned weights,
  not a guarantee of equal executed exposure or market beta.
- Report every variant/fold, net of modeled execution and terminal friction,
  alongside turnover, mean/max exposure, drawdown, coverage, event counts
  and the three controls. Improvements in net P&L may be explained by
  exposure or delayed entries. Limit interpretation to this cohort and
  retrospective sample; next step must be separately approved.

The runner rechecks the approved CSV through the pinned existing gate and
identical qualified evidence before handing the strategy any in-memory
observations. Output contains aggregate diagnostics only and remains ignored.
