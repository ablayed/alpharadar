# Frozen exploratory strategy screen, iteration 1

This module has no data loader. Run only on synthetic or expressly approved,
quality-gated historical observations. A result is not a confirmation.

- Separate 1,000 USDT simulated sleeves for cash, frozen first-opportunity
  five-way equal-weight static hold, and each rule. Every target is at most 16%
  per asset and 80% total; valuation drift can differ from targets. Each rule
  has a dynamic equal-weight comparison basket scaled to its contemporaneous planned
  total target. That comparator deliberately removes selection, not timing;
  its realized exposure may differ and is reported, including maximum and cap breaches.
- Q2/Q3/Q4 2025 are stand-alone evaluation folds with expanding development
  boundary January 1. The fixed rules do not fit model parameters. Each fold
  starts cash; 25 contiguous hours form features. Exposure is sampled every
  four hours plus the fixed end-minus-two-hours opening reference, so no
  final close withheld by the availability cutoff is needed.
  No opening-range proxy for the original P4 BTC-TREND or BTC-50/200 is provided.
- At each UTC quarter-since-hour decision (00:15, 04:15, etc.), a bar's
  close and quote volume must have cleared a 15 minute availability lag.
  Trade at the next hourly open only, size from prior close and cap by 0.1%
  of prior-hour quote volume. A missing observed open never gets an inferred
  fill; missing one-symbol feature history pauses the whole rank cohort.
  Marks require exact opens for all held symbols. Terminal net-liquidation
  fees are modeled, not booked fills. Gapped marks can understate drawdown.
- Signals: positive 4h or 24h return exceeding twice the base one-way cost;
  top two positive 24h returns; 4h reversal exceeding twice base cost only
  when 24h return remains nonnegative; and 24h momentum filtered by positive
  BTC 24h return plus at most 2% standard deviation of BTC hourly returns.
  Cost hurdle is fixed across friction scenarios.
- One-way fee plus combined friction assumptions are 20/35/60 bps for BTC/ETH
  and 30/60/110 bps for the others. Fixed synthetic allocations use no same-bar
  realized volume, no spread estimates from candle ranges, no tax/leverage.
  Gross uses the same simulated fills without cost attribution; it is not a
  separately reoptimized frictionless portfolio. Cost assumptions are stress
  scenarios, not executed Binance or Bitget fees, depth or fill probability.
- Report all folds, cash, passive comparisons, target and realized exposure,
  turnover, paid friction, terminal exit friction, missing marks, failed or
  capacity-limited execution and abstention counts. A terminal mark failure
  leaves economic comparisons unavailable; any marked drawdown is descriptive
  and assumes no unobserved drawdown between sampled marks. Exposures and
  diagnostics are not evidence of generalization beyond this selected cohort.
