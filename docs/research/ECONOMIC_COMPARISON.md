# AlphaRadar economic comparison v0

Synthetic-only local exploration. Nothing in this change runs the public
pilot, submits an order, changes strategy selection, reads locked data or
reopens an existing paper trial.

## Preserve the original comparators

P4b source identity `658ee0f187b4e2cd16d590c6f04207c27ee63f44`:
`src/research/economics/policies.py`, `market.py`, `run.py`, `sim.py`
and `src/research/targets/panel.py`. BTC-TREND uses reference price > SMA200;
BTC-50/200 uses SMA50 > SMA200. The switch makes decisions Mondays at
00:15 UTC. Daily reference is the close of the previous 23:00 UTC-open
hourly bar, falling back to the 22:00 UTC-open bar. Both means use full
windows, the slow window requires all 200 references, and the data source
loader requests 260 days of warm-up. The original policy requests all
available cash subject to the native liquidity, cash and minimum-size
constraints; this is not equivalent to a one-clip minute replay.
This phase verifies a synthetic signal witness, not bit-level NumPy parity
or economics under the original simulator. Minute fixtures never silently shorten the warm-up,
change the clock or substitute a one-clip proxy for either benchmark.

## Hypotheses, not promoted signals

Compare turnover, fees/slippage and downside under the same observable
quotes. A slower cost-hurdle momentum policy may avoid trading movements
too small to cover friction; do not assume this is why five EWMA decisions
lost money. Volatility gating is a separate ablation. Record every variant,
including failures/null coverage. Shadow results are opportunity witnesses
conditional on eligible inputs, not a hindsight-selected optimum.

Reproduction: run `python -B -m src.research.p62 --synthetic-comparison`
and `python -B -m src.research.p62 --synthetic-intelligence` from the isolated
worktree. The frozen 19-frame comparison tape retained all six executable
variants: cash (0.00), 0.001 BTC hold (-1.58), 0.002 BTC hold (-3.16), EWMA
(-0.56), cost-aware momentum (-3.00), and volatility-filtered momentum
(-1.96), in fictional USDT. Both original weekly benchmarks were unavailable.
No ranking of real strategy quality follows from the fixture. Shadow gaps
are individual, one-frame comparisons; do not aggregate them into a
compounding portfolio return.

- [Liu, Tsyvinski and Wu](https://www.nber.org/papers/w25882): cross-sectional
  crypto momentum motivates a simple competing factor, not a proven
  five-asset, short-horizon edge.
- [Gu, Kelly and Xiu](https://doi.org/10.1093/rfs/hhaa009): trends, liquidity and
  volatility motivate transparent predictors; equity evidence is not crypto
  evidence. Use logistic/quantile or tree baselines before adding deep models.
- [Kronos preprint](https://arxiv.org/abs/2508.02739): OHLCV foundation-model
  forecasting is a challenger only after provenance and pretraining-window
  checks. Compare calibration and net incremental performance against
  persistence/EWMA and tree baselines before adoption. Report negatives.
- [Chronos-2 preprint](https://arxiv.org/abs/2510.15821): alternate
  probabilistic challenger with cross-series covariates. Start with
  timestamped 4h return quantiles, compare against a rolling empirical
  quantile baseline on pinball loss and coverage, then use an unchanged
  cost-aware action rule to test incremental value. Freeze model revision
  and verify dated training provenance first.
- Reinforcement learning stays deferred for signal selection until the
  execution model and costs have stronger economic evidence. A possible
  first ablation is exposure management with identical forecast inputs,
  compared against fixed exposure and a transparent volatility cap.

## Next public-data request (not approved here)

One supervised BTC comparison, at most 12 decision cycles / 15 minutes,
using credential-free Bitget closed spot candles and top-of-book. Separate
fictional 1,000 USDT accounts on the same recorded observations. Start with
cash, named BTC clip buy-and-hold, current EWMA, cost-aware momentum with/without
the volatility gate, and frozen forecast-abstention shadow. Retain missing,
stale, gap, execution-ineligible and non-forecast abstentions in the output.
No new provider, future data, lock access, trial relaunch, continuous operation,
real orders, or inference about economic value from this small witness.
Use monitorable cycle/time caps, ledger reconciliation and no catch-up decisions.
Longer-horizon radar sampling is a distinct read-only proposal; the native
legacy benchmarks need separate permitted warm-up data and checks before
claiming any comparable P&L.

## Approved supervised capture entry point

Run only from a clean verified commit and with a 900-second process watchdog:
`python -B -m src.research.p62 --supervised-btc-comparison --comparison-commit SHA`.
The directory is reserved exclusively and must never be replaced to get
a second session. The frozen manifest precedes the first network request.
Keep all capture files ignored and local. `--verify-btc-comparison` is an
offline integrity and deterministic replay check; it does not start a session.
