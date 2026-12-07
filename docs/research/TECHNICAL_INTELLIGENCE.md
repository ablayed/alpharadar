# Technical intelligence — development roadmap

**Purpose.** Describe structure, momentum, volatility and participation from closed,
available bars; aid human judgment, not route orders or mint an alpha score.

- **Local V1:** opt-in research radar on 5/15/60-minute injected bars. Native 5m or
  15m if supplied; no upsampling hourly bars. UTC 1h/4h/daily, Monday UTC weeks,
  and calendar months; older gaps stop warm-up, and a missing latest bucket
  makes the timeframe unavailable. No higher-frame partial bars. A source bar's
  availability cannot be inferred from its close. V1 expects a homogeneous
  source/venue per symbol; no online provider is wired.
- **Feature catalogue:** SMA/EMA, Wilder RSI/ATR/ADX, Stochastic RSI, momentum,
  MACD, Bollinger width/compression, Ichimoku unshifted observable spans,
  Supertrend, rolling typical-price VWAP proxy (not fill-weighted or exchange
  session VWAP), OBV, MFI and volume context. Support/resistance from known
  pivots, confirmed Fibonacci anchors, prior range, breakouts/consolidation,
  divergence, doji/engulfing and double-top/bottom candidates. Labels are
  deliberately deterministic start rules, not exhaustive chart reading.
- **No backdating:** support, Fibonacci, divergence and formations require
  observed confirmation; a radius-two swing can only be reported two
  completed bars after its anchor. Separate candidate from confirmation,
  close from effective availability, and missing from neutral. Guard with
  exact expected slots, late/future observations, independent seed fixtures,
  duplicate rejection, append-only cutoff checks and a no-network CLI smoke.
- **Next:** verify additional commonly interpretable pattern definitions only
  if useful; add optional anchored VWAP only when volume provenance supports
  it. Expose contradictory cross-horizon evidence and an explicit unavailable
  state for catalysts, positioning and forecasts; no inferred confidence from
  missing sources. Sources go into separate evidence families.
- **Research use later:** evaluate chronological, costed, exposure-matched
  group ablations: price/volume baseline → TA families → one independently
  timestamped catalyst/positioning source → forecast increment. Standardize
  using training-only estimates; correlate/group mirrored indicators and align
  causal as-of keys across assets and timeframes. Do not hunt thresholds or
  count RSI/Stoch RSI/MACD agreement as multiple confirmations. Report
  coverage, turnover, cost sensitivity, drawdown, and net results. Reuse
  consumed samples as exploratory only and require separately cleared inputs,
  experiments, promotion and operation.

References: [TA-Lib formula references](https://github.com/TA-Lib/ta-lib/tree/main/ta_codegen/input)
are an implementation cross-check, not a trading endorsement. [Lo, Mamaysky
and Wang](https://www.nber.org/papers/w7613) formalised pattern detection and
tested conditional returns, not this system.
[Hudson and Urquhart](https://doi.org/10.1007/s10479-019-03357-1) found positive
results for some cryptocurrencies but no out-of-sample Bitcoin predictability
in their test. Their result does not clear any feature here for trading.

Verification: run `python -B -m src.research.p62 --synthetic-technical`,
the research unittest suite, and Ruff. Synthetic demonstrations establish
math and causality, not market profitability. No new data access, credentials,
orders, spending, paper promotion, unattended operation or deployment.


### Asset report and reference checks

Run `python -B -m src.research.p62 --synthetic-asset-report` for one fixture.
It separates coverage, trends and trend strength, structure, secondary
momentum/volatility/participation, technical levels and their availability,
market friction, supporting/contradictory conditions and typed synthetic
catalysts. Unavailable positioning, valuation and forecasts stay unavailable.
Nothing computes confidence probabilities or sends orders.

The independent NumPy equations use nonlinear synthetic prefixes to verify
20 equivalent numeric outputs, and verify nine warm-up boundaries. This
is not blanket TA-Lib runtime parity: MACD seeds, flat RSI, OBV origin and
rolling typical-price VWAP conventions can differ. Preserve these contracts
and test external versions only when available without changing dependencies.

### Local milestone evidence

The independently reviewed V1 is deliberately offline. A 120-bar sliding seed
can differ from indefinite-history EMA/OBV conventions; the report exposes its
definition version and first eligible bar. A confirmed historical formation
has no expiry/invalidation semantics and is never an active trade signal.
Downward Fibonacci projections are algebraic: non-positive projections are
not attainable spot levels. Treat aggregate typical-price VWAP as dependent
on the resampling interval. To connect any provider or produce model features
later, require evidence of single-venue/quote provenance for each input series.

A separate synthetic-only uncertain-persistence witness shares the same
causal belief, costs, action grid and downside cap across policies. At 4 bp
one-way, tabular RL trailed the one-step optimizer in all four synthetic
regimes. At 9 bp, the one-step optimizer stayed in cash; multi-period policies
captured some persistent payoffs, but exposure differed and RL lost money in
the noisy and fast-flipping regimes. Preserve the mechanism, not a ranking or
profit claim. Neither the chart indicators nor the simulator is promoted.
