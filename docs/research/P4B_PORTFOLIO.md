# P4b: funded long-only spot portfolio simulator

**Scope.** A source-market simulation on consulted development periods. Binance USDT archive prices
(`candles_1h_v4`) with hypothetical Kraken / Coinbase cost schedules. It is **not** a historical Kraken
or Coinbase result, **not** a strategy approval and **not** financial advice. All amounts are USDT; no GBP
figure is given (no timestamped conversion data). Every trade is tagged `SIMULATION_ONLY_UNSCREENED`.

**Exit condition: a correct, reconciled, reproducible simulator.** A positive return was not required.

## Step 0: gate amendment (written before any simulation)

- **VERIFIED** `artifacts/p4b/p5_gate_v1.1.json` (SHA-256 `67c7aa1f…f174`) was written before any simulation
  and before any P5 artifact existed. `p5_gate_v1.json` is unchanged; its hash is recorded inside v1.1.
- **VERIFIED** Family = P5 candidates on the primary cell (14 d / N=100 / 10%), at most 20, Holm-corrected on
  `p_joint = max(p_controlled, p_natural)` (intersection–union). The 43 P4a registry entries stay visible but
  are outside the family; P4a results remain exploratory. Planning MDE = max(injection MDE, 2.8 × paired SE).
- **VERIFIED** A `PROTOCOL_AMENDMENT` is the second line of `experiment_registry_v2.jsonl` (the first line
  inherits the frozen P4a registry by hash).

## What was built

`src/research/economics/`: `config` (fee schedules, hook), `ledger` (exact-`Decimal` double entry),
`market` (clipped hourly data, as-of marks, causal liquidity), `sim` (orders, expiry, partial fills,
terminal views, corporate actions), `policies`, `signals` (out-of-sample B3), `stats`, `gate`, `audit`,
`run`, `report`. `fit_and_predict` gained an optional `predict_rows` argument; with it unset P4a is unchanged.

- **VERIFIED** B3 forecasts come from the fold whose *test* window contains the date, for **every** date
  2022-07-01…2025-12-31 (1,280), including each quarter's last 29 days. They equal P4a's out-of-sample
  scores exactly on all 86,892 rows both pipelines score. Dates without a forecast: **0**
  (`no_forecast_dates.csv` is header-only).
- **VERIFIED** One continuous portfolio; no reset at fold or quarter boundaries (T98).
- **VERIFIED** The holdout stays locked (access count 0). Bars are loaded only up to 2026-01-01 00:00.

## Reconciliation and reproducibility (VERIFIED)

- Ledger reconciled for every primary policy and all 2,000 RANDOM runs; invariant violations are
  enforced by raising and none occurred.
- Hand audit: 20 seeded random fills plus one full P-B3 trade (22 fills) recomputed from the raw archive
  bars and the fee schedule with plain `Decimal` arithmetic: **22/22 exact matches**, and the trade's cash
  paid / received reconcile exactly.
- A cold re-run reproduces every metric bit-for-bit. Runs: 53 simulations executed + 52 cache hits +
  2,000 RANDOM simulations; wall time about 3.5 minutes. Registry v2: 94 unique entries (92 scenario
  configurations + inherit record + amendment).
- Tests T81–T101: 32 tests; mutation checks confirmed that the gap, expiry, causal-liquidity, as-of-mark,
  stranded-value and fee tests fail when the behaviour is broken.

## Primary results (Kraken entry tier, 15 bps, no delay, terminal (b), 2,000 USDT, 10 USDT/month)

| Policy | Net return | Ann. | Max DD | Fees (USDT) | Closed trades |
|---|---|---|---|---|---|
| P-B3 | −75.2% | −32.8% | −80.1% | 1,001 | 291 |
| P-B3-raw | −71.3% | −30.0% | −77.4% | 1,040 | 290 |
| MOM | −96.7% | −62.2% | −97.2% | 1,007 | 430 |
| BH-BASKET | −33.9% | −11.2% | −71.0% | 351 | 163 |
| BTC-TREND | +99.0% | +21.7% | −46.1% | 448 | 8 |
| BTC-50/200 | +100.2% | +21.9% | −32.9% | 224 | 4 |
| EXPO-MATCH-CAUSAL | +130.4% | +26.9% | −40.8% | 721 | 15 |
| EXPO-MATCH-RETRO (diagnostic, not implementable) | +208.3% | +37.9% | −29.3% | 10 | 0 |
| BH-BTC | +327.8% | +51.4% | −35.4% | 16 | 0 |

- **VERIFIED** P-B3 did **not** beat the benchmarks net of costs. It lost money in this simulation and so did
  every random coin-selection variant (RANDOM mean −71.7% / −74.0%). This is reported plainly and is not a
  P4b failure.
- **VERIFIED** Cost hurdle: round trip ≈ **1.90%** (0.80% taker + 15 bps, per side, twice). P-B3's mean gross
  return per trade (at the bar open, before costs) is **+1.55%**, below the hurdle; mean net return per trade
  −0.36%. Its hit rate is 43.6%; payoff ratio 1.25; worst trade −61.6%.
- **VERIFIED** Paired daily-return differences, P-B3 minus comparator (annualised arithmetic, ±1.96
  block-bootstrap SE, block 28 d): vs MOM +42.5 pp (−20.3, +105.2); vs BTC-TREND −38.9 pp (−105.9, +28.2);
  vs EXPO-MATCH-CAUSAL −43.0 pp (−102.7, +16.6). All three are `INSUFFICIENT_EVIDENCE`: the intervals include
  zero. The sample is 1,280 days of one path and crypto returns are heavy-tailed.
- **VERIFIED** P-B3's percentile: **50.6%** within RANDOM-SAMEDATE (coin selection on its own dates) and
  **61.8%** within RANDOM-TIMING. RANDOM-TIMING minus RANDOM-SAMEDATE: −2.2 pp mean (−3.9, −0.6), i.e. P-B3's
  dates were worth roughly 2 pp over random Mondays. **INFERENCE:** this simulation shows no measurable
  selection value of B3 beyond random coins on the same dates, consistent with the small precision lift in
  P4a. Neither result is an economic claim.
- **VERIFIED** Sensitivities for P-B3 (net return): fee schedule −75.2 / −59.8 / −75.0 / −64.9% (entry tier /
  $10k tier / dynamic / Coinbase); slippage 5 / 15 / 30 bps −72.2 / −75.2 / −79.1%; delay 0 / +1 / +2 days
  −75.2 / −60.0 / −47.4%. The `UNVALIDATED_OPTIMISTIC_MAKER` bound (maker fees on the same fills) gives
  −50.2%; it is a bound, not a result. **INFERENCE:** the delay ordering is not interpretable as an effect;
  it changes which dates are traded in a single lossy path.
- **VERIFIED** Capital (P-B3, terminal (b), 10 USDT/month): net economic P&L −796 / −1,924 / −7,966 /
  −34,605 USDT for 500 / 2,000 / 10,000 / 50,000. Operating costs total 420 USDT over 42 months at 10/month
  and never touch account cash. Full table: `capital_sensitivity.csv`.
- **VERIFIED** P-B3 order events: 21 entry orders expired after a partial fill (the 1% execution-hour volume cap stopped them filling within 24 h; the unfilled part stayed cash), 26 partial fills, 49 orders resized by the causal 7-day liquidity cap, none skipped for minimum size.
- **VERIFIED** Terminal-scenario spread: no primary policy except BH-BASKET holds a stranded asset
  (EOSUSDT, whose series ends in 2025): final equity 1,380 / 1,321 / 1,262 under (a) / (b) / (c).

## Gaps, terminals and named events

- 33 position traces in `gap_terminal_scenarios.csv` (positions touching any missing hour slot, stale mark,
  deferred exit or stranded holding). Outcomes are identical under (a)/(b)/(c) except the one stranded
  holding. The corporate-action table has three events (2018, 2018, 2021), all before the window and all
  `URL_SUPPLIED_BY_REVIEWER`: none is applied and none can credit a successor.
- **LUNA 2022-05:** before the window start; the `LUNAUSDT` series present in the window starts 2022-06-21.
  **INFERENCE** (not established from the archive): it is a relisted token. Several policies traded it
  outside any data gap.
- **FTT 2022-11:** the series has a 311-day gap (2022-11-15…2023-09-22). P-B3, P-B3-raw and MOM held FTTUSDT
  only in 2024-12…2025-03, so no simulated position was held through the collapse gap
  (`named_symbol_check.csv`).

## Limitations

- **LIMITATION** Open positions are marked as-of at the end; no policy is charged final exit costs.
- **LIMITATION** The bar open is a proxy for an executable price (no historical spread or depth). Slippage
  and the 1% volume caps are scenario assumptions; the fill-time cap uses realised volume and is labelled
  `HYPOTHETICAL_FILL_APPROXIMATION`.
- **LIMITATION** Fee schedules come from the task text and were not independently verified (no network);
  the dynamic tier threshold (10,000 USDT of trailing 30-day volume) is an assumption. Account-specific;
  verify before live use. Fees are charged in USDT; no lot size, tick or network fee; USDT depeg not modelled.
- **LIMITATION** Entries can be funded by exits submitted at the same decision and fill only after the
  proceeds exist. The 50% haircut on stranded holdings is a modelling assumption.
- **LIMITATION** The development period was consulted (BTC history through 2026-02 was inspected earlier).
  One historical path cannot establish a strategy. Rows are UNSCREENED.
- **LIMITATION** The spec sections 16–19 were not available in the repository; the task text was followed.

## RECOMMENDATION

Do not trade B3 as specified: after realistic costs it lost money against every benchmark that held
BTC. Treat P4b as validated plumbing for P5. Candidates must improve on B3 through the Holm-on-`p_joint`
gate (`p5_gate_v1.1`) and clear the ≈1.9% round-trip hurdle gross before any economic claim is considered.
