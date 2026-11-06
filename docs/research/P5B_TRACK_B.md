# P5B — Track B: six registered BTC/ETH/USDT-cash allocation candidates

**Status: EXPLORATORY.** Track B was designed after P4b, and the 2022-07-01..2025-12-31 development period had been consulted before. Nothing below is evidence of a profitable trading edge. Instruments remain `UNSCREENED`: no asset or strategy is certified as compliant with Islamic-finance requirements. The protected holdout (2026-03-01..2026-09-30) was not read, scored, traded or reported.

## Headline

`artifacts/p5b/headline_table.csv` (development period, 2,000 USDT start, P4b primary costs: 0.80% taker + 15 bp slippage per side, `portfolio_sim_v1.2`).

| | Total net return | CAGR | Max drawdown | Volatility | Sharpe (rf 0) | B13 vs BTC-TREND (95% interval) | Trading cost (USDT) |
|---|---|---|---|---|---|---|---|
| **TB1 (selected under B14)** | +98.82% | 21.65% | 46.10% | 38.3% | 0.70 | −0.0003 (−0.0013 to +0.0008) | 531 |
| BTC-TREND (primary comparator) | +99.02% | 21.68% | 46.10% | 38.4% | 0.70 | — | 532 |
| BH-BTC | +327.80% | 51.36% | 35.43% | 48.1% | 1.10 | +0.218 (−0.075 to +0.512) | 19 |

B13 is the annualised mean paired daily net log-return difference against BTC-TREND (not total return and not CAGR).

**VERIFIED — plain answers to the registered questions**

- TB1 did **not** beat BTC-TREND on net return: 98.82% against 99.02%, a gap of −0.20 percentage points (final equity 3,976 against 3,980 USDT).
- TB1 did **not** improve BTC-TREND's drawdown: both are 46.10% (difference 0.0).
- TB1 did **not** beat simply holding BTC: it gave up 228.98 percentage points of return against BH-BTC (98.82% against 327.80%) and its drawdown was 10.7 points *worse* (46.10% against 35.43%). There is no drawdown improvement to set against that sacrifice, so the registered Track B objective is not met in any economic sense.
- TB1 was selected only because B14 is mechanical: among the four eligible candidates (TB1, TB2, TB3, TB5) it has the highest B13, and that B13 is −0.0003, i.e. indistinguishable from zero. A positive B13 would not by itself have shown economic superiority; here it is not even positive.

## What was built

All code is in `src/research/p5b/`; the frozen simulator, features, labels, folds and protocols are untouched (243 frozen files re-hashed before and after: no change).

- `data.py` BTC/ETH views from frozen `features_v1`/`labels_v1`; REL inputs from the shared as-of daily reference. `models.py` per-fold TB2 (logistic), TB3 (LightGBM, binary), shared REL (ridge), selection-only tau, full-calendar forecasts incl. the purge tail.
- `engine.py` a target-weight policy on the unchanged simulator: Monday targets, 25-point band on one pre-trade snapshot of executed weights, 12-round-trip cap per asset per UTC year counted from actual fills, accounting replay.
- `stats.py` B13 with a 14-day moving-block bootstrap (1,000 replicates, seed 20260303) on the contiguous daily equity axis; B14 mechanical selection. `run.py`, `baseline.py`, `final.py`, `verify.py`, `report.py`, `audit.py`, `clarify.py`.
- Registered before any result: `protocol_clarification_v1.json` (B1–B15, I1–I20) and `protocol_clarification_v2.json` (adds I21–I23, below). No frozen protocol text was changed.

## Results by candidate (all EXPLORATORY)

| Candidate | Net return | Max DD | B13 [95% interval] | Reference p | Avg BTC / ETH / cash | Cost (USDT) | Round trips | Eligible (B14) |
|---|---|---|---|---|---|---|---|---|
| TB1 | +98.8% | 46.1% | −0.0003 [−0.0013, 0.0008] | 0.705 | 66.5% / 0 / 33.5% | 531 | 8 | yes (selected) |
| TB2 | +34.4% | 32.0% | −0.112 [−0.436, 0.213] | 0.750 | 53.8% / 0 / 46.2% | 192 | 4 | yes |
| TB3 | −12.5% | 41.2% | −0.234 [−0.645, 0.176] | 0.869 | 39.6% / 0 / 60.4% | 520 | 12 | yes |
| TB4 | −26.5% | 66.2% | −0.284 [−0.709, 0.140] | 0.905 | 19.9% / 33.9% / 46.2% | 515 | 13 | no: drawdown above BTC-TREND + 5 points (51.1%) |
| TB5 | −6.7% | 41.4% | −0.216 [−0.664, 0.232] | 0.828 | 23.2% / 16.4% / 60.4% | 938 | 20 | yes |
| TB6 | +13.1% | 70.4% | −0.161 [−0.464, 0.141] | 0.852 | 20.7% / 45.9% / 33.4% | 870 | 17 | no: drawdown above 51.1% |

Reference benchmarks on the same calendar: BTC-50/200 +100.17% (max DD 32.92%, B13 +0.0016), Cash 0%, EXPO-MATCH-CAUSAL per candidate, and RANDOM-TIMING (below). No candidate was `DEGENERATE`; none was blocked by the round-trip cap (0 blocked orders, at most 6 round trips in any asset-year). P-values are reference information only; they did not enter selection.

- **VERIFIED:** every candidate's B13 interval contains zero and every candidate's B13 is ≤ 0.
- **VERIFIED:** TB1's yearly returns equal BTC-TREND's (2023 +69.5%, 2024 +30.1%, 2025 −9.9% against −9.8%; cash in 2022). The 60-day volatility cap was below 1 on only 12 of 122 risk-on Mondays (lowest weight 0.865), and the 25-point band meant it rarely traded.
- **VERIFIED:** the ETH substitution lowered results: TB4/TB6 held ETH on 62 of 99 and 84 of 122 risky Mondays and finished below TB2/TB1 respectively, with 66% and 70% drawdowns.
- **VERIFIED:** RANDOM-TIMING (1,000 seeds `[20260402, 2, seed]`, matched to each candidate's Monday exposure rate and (asset, weight) pool; achieved mean exposure 0.37–0.63 against 0.40–0.67 for the candidates): TB1's +98.8% sits at the 85.7th percentile of the random net returns (random mean +35.5%, 5th–95th −44.7% to +148.7%); TB2 79.5th, TB3 58.9th, TB4 72.4th, TB5 80.9th, TB6 89.9th. Random timing trades far more (38–71 round trips on average against 4–20), so this is a descriptive comparison, not a registered test.

## Deviations, failed attempts and findings during the run

- **VERIFIED — I21 (registered as clarification v2 before any candidate result existed):** the first real-data fit failed because `features_v1` volume features are mostly missing for BTC before 2022. A TB2 fold with no usable two-class complete-case train rows or no complete-case selection row cannot freeze tau and abstains (cash), the convention P5A used for empty complete-case threshold rows. TB2/TB4 abstained in folds 0, 1 and 2 (test windows 2022-07 to 2023-04); fold 3 had scores on only 9% of days; folds 4 and 5 produced near-constant high P(DOWN) (SD ≤ 0.008) so never fell below tau. TB2/TB4 therefore held **no** risky position before 2024 and 51 Mondays were cash only because no score existed.
- **VERIFIED:** TB3 early stopping chose a single tree in folds 4, 5, 8 and 10; folds 4, 5 and 10 have test-window SD below 1e-4 (3 of 14 folds). The registered DEGENERATE test, applied to the pooled purged test window and all trees, did not trigger (pooled SD 0.092; no tree below 2 leaves).
- **VERIFIED:** the REL ridge predicted ETH-minus-BTC above the 3.8% switch on 59.7% of days (mean prediction +6.1%).
- **Failed or superseded runs, kept in the registry:** `p5b-baseline-reproduction-v1` failed (my Monday-only check wrongly applied to BH-BTC's first-day buy; check made optional, rerun as v2). `p5b-final-prefit-TB1-v1` was superseded by v2 because the policy file omitted the 60-day volatility window. The full-suite run caught two further problems that were fixed: an LF-writer rule violated by `integrity.py`, and `test_t113_registry_budget_and_hash_guards` (copies the live registry and assumed no Track B registrations; the test helper now excludes candidate registrations — test code only).
- **LIMITATION:** the dependency audit (H1) did not detect the early-year volume-feature missingness; it counted missing features only inside the development calendar (90 days, 13 Mondays).

## Validation

- **VERIFIED:** BTC-TREND, BTC-50/200 and BH-BTC reproduce the P4b v1 daily equity curves to ≤ 1.8e-12 USDT and the v1.2 final equities exactly; BTC-TREND expressed as target weights is identical in equity and fills to the P4b policy (`baseline_reproduction.json`).
- **VERIFIED:** from the saved fills, cash was recomputed exactly (zero error), cash and holdings never negative, slippage and fee applied once per fill, every fill at or after 24D+1 of a Monday decision, equity = cash + marked holdings; B13 and its bootstrap SE recomputed independently (`verification_checks.json`).
- **VERIFIED:** a second full run (1,000 random-timing seeds included) reproduced all 13 output files byte for byte.
- **VERIFIED:** B6 — stored `rel_outcome` equals the as-of log ratio exactly (max difference 0.0, 2,926 rows, tolerance 1e-12). The 1,280-day calendar matches P5A.
- Tests T131–T143 plus engine/stat units are in `tests/research/test_p5b_*.py` (43 tests). See the verdict for the full-suite, Ruff and mypy results.

## Final pre-holdout fit (B15)

TB1 needs no fitted model; `artifacts/p5b/final/` holds the frozen trading-policy parameters and a hashed manifest (windows train 2022-05-01..2025-04-30, selection 2025-05-01..2025-10-31, calibration 2025-11-01..2026-01-31 with 29-day terminal purges; latest label maturity 2026-01-30, before 2026-03-01). No holdout prediction or metric exists. LightGBM models, had any been needed, are stored as strings inside LF JSON because `.gitattributes` has no rule for `artifacts/p5b/final/*.txt`.

## Limitations

- **LIMITATION:** one 3.5-year sample dominated by a single BTC cycle; daily decisions with 28-day labels give far fewer independent observations than rows (about 1,067 per fold), and 14 folds share overlapping history.
- **LIMITATION:** costs are scenario fees plus fixed slippage, with no spread or depth data; capital is 2,000 USDT; the last equity mark is 2026-01-01, the as-of mark after the final decision day (P4b convention).
- **LIMITATION:** the TB2/TB4 results reflect the registered complete-case rule meeting sparse early features, not a finding about the DOWN signal; the REL model is not shown to be predictive.
- **INFERENCE:** on this sample the trend and volatility-target rules behave like BTC-TREND, which itself trailed buy-and-hold on return and drawdown; the 25-point band and the 0.6 volatility target rarely changed positions.

## Recommendations

- **RECOMMENDATION:** treat TB1's selection as a bookkeeping outcome of the mechanical rule, not a positive result. If the holdout is ever opened, hypothesis B (TB1 against BTC-TREND) compares two nearly identical policies and has almost no power to find a benefit; whether to keep it is a decision for the holdout-protocol owner and needs separate, explicit authorisation. This block did not rewrite the frozen two-hypothesis plan.
- **RECOMMENDATION:** report BH-BTC alongside any future trend candidate; here it dominated on return, Sharpe and drawdown.
- **RECOMMENDATION:** if TB2-style models are revisited, decide beforehand how to handle sparse early volume features; do that in a new registered block, not by editing this one.

## Post-review notes

- **LIMITATION:** `p5b-final-prefit-TB1-v1` outputs (manifest `6958f1ad...`, policy `071fe5dc...`) were overwritten in place by v2; only their hashes survive in the registry. v2 (manifest `c5f32cfd...`, policy `7d544388...`) is authoritative.
- **LIMITATION:** I21 (clarification v2) is a documented deviation adopted after the first real-data fit exposed missing volume features, registered before any performance result. It was not specified before data inspection.
- **INFERENCE:** BTC-50/200 matched BTC-TREND's return (+100.2%) with a 32.9% max drawdown, lower than BH-BTC's 35.4%. Not a registered comparison; candidate for a future pre-registered block, not a substitute comparator.

