# P3b-2: top-100 hourly history, verified partial sessions, corporate actions

Branch `phase/p3b2-hourly` from the P3b-1 commit `f061930`. Local only, nothing committed.
Evidence: `artifacts/p3b2/` (verdict, preflight, categories, resolution, coverage, cross-check,
corporate actions, universe diff, extra spells, quarantine breakdown).

**Scope of the claim.** This data supports historical-coverage and temporal-integrity claims only.
It is **not** an unbiased backtest, and nothing here is a predictive or economic claim.

## Verdict

**status PASSED_WITH_LIMITATIONS**: download, reconciliation PASSED_WITH_LIMITATIONS; universe v2 PASSED.
Budget: **520,373,723 bytes of the 650 MB cap** (pre-flight estimate 528.3 MB, limit 600 MiB), 30,471
requests, 0 objects changed since the inventory. Tests: 340 passed, the same 4 known failures before
and after (`test_llm` + 3 in `test_verdict_gate`, technical debt).

## Plan and download (VERIFIED)

The N=100 spell plan recomputed from the committed inventory and `universe_membership_v1` has the same
SHA-256 as the committed section (`6034a9dc...`), so the run proceeded. 15,281 spell files + 3
reconciliation 1h files (9 of the 12 reconcilable months were already spell files) + 1 `1m` upper bound.
Concurrent download (4 workers, 5 req/s limiter, byte reservations) verified every object against its
official checksum; 15,232 fetched, 50 already present, 0 missing.

## `partial_session_policy_v1` (VERIFIED)

A shortened candle is reconciled against the next finer interval (1d against 1h, 1h against 1m; a 1d
candle under one hour against 1m). It needs an on-grid open, `close+1` on the finer grid, all other rows
valid, complete checksum-verified finer bars, exact OHLC and trade count, volumes within 1e-9. The 24
files quarantined in P3b-1, categorised from their rows (`quarantine_categories.csv`): 15
mid-series, 3 terminal sub-hour, 2 negative-volume, 4 other. Outcome (`quarantine_resolution.csv`):
**13 RECOVERED** (12 against 1h; LUNA 2022-05 against 1m), **11 STILL_QUARANTINED**. Two `1m` months
were fetched, each with its recorded reason (1.56 MB): LUNAUSDT 2022-05 (a 40-minute 1d candle) and
FTTUSDT 2022-11 (a 30-minute 1h candle in the crash month, now reconciled).
The 11 that stay: FTT-1d 2022-11 and VEN-1d 2018-07 (close off the hour grid), the final months of
BCC/NPXS/VEN (off-grid, sub-hour), BTT 2019-01/02 (negative volume, never clamped) and KLAY 2024-10
(final row closes before it opens). Nothing was clamped or repaired.

## LIMITATION: 1,273 symbol-months are absent from the hourly price source

**1,273 of 15,281 spell files (8.3%, 289 symbols) stay quarantined**, about 926,000 hours:
2017 47%, 2018 17%, 2019 7%, 2020 24%, **2021 32%**, 2022 0%, 2023 8.5%, 2024-2026 0%. This includes
BTCUSDT 2017-12 .. 2018-02 (the 2,160-hour gap in `coverage.json`).
**VERIFIED cause:** exchange halt markers. Of 1,116 shortened rows, 1,115 close off the minute grid
and 416 carry zero trades. Example: 1INCH 2021-02-11 03:00 is a zero-trade candle closed at 03:40:53.799
followed by a missing hour; 2021-08-13 01:00 holds 4,471 trades but closes at 01:59:59.000 before four
missing hours. The brief's rule needs `close+1` on the finer grid, so these cannot be reconciled, and
the whole month stays quarantined, taking its valid trades with it.
**RECOMMENDATION (decision needed, not taken):** a halt-marker rule (accept a candle that ends early
when the finer bars up to its close match and the next candle opens after the gap), or a per-row
quarantine instead of per-file, would recover most of these months. P4 must not treat the hourly source
as continuous until this is decided.

## Coverage and crash windows (VERIFIED)

658 spell windows: 10,942,467 hours expected (first to last candle in each window), 10,075,189 present,
867,278 missing (includes the quarantined months), 2,132 gap runs. Gaps are never filled.
- **LUNAUSDT 2022-05:** 307 hours present; one gap of 437 h: last trade before **2022-05-13 00:00**,
  first after **2022-05-31 06:00** (halt). The 1d candle of the same month is recovered.
- **FTTUSDT 2022-11:** 341 hours present, 0 missing inside, first 2022-11-01 00:00, **last 2022-11-15
  04:00** (the series ends there); the shortened 30-minute candle reconciled against 1m.
Rows kept: 10,076,702 hourly rows in `candles_1h_v2`, 303 in `candles_1d_recovered`; two builds gave
identical dataset hashes and 14,026 identical file manifests.

## Integrity cross-check, 1h vs official 1d (VERIFIED)

418,661 complete days compared; **337 (0.08%) differ**: open 104, high 7, low 6, close 2, volume /
quote volume / trade count 233 each. Example: 1INCHUSDT 2021-01-21, trade count 63,150 vs 63,141,
volume relative error 8.7e-5. 42 resampled days have no official row. **INFERENCE:** the Binance
archives themselves disagree on a few days; reported, not fixed.

## Universe v2 (VERIFIED)

`universe_membership_v2` (v1 and `exclusions_v2` untouched) differs from v1 in **12 rows**: 10 from
recovered months in the trailing window, 2 displaced. Top-50 and top-100 membership are unchanged; at
N=150 COCOS enters and NULS leaves in 2021-03. N=100 needs no extra spells; N=150 would add 4,715 files
(152.8 MB) relative to the N=100 plan (`v2_extra_spells.json`, not downloaded). T41 holds for v2.

## Corporate actions (VERIFIED dates, LIMITATION on evidence)

All three Binance pages returned HTTP 202 (WAF), so each is `URL_SUPPLIED_BY_REVIEWER`. Dates come
from the archives' own timestamps (1d granularity); series stay separate.

| Event | Ratio | Result from the archives |
|---|---|---|
| VEN to VET (2018-07) | 1 : 100 | **overlap 2,073.6 h**: VET listed 2018-07-25, VEN's last candle 2018-10-19 |
| NPXS to PUNDIX (2021-04) | 1,000 : 1 | **interruption 91.6 h** (last NPXS candle 2021-04-05 04:22, PUNDIX from 2021-04-09) |
| BCC to BCHABC + BCHSV (2018-11) | 1 : 1 + 1 | **overlap 99 h**: successors from 2018-11-16, BCC last candle 2018-11-20 |

For VEN and BCC the successors traded alongside the old symbol, so "no trading during the interruption"
applies only to NPXS. `corporate_action_candidates.csv` lists 1,285 coincidences (review only, never
linked).

## Limitations

Halt-marker months absent (above); evidence pages unfetched; rank is from daily data; UNSCREENED rows;
registry sources tagged `URL_FROM_SEARCH_RESULT_ONLY` remain unverified.
