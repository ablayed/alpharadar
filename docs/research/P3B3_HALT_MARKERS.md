# P3b-3: row-level halt markers, recovered hourly months

Branch `phase/p3b3-halt-markers` from the P3b-2 commit `276056a`. Local only, nothing committed, **no
network used**: every affected file was already stored in quarantine. Evidence: `artifacts/p3b3/`.

**Scope of the claim.** Historical-coverage and temporal-integrity claims only. This is not an unbiased
backtest, and nothing here is a predictive or economic claim.

## Verdict

**status PASSED_WITH_LIMITATIONS.** `universe_membership_v1/v2`, `candles_1h_v2`, `exclusions_v2` and every
committed artifact are unchanged (hash snapshot taken before the build, compared after; `git diff` against
HEAD is empty). Tests: 363 passed, the same 4 known failures before and after.
Baseline note: the first baseline run showed 5 failures, because three files I created in P3b-2 had CRLF
line endings in the working tree and my own T44 check flagged them. Converting those working copies to LF
(content identical to the committed blobs) restored the expected 4; the first run is kept at
`.tmp/p3b3_baseline_tests_first_run.txt`.

## `row_quarantine_policy_v1` (VERIFIED)

File-level quarantine stays for checksum or ZIP/CSV faults, wrong columns, non-numeric fields,
conflicting duplicates and any hard invariant in any row (OHLC, negative volume or trades, close before
open, open off the grid, duration beyond the interval, overlap with the next row). A *shortened* row that
passes all of them is handled alone: kept if it reconciles under `partial_session_policy_v1`, otherwise
written with every raw field to `candles_1h_partial_observations` (`PARTIAL_UNRECONCILED`,
`close_offset_ms`, `zero_trade`, `next_open_gap_hours`, `halt_inference`). A shortened row is real recorded
trading, not proof of a halt; `halt_inference` is a label. The other rows of the file enter
`candles_1h_v3`; hours after an observation are gaps and are never filled.

## Result (VERIFIED)

Re-evaluated from stored bytes: **1,274 hourly files** (the 1,273 spell files plus the hourly ones among
the 11 earlier residuals). **1,066 RECOVERED_WITH_MARKERS, 208 STILL_QUARANTINED.**
- **760,825 complete hours recovered** (`candles_1h_v3` = 10,076,702 + 760,825 = 10,837,527 rows), and
  **1,067 partial observations preserved** (416 with zero trades, 889 followed by a gap).
- Recovered symbol-months by year: 2017: 6, 2018: 24, 2019: 41, 2020: 186, 2021: 607, 2023: 202.
- Two builds were identical: same dataset hashes, 0 partitions rewritten on the second, 1,068 manifests
  byte-identical.
- The 8 **daily** defects are kept apart and unchanged (`daily_defects_unchanged.csv`); the hourly
  policy is never applied to daily archives.

## Residual quarantine: 208 files (VERIFIED)

All violate a hard invariant, so the policy keeps them whole: `CLOSE_BEFORE_OPEN` 164 (2020-12, the
same row index, 495, in about 160 symbols' files), `DURATION_EXCEEDS_INTERVAL + OVERLAPS_NEXT_ROW` 36
(2021-12, row 557), `OPEN_OFF_GRID + OVERLAPS_NEXT_ROW` 6 (2018-02), `DURATION_EXCEEDS_INTERVAL` 2
(BTC/ETH 2017-09). By year: 2017: 2, 2018: 6, 2020: 164, 2021: 36. **INFERENCE:** the same row index across
many symbols points to exchange-wide defects in the archive at fixed times (about 2020-12-21 and
2021-12-24, from the row index), not to halts. **RECOMMENDATION (decision needed, not taken):** these are
single defective rows inside otherwise valid months; a per-row rule for hard invariants would recover up to
200 more months, but the brief keeps them at file level, so I did not.

## Coverage and continuity (VERIFIED)

- **BTCUSDT 2017-12 .. 2018-02:** coverage **0% before, 68.75% after** (1,485 of 2,160 hours); 2018-02
  remains absent (`OPEN_OFF_GRID`).
- **LUNAUSDT 2022-05:** 307 hours present, one 437-hour gap (last trade 2022-05-13 00:00, first after
  2022-05-31 06:00); unchanged from v2. **FTTUSDT 2022-11:** 341 hours, first 11-01 00:00, last 11-15 04:00.
- **Gaps** (missing-hour runs between consecutive rows), within a month: 1 h 598, 2-3 h 1,165, 4-6 h 443,
  7-24 h 138, 25-72 h 1, over 72 h 7; across months over 72 h: 365. Inside recovered months: 1 h 265,
  2-3 h 613, 4-6 h 415, 7-24 h 17, over 72 h 20.

## Correction to P3b-2: FTTUSDT does not end (VERIFIED)

The inventory answers it, no network needed. FTTUSDT has 1d and 1h archives from **2023-09 through
2026-10 (38 months each)**; the archive has no files for 2022-12 .. 2023-08. The P3b-2 statement that the
series "ends" on 2022-11-15 is wrong: it was a nine-month absence. None of those months is quarantined: all
38 daily months and the 21 hourly months inside spell windows are verified locally; 17 hourly months lie
outside the spell windows and were not downloaded. P3b-2 files are untouched.

## Integrity cross-check on recovered months (VERIFIED, LIMITATION)

30,512 complete UTC days from recovered months compared with the official 1d row: **341 differ (1.12%)**,
about 14 times the P3b-2 baseline of 0.08%. Fields: volume, quote volume and trade count 331 each, taker
volumes 329, close 21, open 10, low 5, high 3. **INFERENCE:** these are halt-affected months, where the sum
of hourly bars and the daily row can disagree around outages. Nothing was fixed.

## Selection diagnostic (informational; LIMITATION on power)

Were the dropped months stress periods? Overall, recovered symbol-months look more extreme than the rest:
mean max drawdown 0.393 vs 0.318, mean absolute monthly return 0.325 vs 0.266, mean contiguous-hour RMS
return 0.0184 vs 0.0132, 1.23 gap returns per month vs 0.07. **INFERENCE:** halts cluster in turbulent
calendar months. The same-calendar-month comparison, however, rests on only **10 matched calendar months
with 45 comparator symbol-months**, because exchange-wide halts hit nearly every asset in the same month.
There the recovered months are not more extreme: top-decile drawdown share 10.1% (n=1,053) vs 15.6%
(n=45), contiguous RMS difference -0.013, absolute return difference -0.069. The evidence is therefore
inconclusive on within-month selection, and file-level quarantine would still have removed stress-heavy
calendar months from the sample.

## Gap-aware valuation (VERIFIED by T51)

`valuation.py` and `P4_DATA_CONTRACT_P3B3.md`: as-of marks are the last price at or before t, `STALE` with
their age, never the reopening price; retrospective results include the first trade after reopening; no
fill in a gap; a stop triggered in a gap executes at the first trade after reopening; an endpoint inside a
gap longer than G is `CENSORED_BY_GAP`; returns across gaps are `gap_return` and stay out of contiguous
volatility. The `retrospective_label` value is now `SERIES_CONTINUES_AFTER_EVENT`.

## Limitations

208 hourly months remain absent (systematic hard-invariant defects); observations are not bars;
recovered months show a higher official-vs-hourly mismatch rate; the selection diagnostic has low power;
rows are UNSCREENED.
