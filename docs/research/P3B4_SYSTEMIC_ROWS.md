# P3b-4: exchange-wide row defects, `candles_1h_v4`

Branch `phase/p3b4-systemic-rows` from the P3b-3 commit `375d567`. Local only, nothing committed,
**no network used**: every affected file was already stored in quarantine. Evidence: `artifacts/p3b4/`.

**Scope of the claim.** Historical-coverage and temporal-integrity claims only. This is not an unbiased
backtest, and nothing here is a predictive or economic claim.

## Verdict

**status PASSED_WITH_LIMITATIONS.** `candles_1h_v2`, `candles_1h_v3`, the partial observations, both
universes, `exclusions_v2` and every committed artifact are unchanged (hash snapshot taken before the
build and compared after; `git diff` against HEAD is empty). Tests: 385 passed, the same 4 known failures
before and after (363 passed before; 22 new tests T54-T62). No step is incomplete.

## `systemic_row_defect_policy_v1` (VERIFIED)

A hard-invariant row is excluded on its own, rather than quarantining its file, only if (1) the same
defect type sits at the same exact normalised open timestamp in at least K = 20 distinct symbols' files,
(2) the defective rows of the file are exactly such rows, at most 2, and (3) the remainder is monotonic,
on the grid and non-overlapping. The match is on the timestamp, never on a row index. The signatures are
computed from the 208 residual files themselves; nothing is hardcoded.

**Signatures found: 268, of which 3 qualify** (`signatures.json` lists every one with its symbols):

| Signature | Open time (UTC) | Defect | Symbols |
|---|---|---|---|
| `SIG-1608559200000-CLOSE_BEFORE_OPEN` | 2020-12-21 14:00 | close time 12.6 min before open (all 164 raw rows have 0 volume and 0 trades) | 164 |
| `SIG-1640318400000-DURATION_EXCEEDS_INTERVAL` | 2021-12-24 04:00 | close 36 ms into the next hour (all 36 raw rows have trades) | 36 |
| `SIG-1640318400000-OVERLAPS_NEXT_ROW` | 2021-12-24 04:00 | same row overlaps the next one | 36 |

The other 265 have one symbol each, except BTC and ETH 2017-09 (two). The 2018-02 off-grid opens carry a
different millisecond in every file, and each of those six files has 43 defective rows.

**INFERENCE:** a defect that recurs at one exact instant across 36 to 164 symbols is exchange-wide at
that instant. The data cannot say whether it is an archive defect or a real exchange-wide disruption, and
both are possible. The evidence status is `SYSTEMIC_INVALID_OBSERVATION`, nothing more.

## Result (VERIFIED)

Of the 208 residual hourly files: **200 `RECOVERED_SYSTEMIC`, 8 `STILL_QUARANTINED`**
(`systemic_resolution.csv`, with the reason per file).

- **146,729 complete hours recovered** into `candles_1h_v4` (10,837,527 + 146,729 = 10,984,256 rows).
  By year: 2020: 120,305 (164 files), 2021: 26,424 (36 files); 2017 and 2018: 0.
- **200 rows rejected**, stored unaltered in `candles_1h_rejected_rows` (raw CSV fields, source file and
  SHA-256, defect type, signature id, evidence status, uncertain interval).
- **236 uncertain hours** in the gap ledger (`gap_ledger_v4.csv`, kind `SYSTEMIC_INVALID_OBSERVATION`):
  164 in 2020 (one hour each) and 72 in 2021 (two hours each, because the row's close lies past its slot).
  The `MISSING_BARS` entries for the same hours are a by-product; do not add them.
- **Still quarantined, 8:** `TOO_MANY_DEFECTIVE_ROWS` 6 (2018-02, 43 defective rows each),
  `NO_SYSTEMIC_SIGNATURE` 2 (BTC and ETH 2017-09, 2 symbols). The 8 daily defects (BTT, KLAY and others) are daily archives and stay untouched; the synthetic tests T57 pin that
  idiosyncratic defects stay file-level.
- No recovered file contained a shortened row, so no new partial observations arose.
- Two builds were identical: same dataset hashes (`candles_1h_v4 = 01ee6e75...18f4`, rejected rows
  `9eaa5af2...473a`), 0 partitions rewritten on the second.

## Cross-check of the recovered days (VERIFIED, reported separately)

Complete UTC days of the recovered months against the official 1d row:

| Cohort | Days compared | Mismatching | Rate |
|---|---|---|---|
| P3b-2 baseline (v2) | 418,661 | 337 | 0.08% |
| P3b-3 recovered (re-run here) | 30,512 | 341 | 1.12% |
| **P3b-4 recovered** | **5,784** | **49** | **0.85%** |

The P3b-3 figures reproduce exactly. Nothing was fixed.

## Mismatch breakdown (VERIFIED; diagnostic only)

Categories: (a) same UTC day as a partial observation or rejected row, (b) a missing hour in the previous
or next UTC day, (c) neither. All 390 mismatching days are in `mismatch_days.csv`.

- **(a) is empty.** A complete day cannot contain an observation or rejected row, so the "halt-day
  accounting" explanation does not apply to the mismatching complete days. (b): 58 + 22 days; (c):
  283 + 27 days (P3b-3 + P3b-4).
- **Volume and trade-count only: 304 of 341 (P3b-3) and 43 of 49 (P3b-4) days.** In all of them the
  hourly sum is **below** the official 1d value (never above).
- **Price fields (open, high, low, close): 37 days (P3b-3) and 6 days (P3b-4).** Close 24, open 10,
  low 8, high 5 field mismatches; median relative difference 0.5%, maximum 2.1%.
- **The excess is concentrated in time.** 278 of the 341 P3b-3 days fall on four UTC dates
  (2021-04-23: 156; 2021-12-25: 54; 2021-12-26: 46; 2021-12-27: 22), and 44 of the 49 P3b-4 days on
  2021-12-25 to 12-27. **INFERENCE:** the volume excess looks like under-counted hourly trading around
  a few exchange-wide events rather than scattered noise; the archive cannot say why.
- **Accounting test** on days made complete by adding the row (days that the cross-check skips):
  - observation days: 175 testable, **152 explained exactly** by adding the row's volume and trades,
    23 not (1 with a price mismatch), 888 not testable because other hours are missing;
  - rejected-row days: 36 testable, **23 explained exactly**, 13 not (none with a price mismatch),
    164 not testable (other hours missing, all on 2020-12-21).
- **Answer to the question asked:** the volume excess is mostly accounting around specific event dates
  and is volume-only, but it is **not** the same-day halt accounting of category (a). The price
  disagreement is small and scattered (44 days; 35 of the 47 field rows are in December 2021), is **not** explained by
  any accounting available here, and is therefore kept apart as `PRICE_DISPUTED`.

## `PRICE_DISPUTED` (VERIFIED)

`price_disputed_days.csv` and the data table `price_disputed_days` hold **47 field rows on 44 days**
(category a: 2, b: 7, c: 38; cohorts P3b-3 39, P3b-4 6, observation days 2), each with the hourly-derived
and official values and the absolute and relative difference. The P4 addendum states that in the primary
evaluation no label endpoint and no as-of mark may fall on such a day; a declared sensitivity run may
include them.

## Gap-aware valuation (VERIFIED by T62)

`valuation.position_outcome`: a position held across a gap or rejected row is never closed by an
imaginary fill and never disappears. Its retrospective result is the first observed trade after the gap
even when the forecasting label is `CENSORED_BY_GAP`; with no later observation it returns
`TERMINAL_SCENARIO_REQUIRED`. The contract rule is in `P4_DATA_CONTRACT_P3B4.md`, word for word.

## Limitations

8 hourly months remain absent; 236 uncertain hours are gaps; an overlapping excluded row leaves its valid
neighbours in place, so P4 must treat the interval as no-trade; the mismatch breakdown covers the P3b-3
and P3b-4 months only (the 337 P3b-2 baseline days are not reclassified); the category (b) test is a
coarse neighbouring-day rule; rows are UNSCREENED.
