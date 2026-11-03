# P4 data contract: P3b-4 addendum

Extends the P3a, P3b-1, P3b-2 and P3b-3 contracts (all still apply and are unchanged). This addendum
fixes the hourly price source, how exchange-wide invalid observations are represented, and how
`PRICE_DISPUTED` days must be treated.

## Price source: `candles_1h_v4`

`candles_1h_v4` = `candles_1h_v3` + the rows recovered by `systemic_row_defect_policy_v1`. It is the
price source for P4 labels. `candles_1h_v2` and `candles_1h_v3` are frozen and unchanged.

- Bars are complete intervals, or shortened rows that reconciled against finer official bars
  (`PARTIAL_SESSION_CANDLE`), exactly as in v3.
- Hours missing from the table are gaps (`gap_ledger_v4.csv`) and are never filled, interpolated,
  clamped, forward-filled or stitched.
- Partial observations (`candles_1h_partial_observations`) are unchanged: never bars.

## `SYSTEMIC_INVALID_OBSERVATION` gaps

A hard-invariant row is excluded on its own, instead of quarantining its file, only when all of these
hold, computed from the stored files themselves (nothing is hardcoded):

1. the same defect type occurs at the same exact normalised open timestamp in at least `K` (default 20)
   distinct symbols' files;
2. the defective rows of the file are exactly the rows carrying such a signature, at most 2;
3. after exclusion the remaining rows are monotonic, on the grid and non-overlapping, so the valid rows
   next to the excluded one pass every invariant and come from the same source file and hash.

The signature is matched on the timestamp, never on a row index. The evidence status is
`SYSTEMIC_INVALID_OBSERVATION`. **It may be an archive defect or a real exchange-wide disruption; the
data cannot tell which, and P4 must not assume either.** Idiosyncratic defects (no signature, below `K`,
more than 2 rows, or any other defect in the file) keep the whole file quarantined.

- The excluded row is stored **unaltered** in `candles_1h_rejected_rows` with its raw CSV fields, the
  source file and SHA-256, the defect type, the signature id and the evidence status.
- Its uncertain interval is the span from its `open_time` to the larger of its `close_time` and its slot
  end. Every hour touched by that interval is a gap, even when the slot is nominally one hour. The
  interval is listed in `gap_ledger_v4.csv` (kind `SYSTEMIC_INVALID_OBSERVATION`, `count` = hours, the
  `MISSING_BARS` entries for the same hours are a by-product, do not add them).
- If the excluded row overlaps the next row, both valid neighbours stay in v4. A bar whose hour lies
  inside an uncertain interval is a valid bar on its own interval, but P4 must treat the hours of the
  interval as no-trade for fills, and a label endpoint or as-of mark that falls inside the interval is
  handled as an endpoint inside a gap.
- Valuation rules of the P3b-3 addendum apply unchanged (as-of state is the last price, `STALE` while in
  a gap; retrospective results include the first trade after the reopening; no fill in a gap; stops
  execute at the first available trade after the reopening; returns across a gap are `gap_return`s).

## `PRICE_DISPUTED`

Days where the hourly-derived open, high, low or close disagrees with the official 1d row, and the
disagreement is not explained by adding a partial observation or rejected row to the hourly sum, are
listed in `price_disputed_days.csv` and stored in the data table `price_disputed_days` with quality flag
`PRICE_DISPUTED`.

**In the primary evaluation no label endpoint and no as-of mark may fall on a `PRICE_DISPUTED` day.**
Such days may be included only in a declared sensitivity run. Volume and trade-count mismatches are
reported in `mismatch_breakdown.json` but are not by themselves `PRICE_DISPUTED`.

## Label censoring and portfolio simulation

Label censoring applies to forecast evaluation only. Portfolio simulation keeps every position through gaps, censored periods and series ends, and books its eventual observed or terminal-scenario outcome.

Reference implementation: `valuation.position_outcome` (tested in T62). A position is never closed by an
imaginary fill inside a gap or a rejected row and never disappears; when no later observation exists the
result is `TERMINAL_SCENARIO_REQUIRED` and the simulation must declare its terminal scenario.

## Frozen and unchanged

`candles_1h_v2`, `candles_1h_v3`, `candles_1h_partial_observations`, `universe_membership_v1/v2`,
`exclusions_v2` and all committed artifacts are unchanged (see `frozen_inputs.json` and the verdict).
Universe ranking uses the 1d archive, so v4 does not affect membership.
