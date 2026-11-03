# P4 data contract: P3b-2 addendum

Extends `artifacts/p3a/P4_DATA_CONTRACT.md` and `artifacts/p3b1/P4_DATA_CONTRACT_P3B1.md`; both still
apply and are unchanged. This addendum adds the hourly price source, the generalised partial-candle
policy and corporate actions.

## `candles_1h_v2` is the price source for P4 labels

- Official 1h archives for the per-spell windows of the top-100 point-in-time universe
  (`universe_membership_v1` spell plan, reproduced bit-for-bit before download), plus the 1h months
  needed to reconcile quarantined 1d files. `candles-v2` columns plus `reconciled_against`.
- Hours missing from the archive (halts, outages, delisting gaps) are **gaps**. They are listed in the
  gap ledger and in `coverage.json` and are **never filled, interpolated, clamped or forward-filled**.
  P4 must treat a missing hour as "no trade".
- Availability follows `availability_v1`: a bar is known at `close_time + 15 minutes`.
- `candles_1h_v2` and `candles_1d_archive` are different sources. The 1h-resampled day and the official
  1d row were cross-checked (`hourly_daily_crosscheck.json`); mismatches are reported, never fixed.

## `partial_session_policy_v1` (generalises `terminal_candle_policy_v1`)

A shortened candle, mid-series or terminal, is reconciled against the **next finer interval**: 1d against
1h, 1h against 1m. A 1d candle shorter than one hour is reconciled against 1m. It is accepted only if
its open is on its own interval's grid, `close + 1` is on the finer grid, every other row of the file
passes unchanged validation, the finer bars inside `[open, close]` are complete and checksum-verified,
OHLC and trade count match exactly and volumes match within 1e-9 relative. Otherwise the file stays
quarantined (`PARTIAL_UNVERIFIABLE`, `PARTIAL_MISMATCH`). Negative volumes, a close before the open and
off-grid closes are never repaired.

Flags and fields: `PARTIAL_SESSION_CANDLE` (mid-series) and `PARTIAL_TERMINAL_CANDLE` (last row of the
last archive), `duration_ms`, `reconciled_against` (`1h` or `1m`).

| Use | Policy |
|---|---|
| Daily features; returns used as training observations | **Excluded** |
| Daily completeness, universe ranking, resample cross-check | **Excluded** |
| Lifecycle evidence | Included, flagged |
| Economic diagnostics (exposure through a halt) | Included, valued from the **real trades only**; no fill is assumed during a halt, and none at or after the previous complete bar without separate evidence |

The terminal valuation rules of the P3a contract (three pre-declared scenarios, never drop the move
from the last complete bar to the terminal price) are unchanged.

**No future knowledge.** Whether an interruption later proved temporary or terminal
(`retrospective_label` in `quarantine_resolution.csv`) is a retrospective dataset label only. It must
never reach eligibility, features or any decision made at an earlier date. Test T41 holds this for
membership.

## Corporate actions (lifecycle, never stitched)

`corporate_actions.csv` records `TOKEN_SWAP` (VEN to VET, NPXS to PUNDIX) and `FORK_DISTRIBUTION`
(BCC to BCHABC + BCHSV) with the stated ratio, the old series' last candle, the successors' first
candles and the interruption span, all derived from the archive's own timestamps (1d granularity).
Each carries an `evidence_status`: `FETCHED` only if the announcement page was retrieved with its key
terms, otherwise `URL_SUPPLIED_BY_REVIEWER` (Binance pages are often WAF-blocked).

- Series stay separate. A holding that passes through an event receives the stated ratio of the
  successor(s) (`usage.convert_holding`): 1 VEN becomes 100 VET, 1,000 NPXS become 1 PUNDIX, 1 BCC becomes
  1 BCHABC + 1 BCHSV. **No trading is assumed during the interruption.**
- `corporate_action_candidates.csv` lists ended series whose last candle falls within 14 days of a new
  symbol's first candle. It is a review list only and never links series.

## Universe v2

`universe_membership_v2` (new file; v1 and `exclusions_v2` are untouched) adds the recovered 1d months.
Only their complete days count. `universe_v1_to_v2_diff.csv` gives every change and its cause.
`v2_extra_spells.json` prices (but does not download) any extra 1h files v2 would need.

## Limits of the claims

The data supports historical-coverage and temporal-integrity claims only. It is **not** an unbiased
backtest: ranking uses daily data, quarantined months remain absent, and no predictive or economic
claim is made.
