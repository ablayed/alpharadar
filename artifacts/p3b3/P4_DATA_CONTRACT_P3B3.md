# P4 data contract: P3b-3 addendum

Extends the P3a, P3b-1 and P3b-2 contracts (all still apply and are unchanged). This addendum fixes the
hourly price source, how halt markers are represented and, above all, how P4 must treat gaps.

## Price source: `candles_1h_v3`

`candles_1h_v3` = `candles_1h_v2` + the rows recovered by `row_quarantine_policy_v1`. It is the
price source for P4 labels. `candles_1h_v2` is frozen and unchanged.

- A bar is a complete interval, or a shortened row that reconciled against finer official bars
  (`PARTIAL_SESSION_CANDLE`, `reconciled_against`).
- **Hours missing from the table are gaps.** They are listed in `gap_ledger_v3.csv` and are never
  filled, interpolated, clamped or forward-filled. P4 must treat a missing hour as "no trade".

## Partial observations: `candles_1h_partial_observations`

A shortened row that passed every hard invariant but could not be reconciled is **real recorded
trading**, preserved with all raw OHLCV, trade and taker fields, plus `close_offset_ms`, `zero_trade`,
`next_open_gap_hours`, `halt_inference` (`LIKELY_HALT` when a gap follows, else `UNKNOWN`) and the flag
`PARTIAL_UNRECONCILED`.

- **A shortened row is not proof of a halt.** `halt_inference` is a label, never a fact.
- Observations are **never bars** and never count toward features, completeness or ranking.
- They are available to P4 as `UNRECONCILED` observed trades, for diagnostics and as-of last-price marks
  only (a mark is only usable from the observation's own close time).
- Files that violate a hard invariant (OHLC invariant, negative volume or trades, close before open,
  open off the grid, duration beyond the interval, overlap with the next row, conflicting duplicate,
  structure or checksum faults) stay quarantined whole; nothing is salvaged from them.

## Returns across gaps

A return that spans a gap is **never an ordinary 1-hour return**. `valuation.split_returns` stores it
separately as a `gap_return` with its duration (hours missing). Gap returns are excluded from
contiguous-hour volatility (`valuation.contiguous_volatility`) and from features.

## Label endpoint

The endpoint of a label with horizon `h` at time `t` is the **close of the last canonical bar at or
before `t+h`**. If `t+h` falls inside a gap longer than `G` hours the label is `CENSORED_BY_GAP`
(`G` is declared in P4; default 24). A label whose endpoint is observed is kept, even when its path
crossed a gap. If the series ends before `t+h` the label is `CENSORED_END_OF_SERIES`.

## Valuation modes (never mixed)

| Mode | Rule |
|---|---|
| As-of state at time t (anything a decision could see) | Last observed price **at or before t**, marked `STALE` with its age while inside a gap. **Never** the reopening price, which is future information at t. |
| Retrospective economic result (P&L after the fact) | Realised outcome, including the first trade after reopening once it is observable (`available_from`). This is how a halt-period crash such as LUNA's is counted. |
| Order simulation | No fill during a gap. |
| Stops or exits triggered during a gap | Execute at the first available trade after reopening, never at the trigger price. |

Any decision, feature or eligibility rule at time t may use only as-of values (tested in T51).
Reference implementations: `src/research/history/valuation.py`.

## Frozen and unchanged

`candles_1h_v2`, `universe_membership_v1/v2`, `exclusions_v2` and all committed artifacts are
unchanged (see `frozen_inputs.json` and the verdict). Universe ranking uses the 1d archive, so v3
does not affect membership (T53).

## Labels

`retrospective_label` values are `SERIES_CONTINUES_AFTER_EVENT` or `FINAL_ARCHIVE_MONTH`. The field is a
retrospective dataset label only and never feeds eligibility or features.
