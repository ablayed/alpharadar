# P4 data contract (from P3a / P3a.1)

Status: pilot **PASSED_WITH_LIMITATIONS** (see `P3A_VERDICT.json`). This describes what exists, what
P4 may rely on, and what it must not assume. The raw ZIP store is the source of truth; every other
table is rebuildable with `python -m src.research.history.cli build --pilot`.

## Tables (`data/research/canonical/<dataset>/symbol=S/year=Y/month=MM/part.parquet`)

| Dataset | Origin | Notes |
|---|---|---|
| `candles_1h` | official 1h monthly archives | canonical base series |
| `candles_1d_official` | official 1d monthly archives | universe and cross-check; may contain `PARTIAL_TERMINAL_CANDLE` rows |
| `candles_4h` | resampled from `candles_1h` | complete 4-bar groups only; `RESAMPLED_FROM_1H` |
| `candles_1d_resampled` | resampled from `candles_1h` | complete 24-bar groups only |

Columns: `exchange_symbol, base_asset, quote_asset, open_time_utc, close_time_utc, duration_ms, open,
high, low, close, volume, quote_volume, trade_count, taker_buy_base, taker_buy_quote, source_file,
source_sha256, source_ts_unit, parser_version, quality_flags, terminal_event_status`.
Schema `candles-v2`, parser `p3a1-2`.

## Units and conventions

- `open_time_utc`, `close_time_utc`: int64 **UTC milliseconds**; `close = open + duration_ms - 1`.
  `duration_ms` equals the interval except for an accepted partial terminal candle.
- Microsecond archives (2025-01-01 on) are normalised to ms; `source_ts_unit` keeps the original.
- Prices and volumes are float64 (raw ZIPs keep the exact strings); `quote_volume` is in USDT.
- `quality_flags` is `;`-separated. `terminal_event_status` is empty except on partial terminal rows.

## Availability rules

- A bar is usable at decision instant `T` only if `close_time_utc < T`. Never use a month's bars
  inside that month.
- Universe `universe_rules_v1` (`universe_membership_pilot.csv`): for decision month M use only bars
  closed before M; listing age >= 90 days **compared on exact elapsed time** (integer ms; the
  `listing_age_days_display` column is rounded for reading only); >= 95% daily completeness over the
  trailing 30 days; rank by trailing-30-day median daily `quote_volume`; top N (default 50).
- Age basis: `FIRST_CANDLE_1H` (first 1h candle of the earliest catalogue month), else
  `FIRST_DAILY_BAR_END_LOWER_BOUND` (a 1d bar opens at 00:00 even if trading began later, so only its
  end is a safe instant), else `MONTH_END_LOWER_BOUND`. Catalogue blocked => age `UNKNOWN` =>
  ineligible.
- Exclusions come only from `exclusions_v2.json` (v1 is kept unchanged). The universe CSV records
  `registry_version`. **Fail closed:** a symbol flagged by the detector (`exclusion_review.csv`) that
  is neither registered nor cleared is `UNRESOLVED_CLASSIFICATION` and ineligible. The detector never
  excludes or admits anything by itself. `DUPLICATE_EXPOSURE` entries keep their own identity and risk
  record and are never mapped onto an underlying asset. Categories: `LEVERAGED_TOKEN,
  STABLECOIN_BASE, FIAT_BASE, NON_USDT_QUOTE, REWARD_BEARING_OR_NONTRANSFERABLE, DUPLICATE_EXPOSURE`.
- Every membership row is `UNSCREENED`: not Shariah screening.

## Partial terminal candles (`terminal_candle_policy_v1`)

An accepted `PARTIAL_TERMINAL_CANDLE` is the final, shortened candle of a delisted symbol's last
archive, proven equal to the aggregate of its 1h bars. Encoded in `src/research/history/usage.py`:

| Use | Policy |
|---|---|
| Daily features; returns used as training observations | **Excluded** (`complete_bars`, `complete_bar_returns`) |
| Daily completeness, universe ranking, resample cross-check | **Excluded** |
| Lifecycle `observed_last_candle` evidence | Included, flagged (`terminal_partial_1d_candle`) |
| Terminal valuation of a position held at cessation | Included, as the last observed price (`last_observed_price`) |
| Simulated exit fills | **Never** assume a fill at this price, or at any time after the previous complete bar, without separate evidence (`exit_fill_allowed`) |

`terminal_event_status` is `VERIFIED_BY_ANNOUNCEMENT` only when a lifecycle entry's effective time
equals `close_time + 1`, otherwise `UNVERIFIED_TERMINAL`. It explains the event; it does not decide
data validity and `UNVERIFIED_TERMINAL` is never proof of delisting.

**No look-ahead on the ending.** No feature or eligibility rule may use the fact that a symbol later
disappears before that was public: before the announcement's publication time
(`lifecycle.terminal_info_available_from_ms`), or before the last candle when no announcement is
known.

**The terminal move is never dropped.** The change from the last complete bar to the terminal price
must stay in economic evaluation. For any position held through cessation P4 must report all three
pre-declared scenarios (`usage.terminal_scenarios`):

1. (a) the last observed price;
2. (b) the last observed price minus a declared haircut;
3. (c) zero, as an unresolved-valuation bound.

## Lifecycle (`lifecycle_events.csv`)

Six series rows (AMB, ALPACA, RNDR, RENDER, FRONT, SLF) plus two `ARCHIVE_ABSENCE_OBSERVATION`
rows. `evidence_quality` is `VERIFIED_BY_ANNOUNCEMENT`, `VERIFIED_BY_ARCHIVE` or
`ARCHIVE_ABSENCE_ONLY`. Migration series are never stitched; gap fields equal P2 (RNDR->RENDER
102/101/101, FRONT->SLF 78/77/77). `observed_*_scope` says whether a candle is the true first/last
or only the edge of the downloaded range.

## Gaps and limitations

- `gap_ledger.csv`: `MISSING_BARS`, `DUPLICATE_EXACT_DROPPED`, `NON_MONOTONIC_SOURCE`,
  `INCOMPLETE_GROUP`. Nothing is interpolated or forward-filled.
- Pilot covers eight symbols only (`PILOT_NOT_SURVIVOR_COMPLETE`); klines carry no spread, depth,
  impact or market cap.
- Every file's checksum provenance is `OFFICIAL_FETCH` (recorded in its content manifest); an earlier
  reconstruction of three companions was replaced by the official ones in P3a.2.
- Some registry entries cite URLs found by search because the pages could not be retrieved
  (`source_verification` field in `exclusions_v2.json`); six flagged symbols are unresolved.
- Content hashes use a sorted row serialisation (`store.content_hash`), not Parquet bytes.
- Announcement times in `lifecycle_events.csv` are the Binance-printed times treated as UTC, as in P2.
