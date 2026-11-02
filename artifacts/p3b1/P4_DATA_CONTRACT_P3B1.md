# P4 data contract: P3b-1 addendum

This extends `artifacts/p3a/P4_DATA_CONTRACT.md` (that file is outside this block's allowed paths
and is unchanged). Everything there still applies; below is what P3b-1 adds.

## `candles_1d_archive` (ranking only, never labels)

- Source: the official Binance 1d monthly archives, `source = BINANCE_1D_ARCHIVE`. It is a **separate
  table** from the 1h-resampled 1d (`candles_1d_resampled`, `quality_flags=RESAMPLED_FROM_1H`).
- **Use: universe ranking and eligibility only. It must never be used to build labels, returns used
  as training observations, or features.** Those come from 1h data (P3b-2) or complete bars as
  defined by `usage.complete_bars`.
- Columns: the `candles-v2` columns plus `source`, `market_observation_time`
  (= `close_time_utc`), `source_publication_time` (the archive object's LastModified, an **upper
  bound** on when the file appeared, not a decision time) and `available_at_utc`
  (= `close_time_utc` + 15 minutes).
- A `PARTIAL_TERMINAL_CANDLE` row is stored and flagged but never counts as a day.

## `availability_v1`

Market observations count as known at `close_time` + 15 minutes: what a live system polling the public
API would have seen. The archive's later publication date does **not** delay availability, because the
same data was public in real time. Three timestamps stay distinct:
`market_observation_time` (close_time), `source_publication_time` (LastModified, upper bound) and
`research_retrieval_time` (run logs only, never in manifests).
Consequence: at the first instant of month M the last daily bar of month M-1 (closing 23:59:59.999)
is **not yet known**, so the trailing 30-day window ends on day M-2.

## Universe table `universe_membership_v1.parquet`

One row per (decision month, symbol listed before that month), decision months 2018-01 .. 2026-11,
`in_top_50`, `in_top_100`, `in_top_150` (nested), `eligible`, `reason`, `rank`, exact
`listing_age_ms` / `listing_age_exact` and the rounded `listing_age_days_display`, `age_basis`,
`completeness_30d`, `median_quote_volume_30d`, `rules_version`, `registry_version`,
`availability_version`, `screening=UNSCREENED`. Rules: `universe_rules_v1` (age >= 90 days compared on
exact milliseconds from the conservative end of the first 1d bar; >= 95% complete daily bars over
30 days; rank by trailing median USDT quote volume) with `exclusions_v2`, fail closed.

- A symbol has no row for months before its first archive month, so a later-appearing symbol leaves
  no trace in earlier months. Nothing after the decision instant (later candles, later inventory or
  catalogue entries, terminal events, LastModified revisions, the symbol's last archive month) reaches
  eligibility or rank (test T26).
- **Classification assumption:** `exclusions_v2` categories describe product type, which does not
  change over an instrument's life; applying them over all history is a recorded assumption, not
  outcome leakage. Shariah screening is not applied backwards.
- `survivorship_by_month.csv` and `survivorship_summary.json` are diagnostics computed **after**
  membership and must never feed back into it. The survivor-only comparison is deliberately biased and
  is not a research input.

## Limitations P4 must respect

- Ranking is from daily data; no 1h history exists for most symbols until P3b-2.
- "Migration-known" is limited to the P2 lifecycle table; every other ended series is
  `UNVERIFIED_TERMINAL`, which is not proof of delisting.
- Terminal valuation rules (three scenarios, never assume an exit fill at a partial candle) are
  unchanged from the P3a contract.
