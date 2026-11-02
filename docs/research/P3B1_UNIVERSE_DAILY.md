# P3b-1: archive inventory, daily history, point-in-time universe

Branch `phase/p3b1-universe-daily` from the P3a commit `0a81539`. Local only, nothing committed.
Machine-readable evidence: `artifacts/p3b1/` (verdict, preflight, inventory summary, survivorship,
P3b-2 plan, terminal files, quarantine list, gap ledger).

## Verdict

**status PASSED_WITH_LIMITATIONS** (inventory PASSED, daily download PASSED_WITH_LIMITATIONS,
universe PASSED). Budget: **114,331,446 bytes of the 150 MB cap** (listing 34.48 MB, ZIPs/checksums
79.85 MB), 55,778 requests, 0 objects changed since the inventory. Tests: 315 passed, the same 4
known failures before and after (`test_llm` + 3 in `test_verdict_gate`, recorded as technical debt).

## Inventory (VERIFIED)

Listing only, no ZIP. All 772 USDT symbols of the catalogue (3 have no files), 1d and 1h:
1,544 pages, 57,502 objects, 28,751 files per interval, 2017-08 .. 2026-10. Status split
694 eligible / 72 excluded / 6 unresolved (`UNRESOLVED_CLASSIFICATION`, ineligible, listed but never
downloaded). `archive_inventory.parquet` holds symbol, interval, month, key, size, etag,
last_modified, has_checksum (+ checksum size) and the run id. **LIMITATION:** the listing cost
34.5 MB, more than my 25 MB dry-run estimate (XML carries ETag and LastModified).
`POSSIBLY_REVISED` (LastModified more than 14 days after the first Monday of the next month) flags
5,488 of 28,751 1d objects: informational only, never acted on.

## Pre-flight gate and download (VERIFIED)

Exact bytes from the inventory (ZIP + checksum + 512 B/request): 26,957 daily files 76.57 MB,
192 terminal-reconciliation 1h files 3.40 MB, listing 34.48 MB, total 114.45 MB, headroom 42.8 MB,
54,298 requests, at least 3.0 h at 5 req/s. The gate passed, so nothing was staged.
Result: 27,152 objects (2,120 fetched by the first sequential run, 25,029 by the concurrent run, 3 follow-ups),
0 missing, 0 changed (`OBJECT_CHANGED_SINCE_INVENTORY`), 27,128 verified against their official checksums,
24 quarantined.

Deviations, stated plainly:
- **Concurrency.** The sequential client ran at ~1.3 req/s (latency bound), projecting ~11 h. I added
  4 workers under the same 5 req/s slot scheduler and byte reservations (no request can push the total
  past the cap), stopped the run (verified files are kept) and resumed.
- **Terminal follow-up (spec gap).** Rule (b) fetches the 1h month only when a series' last 1d month is
  before 2026-10. `EPIC`, `QUICK`, `STG` end in 2026-10 with a partial last row, so they were
  `PARTIAL_TERMINAL_UNVERIFIABLE`. Their 3 same-month 1h files (65 kB) were added as persisted
  follow-ups, reconciled and accepted (3 plan items: 27,152).

## Terminal candles (VERIFIED)

190 final rows accepted under `terminal_candle_policy_v1`, each equal to its 1h aggregate:
4 `VERIFIED_BY_ANNOUNCEMENT` (AMB, ALPACA, RNDR, FRONT), 186 `UNVERIFIED_TERMINAL` (data kept, never
proof of delisting). No announcement pages were fetched (WAF).

## Limitation: 24 quarantined files

Unchanged P3a rules, nothing repaired (`quarantined_files.csv`): 7 are a symbol's final month with a
shortened last candle the policy cannot accept (for example under 1 hour: BCC, NPXS, VEN), 17 are
mid-series months (shortened candles inside the month, such as LUNA 2022-05, FTT 2022-11,
KLAY 2024-10, plus negative volumes in BTT 2019-01/02). **INFERENCE:** these are trading halts,
swaps and data defects. Because the whole month is dropped, those symbols fail the completeness rule
for about a month afterwards, which removes some of the most extreme non-survivor months from the
universe. **RECOMMENDATION:** decide whether a halt-day policy (reconciled against 1h data, like the
terminal one) is wanted in P3b-2; I did not widen the policy.

## Universe (VERIFIED)

`universe_membership_v1.parquet`: 37,074 rows, decision months 2018-01 .. 2026-11,
`in_top_50/100/150` (nested), `universe_rules_v1` + `exclusions_v2` (fail closed), exact listing age
in ms. `availability_v1`: a bar is known at close + 15 min, so the last daily bar before the decision
instant is not yet knowable and the trailing window ends one day earlier (T26 shows nothing after M
changes membership up to M; later inventory, candles, terminal events, LastModified and the last
archive month do not reach eligibility). A symbol has no row before its first archive month.
Eligible symbols per year (distinct): 2018: 18, 2019: 64, 2020: 143, 2021: 251, 2022: 331, 2023: 352,
2024: 393, 2025: 440, 2026: 502. 643 symbols are eligible at least once.
**Classification assumption (recorded):** `exclusions_v2` categories are product types and are applied
over all history; Shariah screening is not applied backwards (all rows `UNSCREENED`).

## Survivorship diagnostics (VERIFIED, computed after membership, never fed back)

769 catalogue symbols have 1d history; **253 series ended before 2026-10**; 190 of them were ever
eligible and **87 / 144 / 174 were ever in the top 50 / 100 / 150**, so non-survivors do enter the
universe. By explanation: 249 `UNVERIFIED_TERMINAL`, 2 `VERIFIED_BY_ANNOUNCEMENT`, 2 migration-known
(P2 lifecycle only). The survivor-only rebuild (deliberately biased) replaces for example 12 of the
top 50 members in 2020-01 and 8 in 2022-01. No unresolved symbol would have ranked in the top 50, 100 or 150 in
any month (`*_unresolved_would_rank` columns in `survivorship_by_month.csv`), so the fail-closed rule
removed no top-N member here.

## P3b-2 plan (exact sizes, nothing downloaded)

Per membership spell, window start = spell start - 210 d - 30 d, end = spell end + 28 d + 31 d,
clipped to the archive, merged only on overlap or touch. Exact 1h bytes (recommended cap = x 1.25):

| N | symbols | spells | files | exact bytes | recommended cap |
|---|---|---|---|---|---|
| 50 | 329 | 762 | 8,686 | 302.9 MB | 378.6 MB |
| 100 | 491 | 1,280 | 15,281 | 519.9 MB | 649.9 MB |
| 150 | 569 | 1,674 | 19,996 | 672.6 MB | 840.8 MB |

**INFERENCE:** the P3a estimate (268-525 MB total) was low for N=150; P3b-2 should request its cap
separately and expect ~2.4 h (N=100) to ~3.2 h (N=150) at the observed ~3.5 req/s.

## Limitations

Rank is from daily data only; age uses the conservative end of the first 1d bar; sources tagged
`URL_FROM_SEARCH_RESULT_ONLY` remain unverified; no economic or predictive claim is made.
