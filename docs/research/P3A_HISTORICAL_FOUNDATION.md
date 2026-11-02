# P3a — Historical Data Foundation (pilot)

Branch `phase/p3a-historical-foundation` from `aa14697`. Local only; nothing committed or deployed.

## Verdict

**P3a result: data_pilot_status BLOCKED, catalogue VERIFIED, p3b_readiness BLOCKED_BY_DATA (superseded by the P3a.1 section at the end).**
44 of 47 required pilot files verified; 3 are quarantined (below). Everything else in the brief was
built and passes. Total download: **5,302,204 bytes** of the 50 MB cap (124 listing pages included).

## What was built (VERIFIED)

`src/research/history/`: `archive` (URLs, budgeted client, checksum, safe ZIP, strict parse),
`timestamps`, `catalogue` (S3 listing + exclusion registry + detector), `store` (raw, quarantine,
Parquet, content manifests, run logs), `resample`, `lifecycle`, `universe`, `pipeline`, `verify`,
`cli`. Tests: `tests/research/test_p3a_*.py` (61 new tests; T00-T11, T21, T22). Ruff and mypy
(strict) are clean; `src/research` imports no other `src.*` module and nothing imports it. The
`research` extra is optional; `pyarrow` is used, `polars` is declared but not imported.

## Blocking finding — truncated terminal 1d candle

Three official files have valid SHA-256 checksums but fail P2's duration check (`row N: candle
duration does not match 1d`) and were quarantined, per the brief:

| File | Offending row | Candle |
|---|---|---|
| `AMBUSDT-1d-2025-02` | last (24) | opens 2025-02-24 00:00, closes 02:59:59.999 (3 h) |
| `ALPACAUSDT-1d-2025-05` | last (2) | opens 2025-05-02 00:00, closes 02:59:59.999 (3 h) |
| `RNDRUSDT-1d-2024-07` | last (22) | opens 2024-07-22 00:00, closes 02:59:59.999 (3 h) |

**VERIFIED:** each truncation lands exactly on the announced cessation time (03:00 UTC) in P2.
**INFERENCE:** daily archives of fully delisted pairs end with a partial candle; 1h files do not,
so 1h is unaffected. **RECOMMENDATION (decision needed, not taken):** approve a policy such as
"accept a final row whose close precedes `open + interval - 1`, flag `PARTIAL_TERMINAL_CANDLE`,
exclude it from resampling comparison". I did not relax the rule: the brief requires validation
identical to P2 and no repair of official files. The affected months do not influence the pilot
universe demo (decision months 2024-10..2025-02 use earlier data).

## Per-pilot-case results (VERIFIED)

| Case | Result |
|---|---|
| BTC/ETH 1h 2024-12 / 2025-01 | 744 rows each; `milliseconds` then `microseconds`; checksum verified |
| AMBUSDT 1h 2025-02 | 555 rows, last open 2025-02-24 02:00 (`TRUE_LAST`); HEAD 2025-03 -> 404 = `ARCHIVE_ABSENCE_ONLY` |
| ALPACAUSDT 1h 2025-05 | 27 rows, last open 2025-05-02 02:00; HEAD 2025-06 -> 404 = `ARCHIVE_ABSENCE_ONLY` |
| RNDR -> RENDER | RNDR last 2024-07-22 02:00, RENDER first 2024-07-26 08:00 (`TRUE_FIRST`); gap fields 102 / 101 / 101 = P2 |
| FRONT -> SLF | FRONT last 2024-08-27 02:00, SLF first 2024-08-30 08:00; gap fields 78 / 77 / 77 = P2 |

Series are separate; no stitched rows. Row counts (507 RNDR, 555 AMB, 27 ALPACA) equal P2.
The gap ledger holds 6 `INCOMPLETE_GROUP` (1d) and 4 (4h) entries and no missing bars or
duplicates in the real data.

## Resample cross-check (VERIFIED)

BTC and ETH, 2024-12 and 2025-01: 124 daily bars compared, **OHLC and trade count exactly equal,
0 differences**, max volume relative error 2.2e-16 (tolerance 1e-9).

## Catalogue (VERIFIED)

Anonymous S3 listing of `data/spot/monthly/klines/` (`s3-ap-northeast-1.amazonaws.com/data.binance.vision`,
ListObjectsV2, continuation tokens): 124 pages in total (root plus per-symbol), **3,760 symbols,
772 USDT-quoted**. No `exchangeInfo`. All four delisted pilot symbols are listed with 16 interval
prefixes and month files (AMB 2023-03..2025-02, ALPACA 2021-08..2025-05, RNDR 2021-11..2024-07,
FRONT 2021-10..2024-08), which shows historical archives stay discoverable.

Exclusion registry `exclusions_v1`: 48 exact leveraged-token symbols, 15 stablecoin bases, 5 fiat
bases, non-USDT-quote rule. The detector flagged 50; 48 were promoted (underlying also listed as
a USDT pair); `JUPUSDT` and `SYRUPUSDT` were reviewed and rejected. **LIMITATION:** leveraged-token
sources are the listing plus naming convention; official retirement notices were not fetched.
`XUSD`, `BFUSD` are left unregistered pending review.

## Universe mechanics demo — `PILOT_NOT_SURVIVOR_COMPLETE`

Decision months 2024-10..2025-02, pilot symbols only (`universe_membership_pilot.csv`). Illustrates
the rules, not evidence: RENDER is ineligible at 67 days (2024-10), eligible at 98 days from its own
first candle (2024-11); predecessors and symbols without data in the window are ineligible with
reasons; every row is `UNSCREENED`. T04 shows membership for months <= M is byte-identical after
raising later volumes or deleting later months.

## Limitations

- Pilot-only; lifecycle table covers four P2 cases, not a global catalogue.
- Klines have no spread, depth, impact or market cap.
- Baseline suite has **4** failures, not the 1 the brief expected; the extra 3 are in
  `tests/unit/test_verdict_gate.py` and pre-date this work. The failing set is identical before and
  after (209 -> 270 passed with the 61 new tests).
- P3b estimate rests on a 20-symbol evenly spaced sample and pilot 1h sizes.

## P3b plan (ESTIMATE, nothing downloaded)

706 catalogue-eligible USDT candidates, window 2018-01..2026-10. 1d for ranking: ~31,900 files,
~91 MB. 1h for symbols ever in the top N: ~4,500 files / ~171 MB (100 symbols) to ~11,300 files /
~428 MB (250 symbols). Needs ~706 per-symbol listings counted in its own budget. Not READY until the
terminal-candle policy is decided.

---

## P3a.1 — closing the pilot

Status after P3a.1: **data_pilot_status PASSED_WITH_LIMITATIONS, catalogue VERIFIED, p3b_readiness READY**
(see `artifacts/p3a/P3A_VERDICT.json`; the "BLOCKED" verdict above is the P3a result it supersedes).
47 of 47 required files verified, 0 quarantined. Bytes: 6.76 MB of the 50 MB P3a cap in total;
**1,461,272 bytes of the 5 MB P3a.1 cap** (8 evidence pages + 78 archive listings, no ZIP downloaded).

### A. `terminal_candle_policy_v1` (VERIFIED)

A shortened candle is accepted only if it is the file's last row, the file is the symbol's last
monthly archive for that interval in the catalogue, open is on the interval grid, `close + 1` is an
hour boundary (duration >= 1 h and < the interval), all other rows pass unchanged P2 validation, and
the row equals the aggregate of the canonical 1h bars (OHLC and trades exactly, volumes within 1e-9).
Missing 1h bars give `PARTIAL_TERMINAL_UNVERIFIABLE`. Accepted rows carry `PARTIAL_TERMINAL_CANDLE`,
`duration_ms` and `terminal_event_status`. Parser version `p3a1-2`, schema `candles-v2`.

| File | Partial row | 1h bars | Result | `terminal_event_status` |
|---|---|---|---|---|
| `AMBUSDT-1d-2025-02` | 2025-02-24 00:00-02:59:59.999 | 3 of 3 | MATCH, ACCEPTED | VERIFIED_BY_ANNOUNCEMENT |
| `ALPACAUSDT-1d-2025-05` | 2025-05-02 00:00-02:59:59.999 | 3 of 3 | MATCH, ACCEPTED | VERIFIED_BY_ANNOUNCEMENT |
| `RNDRUSDT-1d-2024-07` | 2024-07-22 00:00-02:59:59.999 | 3 of 3 | MATCH, ACCEPTED | VERIFIED_BY_ANNOUNCEMENT |

Data validity (hourly reconciliation) and event explanation (announcement) are separate fields;
`UNVERIFIED_TERMINAL` keeps the data and is never proof of delisting. Usage rules are in
`src/research/history/usage.py` and `P4_DATA_CONTRACT.md`. Details: `terminal_candle_crosscheck.json`.

**History (P3a.1, superseded by P3a.2):** the three files had been quarantined before `validate` saved their
`.CHECKSUM` companions, because `quarantine()` deleted the raw companion whether or not the caller passed it on.
In P3a.1 the companions were temporarily *reconstructed* from the download run log plus an unchanged SHA-256
(`*.RECONSTRUCTED` markers); they were never official. P3a.2 removed that code path, re-fetched the official
companions and deleted the markers (see P3a.2 below).

### B. `exclusions_v2` (v1 unchanged)

New: `XUSD` as `STABLECOIN_BASE` (issuer page fetched, contains "XUSD" and "1:1"); `BFUSD` as
`REWARD_BEARING_OR_NONTRANSFERABLE`; `DUPLICATE_EXPOSURE` for `WBETH`, `BETH`, `BNSOL`, `WBTC`
(own identity, never mapped to the underlying). `AUDIOUSDT` cleared (substring match only).
**LIMITATION:** the Binance announcement pages returned HTTP 202 (WAF challenge, 0 bytes), the
BitGo page exceeded the 200 kB per-page cap and the press page returned 403, so those entries cite
URLs found by search and are tagged `URL_FROM_SEARCH_RESULT_ONLY`. They are excluded either way;
a reviewer should confirm them.
Fail closed: 6 detector-flagged symbols stay `UNRESOLVED_CLASSIFICATION` and ineligible:
`BULLUSDT`, `BEARUSDT` (archive 2020-01..2020-03, consistent with press reports of the FTX
leveraged-token delisting, no official page retrieved), `RLUSDUSDT`, `RWUSDUSDT`, `USDSOLDUSDT`,
`XAUTUSDT`. Full list: `exclusion_review.csv`, `exclusions_v1_to_v2_diff.csv`.

### C. Exact listing age (VERIFIED)

The 90-day rule always compared exact elapsed time (now integer milliseconds) and never a rounded
value. The 67/98 days reported in P3a came from the first *1d bar*, which opens at 00:00 even
though RENDER began trading at 08:00. The first candle now comes from 1h bars when available:
RENDER is 66 d 16 h old at 2024-10 (ineligible) and 97 d 16 h at 2024-11 (eligible); with only 1d
data the age is the conservative end of the first daily bar. T18: exactly 90 d eligible,
90 d minus 1 ms ineligible (display rounds to 90). The universe CSV shows `listing_age_exact`,
`listing_age_days_display`, `listing_age_ms` and `registry_version`.

### D. Housekeeping

`polars` removed from the `research` extra.

### P3b plan changes

Eligible USDT candidates now 694 (78 excluded or unresolved). Added 1h files for terminal
reconciliation: ~174 files / ~6.6 MB (upper bound; counts sampled symbols whose last 1d archive is
more than a month behind the latest). Total estimate 268-525 MB depending on the top-N scenario.
Budget approval is a separate step.

Tests: 88 research tests (T12-T20 new); full suite 286 passed, same 4 known failures
(`test_llm` + 3 in `test_verdict_gate`), recorded as technical debt.

---

## P3a.2 — checksum provenance

- **Root cause fixed (VERIFIED):** `quarantine()` now moves the ZIP and its `.CHECKSUM` together:
  copy, verify, commit (`reason.json`), then remove the sources. A crash before the commit is rolled
  back, a crash after it is rolled forward (`recover_quarantine`, run at the start of every load), so
  the pair is never separated. `restore_from_quarantine` restores both and refuses a companion that
  does not match; a missing companion is recorded as `companion_missing` and never synthesised.
  The reconstruction code was deleted. Tests T23-T25.
- **Official companions re-fetched (VERIFIED):** `AMBUSDT-1d-2025-02`, `ALPACAUSDT-1d-2025-05` and
  `RNDRUSDT-1d-2024-07` `.CHECKSUM` (HTTP 200, 1,804 bytes charged of the 50 kB cap), each equal to the
  SHA-256 of the stored ZIP; all three were verified before any file was overwritten. The
  `*.RECONSTRUCTED` markers and reconstructed companions are gone, every content manifest records
  `checksum_provenance: OFFICIAL_FETCH`, and the verdict no longer lists the limitation.
