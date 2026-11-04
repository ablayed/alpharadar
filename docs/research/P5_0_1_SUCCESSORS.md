# P5.0.1 successor coverage

**VERIFIED** — Added isolated, checksum-verified 1h BEAMXUSDT and VICUSDT data for 2023-11 through 2025-12. All 52 archive files passed parsing and row quarantine checks (37,136 rows); total charged transfer was 1,868,654 bytes. `candles_1h_v4`, protocol hashes, and `user_verified_events_v2.json` stayed unchanged.

**VERIFIED** — No primary policy was affected. MC touched one sensitivity configuration and 43 RANDOM-SAMEDATE plus 24 RANDOM-TIMING seeds; TOMO touched 45 and 27 seeds, with one overlapping seed per RANDOM family. No classification changed. The as-recorded percentile pair stayed 0.507 / 0.617; conditional percentiles are 0.497 / 0.611.

**INFERENCE** — Complete successor-month coverage allows credited MC and TOMO positions to continue into their successor series under the unchanged v1.2 simulator. The as-recorded pass still credits neither event because the verification file remains false.

**LIMITATION** — Conditional results are scenario results; archive coverage does not verify the reviewer-supplied announcements. Row-level archive gaps remain unfilled.

**RECOMMENDATION** — Record any user verification separately in a later versioned change before treating either successor credit as observed.
