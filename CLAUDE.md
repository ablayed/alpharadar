# Alpha Radar project context

Read `AGENTS.md` for the working agreement and `docs/ALPHA_RADAR_ROADMAP.md` for scope, MoSCoW priorities, and phase gates. Research decisions are in `docs/research/`; phase outcomes are in `docs/handoffs/`. Keep these up to date with tested, committed branch changes.

Current work: opt-in, spot long-only paper execution, chronological replay, and an owner-only Telegram approval loop. Development is local-first; no Azure account is required for offline replay. No real order path is in scope.

Phase 2 extends the local research path with a frozen chronological comparison.
The approval flow and existing Telegram bot are unchanged. Read
`docs/handoffs/PHASE_02_PROTOCOL.md` before modifying strategy rules or split dates.

Phase 2 ran against checksum-verified Binance archives. See
`docs/handoffs/PHASE_02_RESULTS.md`; no tested rule cleared the holdout screen.
Do not tune on that holdout and then use it to claim out-of-sample performance.

For the Bath paper-only pilot, see docs/handoffs/BATH_PAPER_PILOT.md.

Paper scan health is visible in `/paper_scan` and `/paper_status`. See
`docs/handoffs/PAPER_SCAN_OBSERVABILITY.md` for behavior and verification.
