# Alpha Radar project context

Read `AGENTS.md` for the working agreement and `docs/ALPHA_RADAR_ROADMAP.md` for scope, MoSCoW priorities, and phase gates. Research decisions are in `docs/research/`; phase outcomes are in `docs/handoffs/`. Keep these up to date with tested, committed branch changes.

Current work: opt-in, spot long-only paper execution, chronological replay, and an owner-only Telegram approval loop. Development is local-first; no Azure account is required for offline replay. No real order path is in scope.

Phase 2 extends the local research path with a frozen chronological comparison.
The approval flow and existing Telegram bot are unchanged. Read
`docs/handoffs/PHASE_02_PROTOCOL.md` before modifying strategy rules or split dates.

Phase 2 ran against checksum-verified Binance archives. See
`docs/handoffs/PHASE_02_RESULTS.md`; no tested rule cleared the holdout screen.
Do not tune on that holdout and then use it to claim out-of-sample performance.

Phase 3A prospective baseline code and research boundary are documented in docs/handoffs/PHASE_03A_BASELINE.md.

A synthetic-only offline RL smoke harness is described in
`docs/handoffs/RL_SYNTHETIC_SMOKE.md`. It is a support-gated tabular engineering
prototype, not IQL and not an approved live or market-data evaluation.
