# AlphaRadar project state

Snapshot: 2026-12-03 UTC. Base: [main at aa14697](https://github.com/ablayed/alpharadar/commit/aa14697246e39a52cb8c63e93c62cce21ac01f51). This is a navigation index, not a replacement for the protocols, experiment registry or deployment logs. The research and pilot branches listed below are not part of this documentation change.

**Objective:** find repeatable spot setups whose simulated results withstand fees and human approval delays. AlphaRadar remains paper-only. The evidence below has not established a tradable edge or authorized live orders.

| Track | Evidence and status | Next gate |
| --- | --- | --- |
| Legacy bot / data feasibility | The [main README](README.md) documents the original Telegram app, not the isolated pilot. [P2 data feasibility](docs/research/P2_HISTORICAL_DATA_FEASIBILITY.md) is a separate data study. | Use track-specific instructions; do not assume research or pilot changes are in main. |
| Phase 2 rules | [Frozen comparison](https://github.com/ablayed/alpharadar/blob/a7732f12df60191dc445d4dd2d9bcff77a39fa38/docs/handoffs/PHASE_02_RESULTS.md): on the opened January–June 2026 window, cash beat breakout, relative momentum and mean reversion. | Treat this window as consumed. Do not tune and reuse it as unseen data. |
| P5C model comparison | [One-time outcome](https://github.com/ablayed/alpharadar/commit/60054ba4e9abb71f135815287f9f37c325c85c84): both hypotheses completed; H_A not rejected (joint p ≈ 0.548); H_B p = 1, with TB1 identical to BTC-TREND on this window. Non-rejection is not proof of equivalence. | The claim is consumed. Do not rerun the launcher. Its pre-opening handoff is historical, not current authorization. |
| Phase 3A baseline | [Frozen baseline and known-data rehearsal](https://github.com/ablayed/alpharadar/blob/a7732f12df60191dc445d4dd2d9bcff77a39fa38/docs/handoffs/PHASE_03A_BASELINE.md): December 2026 warmup, January–March 2027 decisions, April 1 terminal mark. The 2024 rehearsal is exploratory, not an out-of-sample result. | Wait for the official boundary archive and use the existing protocol. Confirm authorization independently before any locked access or formal validation. |
| Rotation | [Matched controls](https://github.com/ablayed/alpharadar/blob/8dbba80c6063c7ed36aa8ed6e940c5f1b2574f2d/docs/handoffs/ROTATION_PROSPECTIVE_MATCHED_CONTROLS.md) and [archive gate](https://github.com/ablayed/alpharadar/blob/371828df93ed2d9c9e634a74b6150c591f9e080f/docs/handoffs/ROTATION_ARCHIVE_GATE.md): March 2027 feature warmup only, April–June decisions, July 1 terminal mark. Archive adapter verified with synthetic fixtures only. | Not before August 1, 2027 00:00 UTC, with complete official archives and sidecars. Report all controls; a pass is only grounds for further paper review. |
| Bath Telegram pilot | [Isolated paper-pilot handoff](https://github.com/ablayed/alpharadar/blob/84100151ba9befe547d4a2c83925514032a5dec3/docs/handoffs/BATH_PAPER_PILOT.md): tests cover scheduled scanning, silence without a signal, and simulation only after the owner approves. This index does not certify current deployment or delivery. | Operational verification is separate from investment evidence. No deployment or spend authorized by this index. |

## Historical research lineage (P3–P5B)

These reports live on the research branches, not on `main`. Links are pinned to their published commits. This lineage is distinct from the prospective Phase 3A baseline above.

| Phase | Existing evidence |
| --- | --- |
| P3a | [Historical data foundation pilot](https://github.com/ablayed/alpharadar/blob/0a815399e57b819fe24b6bf57e0e71d11d052a0d/docs/research/P3A_HISTORICAL_FOUNDATION.md) |
| P3b | [Archive inventory, daily history and point-in-time universe](https://github.com/ablayed/alpharadar/blob/f061930d8a1e0b246aa1fba9386a1df0da9f0d3f/docs/research/P3B1_UNIVERSE_DAILY.md); [hourly data and corporate actions](https://github.com/ablayed/alpharadar/blob/276056a0dbc250bec71a1e3f71e4bd019b329b10/docs/research/P3B2_HOURLY.md); [row-level halts](https://github.com/ablayed/alpharadar/blob/375d567a2f79f6fd69ff27254d469ba26aaa1d21/docs/research/P3B3_HALT_MARKERS.md); [systemic row defects and hourly v4](https://github.com/ablayed/alpharadar/blob/33c6f279d8bbaa3c9a8e6f0d5d59bd8be9848969/docs/research/P3B4_SYSTEMIC_ROWS.md) |
| P4a / P4b | [Labels, time splits, statistical baselines and power](https://github.com/ablayed/alpharadar/blob/44a3aadeb01984c2295b688c15bcda9bc2dc4e1e/docs/research/P4A_EVALUATION.md); [funded long-only spot simulation](https://github.com/ablayed/alpharadar/blob/658ee0f187b4e2cd16d590c6f04207c27ee63f44/docs/research/P4B_PORTFOLIO.md) |
| P5.0 / P5.0.1 | [Lifecycle and protocol registration](https://github.com/ablayed/alpharadar/blob/7cdcef35ddabb5427eca2c8f60c34c274cb2e6cf/docs/research/P5_0_PROTOCOLS.md); [successor coverage and sensitivity](https://github.com/ablayed/alpharadar/blob/18d870afaae1654883e8f05117496947bf56a3ff/docs/research/P5_0_1_SUCCESSORS.md) |
| P5A | [Track A development model evaluation](https://github.com/ablayed/alpharadar/blob/9f74f00bd1c849f2f72921368148e5881fba54b7/docs/research/P5A_TRACK_A.md) |
| P5B | [Track B development evaluation](https://github.com/ablayed/alpharadar/blob/3efa8af20071ea50bdb416bef0bfc44027452dd5/docs/research/P5B_TRACK_B.md), [headline table](https://github.com/ablayed/alpharadar/blob/3efa8af20071ea50bdb416bef0bfc44027452dd5/artifacts/p5b/headline_table.csv), and [baseline reproduction](https://github.com/ablayed/alpharadar/blob/3efa8af20071ea50bdb416bef0bfc44027452dd5/artifacts/p5b/baseline_reproduction.json) |

### P5B historical benchmarks

The three benchmarks share the same consumed development calendar: decision days **2022-07-01 through 2025-12-31 UTC**, terminal equity mark **2026-01-01**, and starting equity **2,000 USDT**. The `portfolio_sim_v1.2` scenario uses **0.80% taker fee plus 15 basis points of fixed slippage per side**; no observed spread or market depth was modelled.

| Benchmark | Total net return | Maximum drawdown |
| --- | ---: | ---: |
| BH-BTC | +327.80% | 35.43% |
| BTC-50/200 | +100.17% | 32.92% |
| BTC-TREND (primary comparator) | +99.02% | 46.10% |

This was one already consulted, BTC-cycle-dominated sample; the 14 folds shared overlapping history. These results are **historical and exploratory, not prospective evidence or proof of a tradable edge**. The mechanically selected TB1 returned +98.82%, below BTC-TREND, with the same drawdown. Do not reuse this calendar as unseen validation data.

## Maintaining this index

- For each milestone, link the owner, exact commit, dataset role and UTC window, primary evidence, reviewer, limitations and next decision. Record negative and inconclusive outcomes. Keep original handovers and append superseding decisions rather than rewriting a frozen protocol.
- Use the [roadmap and MoSCoW scope](https://github.com/ablayed/alpharadar/blob/a7732f12df60191dc445d4dd2d9bcff77a39fa38/docs/ALPHA_RADAR_ROADMAP.md) and [branch engineering guidance](https://github.com/ablayed/alpharadar/blob/a7732f12df60191dc445d4dd2d9bcff77a39fa38/AGENTS.md). The P5C commit links its existing append-only registry. Keep exploratory ML, deep learning and RL distinct from validated results.
- Use isolated `dot/…` branches for new delegated work. Separate authoring from independent review. Link local tests, CI and reproducibility evidence separately; do not infer one from another. Protected merges, deployment, spending, material strategic changes and holdout access require corresponding owner approval. No real financial transactions.
