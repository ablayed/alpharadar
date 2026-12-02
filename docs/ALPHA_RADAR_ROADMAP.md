# Alpha Radar | objective and roadmap

**Objective:** learn whether repeatable, human-approved crypto spot setups have positive expected returns after fees, spread, slippage, and decision delays. Capital returned is an outcome to measure, not a target for the model to force. Initially TAO and PENDLE are sandbox examples, not live recommendations. Preserve existing project restrictions: no leverage, shorts, staking, lending or yield. See the [prior data study](research/P2_HISTORICAL_DATA_FEASIBILITY.md) for separate asset-eligibility constraints.

## MoSCoW

| Priority | Scope |
| --- | --- |
| Must | Point-in-time data, reproducible baseline, cost-aware replay, same-venue quote, timed Telegram paper approval, skip state, audit history, local setup and tests. |
| Should | Walk-forward comparison of breakout, relative momentum, mean reversion, and no-trade; forward paper test and source-linked news ablation. |
| Could | News credibility classifier, cross-venue confirmation, LightGBM, Kronos or Chronos-2 challenger, and a low-cost always-on host. Add only if data and results justify them. |
| Won't in this scope | Live orders, exchange keys, leverage, HFT, paid historical social feeds, or deployment. |

## Phase gates

| Phase | Work | Done when | Day-to-day effect |
| --- | --- | --- | --- |
| 0: Research and design | Read repo and prior feasibility work; compare products and papers; scope the test. | References, tool choices and limits documented. | One place to see why features are included. |
| 1: Paper loop | One fixed breakout candidate generator, SQLite, replay, Telegram private-chat approve/pass, and simulated fills and exits. | Tests exercise post-click quotes, expiry, duplicate clicks, size limits, skipped fills and P&L; local replay works without cloud credentials. | Review a candidate and see a simulated outcome without placing an order. |
| 2: Historical comparison | Extend existing archive work; replay chronological splits with a point-in-time universe; test strategy rules and simple ML. Include fees, latency and two cost scenarios. | Preregister metrics and thresholds, freeze final holdout, show net expectancy, drawdown, turnover, sample count, and stability by asset/regime. | See which combinations beat the simplest alternatives and where they fail. |
| 3: News and X | First-party announcements, curated X, deduplicated reporting; first-seen timestamp and verification. Compare FinBERT, a cheap structured extractor on ambiguous cases, and no-news control. | Document coverage, false positives, price-before-news leakage, and incremental out-of-sample value after costs. | Alerts explain what changed, when it became knowable, with source links. |
| 4: Prospective shadow and paper test | Freeze the winner, log all candidates including passes, track actual decision latency and run on new data. Evaluate hosting only when needed. | Demonstrate positive after-cost results across multiple conditions and report uncertainty and the coverage of quotes. No time-based shortcut or deployment by default. | A short evidence-based report tells you whether the strategy deserves any further attention. |

**Cost:** Phase 1 uses Python, SQLite, existing Telegram tooling and public venue data. The offline replay has no paid inference or hosting. Later phases start with CPU and a capped inference budget, using local FinBERT and small models before any large model. X API access and cost need checking before integration. No account signup or spend without authorization.

See [research and product comparisons](research/ALPHA_RADAR_EXECUTION_REVIEW.md) and [Phase 1 handoff](handoffs/PHASE_01_PAPER_TRADING.md).

**Phase 2 outcome:** the [locked historical holdout](handoffs/PHASE_02_RESULTS.md)
did not qualify any tested rule for live or forward paper promotion. Keep the
simulator separate from unproven entry logic.
