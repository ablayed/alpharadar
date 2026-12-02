# Alpha Radar execution research

Date: 2026-12-02. This is design evidence, not a replication or proof of returns.

| Source | Finding and implication |
| --- | --- |
| [HRT machine learning and AI](https://www.hudsonrivertrading.com/machine-learning/) | HRT describes data featurization, architecture, model training and inference as separate engineering problems. Their actual strategies and economics are not public. Borrow experiment discipline, not a claim about replicating their edge or latency. |
| [From Hypotheses to Factors, Huang et al.](https://arxiv.org/abs/2604.26747) | Preprint uses agents to propose features in a deterministic research harness, with fixed splits, logs and costs. Keep agents out of approval and fill logic. The paper's cost assumption and reported returns are not a promise for retail execution. |
| [Backtests to Real Markets, Yu et al.](https://arxiv.org/abs/2609.34510) | Preprint compares historical, forward paper, and real-money evaluation. Adopt the first two gates; no live order adapter is part of this project. |
| [Backtest overfitting, Bailey et al.](https://escholarship.org/uc/item/4w1110bb) | Searching many strategies can produce convincing false winners. Log failed trials, preserve an untouched holdout, don't tune on it and re-label it as a test. |
| [Kronos](https://arxiv.org/abs/2508.02739), [Chronos-2](https://arxiv.org/abs/2510.15821), [LightGBM](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) | Foundation models are optional challengers, not evidence that they will win after trade costs. Use calibrated LightGBM and simple rules as baselines, and check which pretraining dates could overlap with test data. |
| [Binance public data](https://github.com/binance/binance-public-data), [public market endpoints](https://github.com/binance/binance-spot-api-docs/blob/master/faqs/market_data_only.md) | Same-venue data for candles and forward paper quotes. Historic candles do not contain historic order book depth. For older tests use disclosed conservative costs and do not label modeled quotes as observed. |
| [X developer docs](https://docs.x.com/x-api/posts/search/introduction) | Recent and full-archive retrieval are distinct. Check access, pricing and data rights before choosing a historical window; otherwise collect forward. Social posts are claims, not authority. |

## Existing products and what to borrow

- [Freqtrade](https://www.freqtrade.io/en/stable/lookahead-analysis/) is a public, maintained comparison for dry-run and leakage detection. Borrow its principle of checking that removing future rows cannot change earlier decisions. Do not replace the existing Telegram-first journaling workflow with an exchange-connected bot.
- Alpha Radar already has Telegram, a configured SQLite store, market data, technical signals, optional FinBERT, and existing ML. Use those affordances instead of building another UI; keep the new simulator isolated from existing signals so failures cannot silently influence the main workflow.
- Scope Phase 1 to a reproducible fixed breakout. Model and news comparisons require the point-in-time inputs and held-out evaluation described in the roadmap, not a larger agent prompt.
