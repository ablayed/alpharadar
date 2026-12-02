# Known-development rotation comparison | results

**Verdict: candidate for a separately frozen test, not promoted.** The offline run used the [protocol](SHADOW_DEVELOPMENT_PROTOCOL.md) committed before scoring (bcf0a4d). All 32 archives matched their official checksum text and registered digests. Each of the four coins supplied 5,137 contiguous hourly observations including the June warmup and January 1 terminal open. The [JSON results](../../artifacts/shadow/known-development-2024.json) contain all 36 main scenarios, 48 prespecified drop-one scenario summaries, exposure shares and hashes.

| Book | Primary net | Primary drawdown | Primary turnover | Primary closed trades | Primary peak coin weight | Stress net | Stress drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cash | 0.00% | 0.00% | 0.00× | 0 | 0.00% | 0.00% | 0.00% |
| Passive | +75.52% | 41.20% | 2.76× | 4 | 48.85% | +74.81% | 41.20% |
| Breakout | −1.04% | 13.45% | 90.14× | 190 | 27.95% | −18.27% | 22.44% |
| Momentum | −32.39% | 33.93% | 252.38× | 593 | 33.42% | −64.39% | 64.93% |
| Mean reversion | −6.16% | 6.16% | 9.20× | 19 | 26.20% | −4.31% | 5.83% |
| Rotation | **+18.64%** | **10.69%** | 25.19× | 50 | 39.12% | **+14.89%** | **12.02%** |

Primary = 15 bp/side, two hours total lag (one-hour candle/quote proxy, one-hour approval delay). Stress = 35 bp/side, three hours total. Costs are modeled, not fills. No cash debit for a new position exceeded 25% of initial equity; marked concentration can move after entry. Rotation's primary invested-value share was AAVE 39.17%, TAO 27.32%, PENDLE 18.06%, SOL 15.44%. Its six full-universe net scenarios ranged from +13.58% to +21.24%. The passive benchmark invested across four names from the start, while rotation held at most one 25% initial-equity position at a time; these net and drawdown differences are not proof of risk-adjusted outperformance.

Rotation leave-one-out:

| Excluded coin | Primary net | Stress net |
| --- | ---: | ---: |
| AAVE | +5.18% | −0.24% |
| PENDLE | +29.55% | +26.50% |
| SOL | +15.47% | +11.36% |
| TAO | +8.09% | +5.03% |

Excluding AAVE weakened the result materially and turned stress negative. This is a sensitivity check, not a basis to select coins. The period was already examined during development. It is not a holdout, and all scores can still be regime- and universe-specific.

For reproducibility, `python -m scripts.research.shadow_development --cache /path/to/verified-cache` emits JSON and refuses unqualified inputs without downloading. Ten synthetic tests passed, including fee/lag treatment, cap behavior after gains, no terminal entries, and failing separately on either checksum layer. Ruff, mypy and diff checks passed. No bot, spending, deployment, or protected datasets were touched. Next decision: freeze a separate evaluation before considering any change to the Bath pilot.
