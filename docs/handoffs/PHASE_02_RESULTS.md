# Phase 2 handoff | Cash beat the three rules

**Verdict:** No tested strategy passed the preregistered paper-trial screen.
This is a finding about these rules, symbols, dates, and execution assumptions, not
all crypto momentum, breakout, or mean reversion strategies.

## Locked holdout: January–June 2026

| Rule | Net at 15 bps/side | Net at 35 bps/side | Closed trades | Worst drawdown at 15 bps |
| --- | ---: | ---: | ---: | ---: |
| Cash | 0.00% | 0.00% | 0 | 0.00% |
| Breakout | -9.96% | -21.69% | 138 | 16.70% |
| Relative momentum | -38.64% | -61.26% | 451 | 45.89% |
| Mean reversion | -1.74% | -2.40% | 7 | 2.72% |

**Evidence:** 100 individually checksum-verified Binance monthly archives, 18,240
hourly observations each for AAVE, PENDLE, SOL and TAO. Two offline runs produced
byte-identical [results and SHA-256 manifest](../../artifacts/phase2/frozen-comparison.json).
Breakout was +5.97% at the lower cost in 2024 development, then -13.90% in 2025 validation.
Mean reversion had only seven holdout trades, too few for a meaningful claim.

**User impact:** do not turn on these candidate rules as real-money signals. Phase 1
remains useful as a simulator. The exercise prevented a positive development result
from becoming an untested Telegram recommendation.

**Limits:** fixed retrospectively selected watchlist; no intrahour event ordering,
real depth, actual approval behavior, or venue fills. Costs are scenarios; the
hourly delay proxy is not a live implementation. All returns are simulated.

**Verification:** six new unit tests, Ruff and mypy passed. The full repository
suite had 220 passes, two skips, and the same six pre-existing main failures.
No Azure, Telegram send or exchange-account action in this phase.

**Next gate:** keep cash as the benchmark and isolate fresh hypotheses. Collect
timestamped sources forward before evaluating whether verified news adds value,
or test lower-turnover rules on genuinely new data. Do not retune these rules on
January–June 2026 and reuse it as if it were an unseen holdout.
