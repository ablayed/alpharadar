# AlphaRadar: supervised operational verification

Stacked on the P6.2 review candidate. No credentials, real orders, locked
data, production, cloud spend, or unattended process. Keep published P6.1
and P6.2 branches unchanged during this local phase.

## Acceptance matrix

| Gate | Minimum evidence |
| --- | --- |
| Causality | Offline regressions for clock skew, stale and future observations, delayed responses and event/receipt/availability order. No data available after decision contributes to it. |
| Automation | Bounded supervised CLI completes two independent sessions with at least two distinct one-minute decisions each, or explicitly records why a step could not decide. No catch-up orders. |
| Recovery | Reopen and reconcile after every step; duplicate same-minute attempts leave journal row count and digest unchanged; expire unfillable pending decisions explicitly. |
| Execution | Fees plus adverse price slippage, spread ceiling, eligible timing and top-level liquidity enforced on synthetic fills. Public abstention or no fill is valid evidence, not a reason to manufacture one. |
| Valuation | Fresh bid-side liquidation marks net of modeled costs; unknown/stale marks explicitly unavailable; compare cash and BTC buy-and-hold on matching marks. Show fees, turnover and drawdown; vary cost assumptions without claiming counterfactual fills. |
| Radar | BTC, ETH, TAO, PENDLE and AAVE use the same provider; gaps and unaligned bars do not become relative-strength signals. Results are descriptive, not trade instructions or validated strategies. |
| Review | Independently review code and exact-SHA combined tests, lint, duplicate handling and scope; preserve public-run reports locally. |

On Windows from the isolated worktree with Python 3.12 available:

```powershell
python -B -m unittest discover -s tests/research -p 'test_p6*.py'
python -B -m src.research.p62 --synthetic
python -B -m src.research.p62 --public-session --session-steps 2
python -B -m src.research.p62 --descriptive-radar
```

Run the public commands only after offline verification. Two independently
invoked bounded sessions are an engineering smoke, not an uptime or economic
sample. Respect the candle cadence; do not add a waiting period unrelated
to a measurable check. No scheduled start or unattended deployment follows
from this verification. Recommend a next step explicitly after inspection.

Decision and fill records survive process restart in SQLite. Valuation marks
are session-scoped and should be captured in the local JSON report, not
committed to Git. The BTC comparator buys one strategy-sized clip at the
opening ask with modeled costs and keeps the rest in cash, so it is not an
all-in BTC benchmark. Exit-side marks are hypothetical liquidation values,
not realized returns. Cost sensitivity reprices witnessed fills only.

Early economics are descriptive and exploratory: report P&L after modeled
friction, cash and BTC comparisons, drawdown and turnover where observable.
Do not infer the cost of abstention from hindsight picks; quantify it only
with a separately frozen, causally replayed comparator. A five-symbol radar
cannot establish sector performance without defined, representative baskets.

## Next exploratory comparisons

Start with cash, same-venue BTC buy-and-hold, then the existing BTC trend
baseline. Time-series momentum is a candidate, not evidence that a minute-scale
rule survives friction ([Liu and Tsyvinski, 2021](https://doi.org/10.1093/rfs/hhaa113)).
A volatility gate is a separate ablation; the result on traditional factors
does not transfer automatically to crypto ([Moreira and Muir, 2017](https://doi.org/10.1111/jofi.12513)).
Keep every tried variant and its net results, including negatives; choosing the
winner from many trials makes its observed edge optimistic
([Bailey et al.](https://doi.org/10.21314/jcf.2016.322)). No confirmatory runs.
