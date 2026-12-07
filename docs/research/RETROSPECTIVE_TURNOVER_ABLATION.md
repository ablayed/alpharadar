# Retrospective turnover ablation (2025 exploration)

Freeze these four configurations before outcomes are computed. The first
screen's after-cost results motivated this diagnostic; using the same year
makes this selection evidence, not independent validation. Do not optimize these
settings on the folds or rank additions based only on these comparisons.

| Variant | UTC decision cadence | No-trade band |
|---|---:|---:|
| Baseline | Every 4h at :15 | Off |
| Cadence only | Once per UTC day at 00:15 | Off |
| Band only | Every 4h at :15 | 5 percentage points |
| Both | Once per UTC day at 00:15 | 5 percentage points |

Test only unchanged 24h momentum and relative-strength signals. The band
suppresses a nonzero target deviation at or below 5 percentage points of
decision-time equity using each asset's last eligible close, for buys and
sells. Remaining orders use the original target, not the nearest edge.
This can hold small unwanted positions longer. The 80% cap remains a target,
not a guaranteed realized cap; report any marked breaches. Maintain identical
4h valuation cadence, terminal open, cash, static hold, cost scenarios and
liquidity rules. The dynamic equal-weight comparison keeps each variant's
decision cadence and contemporaneous planned exposure, but does not apply
the no-trade band to its much smaller per-name targets. Realized exposure
can differ and is not a matched control for that mechanism.

Report every fold and scenario, net and same-fills gross P&L, traded friction,
turnover, marked exposure/drawdown, failed orders, suppressed orders and mark
coverage. Compare each variant to its exact native screen rule, not an
approximation and not the unavailable original P4 trend strategies. Cost saving
without improved net results is a negative outcome; any improved results on
this selected year remain explicitly exploratory.
