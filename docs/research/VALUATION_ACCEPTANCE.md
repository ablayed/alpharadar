# Supervised comparison v2: frozen valuation acceptance

One local public Bitget BTC/USDT continuation only. Use the original six
policies, fixed shadow rule, execution window, fees, slippage and depth
model. Twelve cycles maximum, 15 minutes hard process deadline. Preserve
v1 and its 0/12 valuation coverage on its original worktree; v2 is a new
single-use directory. Never replay v1 against v2 rules or backfill its
missing marks. No restart after the one run, even on failure.

Before launch: clean exact SHA, all combined offline tests, Ruff, diff
check and independent examination. Write the exact v2 config before any
network request. Check its hash and verify each completed prefix.

**Engineering coverage passes only if** the session completes all 12
cycles, at least 10 cycles have a common admitted valuation across all six
portfolios, the final cycle is admitted by all six, and all recorded
attempts and accounting replay without integrity errors. Report numerator
and denominator per portfolio. A mark must be a genuine public observation
after the execution window, in timestamp order, fresh at evaluation,
with sufficient admissible depth. Bounded retries cannot extend execution.
Missing valuations or unmatched shadow observations remain unavailable.
A short witness cannot validate profitability or identify a winner.
