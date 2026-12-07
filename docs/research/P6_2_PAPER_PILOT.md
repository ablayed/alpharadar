# AlphaRadar P6.2: supervised paper pilot

P6.2 is stacked on P6.1 commit dfac7cb5bfb386bf7dd557af50550cd9ceeab14b.
It is not an investment strategy, confirmatory experiment, production deployment or
real order router. No account, credential or private market endpoint is used.

## Verify offline before a public run

From this isolated worktree on Windows:

- py -3.12 -B -m unittest discover -s tests/research -p 'test_p6*.py'
- ruff check --no-cache src/research/p61 src/research/p62 tests/research/test_p6*.py
- py -3.12 -B -m src.research.p62 --synthetic

Require all unit tests, stable synthetic output across fresh invocations, and independent
source review. The synthetic flow contains a genuine forecast decision, a simulated
fill at a later observed quote and reconciliation after reopening the state. Its
timestamps and balances are fictional. The output is not a profitability result.

## Supervised one-shot commands, after the verification gate

- py -3.12 -B -m src.research.p62 --public-once
- py -3.12 -B -m src.research.p62 --descriptive-watchlist

The first command runs one bounded BTC/USDT paper step (or resumes a pending step),
not a service. It uses public Bitget spot one-minute candles and unmerged top of book.
An order can only settle within its delay window using a fresh, actually observed quote;
it cannot derive a fill from a candle. TAO, PENDLE and AAVE are descriptive only,
with per-symbol failure reporting. No unattended or recurring process is installed.

The simulated account uses fictional 1,000 USDT and one 0.001 BTC clip. It applies a
150 USDT entry-notional cap, a 20 bps spread ceiling, 10% top-level participation,
a 2–10 second execution window, 10 bps paper fee per side and 5 bps adverse slippage
with outward rounding. These are test assumptions, not verified account fees,
measured fill quality, strategy settings to trade or a promise of liquidity.
Quote, clock, freshness, spread and size problems cannot create a live order; no private
exchange clients or order route exist here. A small fixed EWMA rule is only a plumbing witness.

The local SQLite journal lives under ignored .tmp/p62-paper/pilot.db. Decision and
settlement commits are atomic, and reopening reconstructs balances and pending intents.
Do not edit an active journal, sync it to Git or operate unattended. Keep the original
local record if investigating failures; this phase does not establish backup/restore
or multi-host operations. The hash chain detects accidental changes, not an adversary
able to rewrite the entire journal and hash. Live market observations are not locked
evidence, not production telemetry, and are not committed.

Bitget reference: https://www.bitget.com/legacy-docs/classic/spot/market/Get-Candle-Data
and https://www.bitget.com/legacy-docs/classic/spot/market/Get-Orderbook.
