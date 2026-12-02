# Phase 1 handoff | Paper trade end-to-end

- **Delivered:** fixed four-hour breakout baseline from closed Binance spot bars, opt-in Telegram proposals and approval, a paper ledger, and credential-free replay. Existing briefings and scans are unchanged.
- **Day-to-day:** a fresh setup can show an entry range, stop, target, modeled costs, and expiry. Approval checks the current ask; an out-of-range or wide-spread setup is skipped. After entry, the simulator checks the bid for a stop, target, or timeout and logs the result. Use `/paper_status` for net realized P&L and closed-trade drawdown.
- **Why it helps:** this makes response delay, missed entries, and round-trip costs measurable. It does not show that the breakout is profitable, that an exchange would fill at these prices, or that paper stops cap losses.
- **Model assumptions:** 100 USDT simulated capital, 25 USDT per entry, 10 bps fee and 5 bps extra slippage per side, 35 bps maximum entry spread, 10 USDT realized loss gate, and 24-hour timed exit. No compounding into higher exposure. Venue snapshots are timed when received. Exit polling can miss intraminute moves; latency, order-book size, and stale venue updates are not fully modeled. No P&L is claimed before testing.
- **Environment:** offline Python replay needs no credentials or Azure. The opt-in bot needs a running host plus the existing bot configuration and access to Binance public data. No deployment or real Telegram send is part of verification.
- **Next decision:** compare the baseline with momentum, mean reversion, and no-trade on frozen chronological splits. Add news/X only as a distinct, measured experiment.

## Offline smoke test

From the repository root, run:

```sh
python -m src.paper tests/fixtures/paper_replay.jsonl --db /tmp/alpharadar-replay.db
```

Use a new DB path each run. The fixture is synthetic, not a market backtest. Event types are `propose`, `approve`, `pass`, and `quote`; `ts` is UTC epoch seconds in nondecreasing order. Quote events are processed once, not retroactively. See the fixture for fields.

## Verification on 2026-12-02

- Seven new tests passed; 16 passed with the existing scheduler and bot-output tests.
- Synthetic CLI replay closed one test position; no performance inference.
- Whole suite: 214 passed, 2 skipped, 6 failed. Unmodified main on the same environment had the identical six failures (two agent mocks, one JSON parser test, three verdict gate tests) and 207 passes. No fixes to unrelated paths are included.
