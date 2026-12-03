# Rotation | prospective matched controls

**Status:** frozen pre-test implementation; synthetic verification only. No historical
or prospective market data was examined or loaded for this phase.

**Question.** On a fresh quarter, does the existing single-coin shadow rotation signal
add value beyond standing passive exposure and its own causal cash schedule? Earlier
full-allocation passive performance was descriptive, not exposure comparable.

## Fixed protocol

- **Calendar:** Apr 1 00:00 through Jul 1 00:00 UTC 2027, end open is liquidation only.
  March is feature warmup only (pre-start closes/volume; no March trades, labels,
  report metrics or parameter tuning). Jan–Mar remains reserved for the already
  frozen Phase 3A baseline. Any future data runner must refuse execution before
  Aug 1 2027 UTC and until all fixed-universe month archives and official checksum
  sidecars for Mar–Jul are available. July contributes only the terminal opening.
  Record expected object names, checksums and schemas; fail closed on missing/tampered
  data or an in-window context gap. **This branch includes no archive reader, market
  runner or release switch**. A future implemented data gate is required before use.
- **Universe:** TAO, PENDLE, SOL and AAVE spot / USDT. Full fixed universe required;
  re-run all four predeclared exclusions, rather than selecting an asset subset.
- **Signal:** unchanged Phase 2 completed 4-hour bars, prior 180-bar liquidity screen
  and 28-bar momentum. At each midnight-close feature keyed 01:00 UTC, select the
  best eligible coin iff there are two or more eligible coins and its momentum
  strictly exceeds both zero and eligible cohort mean. A missing record is an
  input failure, not a flat signal. No private quotes, fitting or tuning.
- **Equal entry cap:** 25% of initial equity total per exposure unit for each active
  book, with residual cash. Caps constrain entry debits inclusive of fees, not
  mark-to-market drift; all prices measured at hourly opens. Same 15/35 bp per
  side and +0/+1/+2h beyond the existing one-hour structural lag.
- **Fixed passive control:** buy an equal-dollar basket of all cohort assets at the
  first executable decision time regardless of the winner, and hold it to the
  terminal open. Basket total entry debit ≤25%; the 75% reserve earns zero. Same
  cost and entry timing as the hypothetical first rotation decision. It has a
  larger time-in-market when rotation is flat, and not exactly equal realized
  exposure, so report average marked exposure and concentration for both.
- **Causal cash-schedule diagnostic:** when today's already-published rotation
  instruction is active, enter the equal-dollar cap basket if currently flat;
  hold it as long as the rotation instruction remains active, regardless of
  winner changes. When the instruction becomes flat, exit at the same delayed
  open. It matches timing and entry budget, not realized exposure or turnover.
  It has no ex-post exposure rescaling, hindsight, or coin selection.
- **Reporting:** cash, rotation and both controls across the full frozen grid;
  all exclusion cohorts at 15bp/+1h primary and 35bp/+2h stress. Report net
  return, drawdown, turnover, completed positions, average pre-liquidation hourly
  marked exposure, peak coin weight and each coin’s share of invested value-hours.

## Stop rule and use

No additional paper review if rotation fails to strictly beat cash and both controls
at primary or stress, any one-coin exclusion does not beat the same controls at
both scenarios, primary completes fewer than 20 positions, any coin accounts for more
than 50% of invested value-hours at primary or stress, or drawdown exceeds 15% at
either. Evaluate all checks, not only the favorable ones. A pass is merely a
prerequisite for additional paper review and uncertainty analysis, never live promotion.
Hour-level fills are approximate and do not demonstrate that a 15-minute approval
would fill. This protocol and all selections are fixed before observing the window.

```sh
python -m scripts.research.rotation_passive_match --synthetic
```

This prints only deterministic toy results and rule checks; it opens no credentials,
markets or archives, and does not modify Azure, Telegram or the paper pilot.
