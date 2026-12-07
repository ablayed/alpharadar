# Single-use local paper trial

No exchange credential or real order. BTC uses the unchanged P6.2 execution
policy; the multi-asset radar is descriptive and not connected to the order
path. PR history: P6.1 -> P6.2 -> PaperOps trial.

## Start gate

Use the isolated worktree, exact reviewed SHA, Python 3.12, a clean diff,
passing combined `test_p6*.py`, Ruff, and matching synthetic output from
two fresh invocations. Have an independent reviewer verify the exact candidate.
Run the trial once with five cycles 65 seconds apart. Internal deadline is
390 seconds; invocation must also have a 420-second watchdog. No scheduled
runner, automatic relaunch, system sleep changes or long-lived service.

From the isolated worktree, with the verified Python on PATH:

```powershell
python -B -c "import subprocess,sys; subprocess.run([sys.executable,'-B','-m','src.research.p62','--unattended-trial'], timeout=420, check=True)"
python -B -m src.research.p62 --trial-status
```

The trial uses a separate 1,000 USDT simulated account. A process lock
prevents concurrent runners against it. A durable trial reservation means
an existing trial state is never silently resumed. Reopening the state is
for reconciliation, not for sending follow-up orders. On interruption,
report the last completed health record and any in-flight marker, and
reconstruct the journal before considering further work. Do not remove
the reservation to get a second attempt. Keep evidence local and ignored.

## Acceptance and interpretation

- Log UTC and elapsed monotonic time. Stop on unsafe clock discontinuities,
  deadline, cycle limit, or integrity failure. No catch-up cycles.
- Each cycle records intent to start and either a reconciled result or
  an incomplete/failure state. A duplicate minute must not append a decision.
- Retry only valuation data, within explicit attempt/time bounds; never
  substitute a stale quote or lower its depth threshold to get a mark.
- Show coverage, missing quotes, zero activity, abstention and failed
  execution separately. Drawdown is based on admitted marks only.
- Compare cash and a costed strategy-sized BTC clip on the same valid
  opening/closing observations and starting equity; do not treat either
  an unknown mark or a missing comparator as zero. Report marked exposure
  and realised/unrealised P&L net of modeled costs, separately.
- A short trial checks reliability, not profitability. No strategy is
  validated or promoted by this run.

## Exploratory hypothesis backlog

Freeze costs, quality checks and participation thresholds before replay.
Compare the unchanged BTC policy with cash, costed BTC buy-and-hold, and
the existing BTC trend baseline; report unchanged alternatives as well as
negative results. Next compare slower aligned momentum against a no-momentum
control and separately ablate a volatility filter. Match execution horizon,
fractional capital and timestamps. Compare liquidity-qualified descriptive
rankings only with separate causal replay on approved consumed data.

The initial ranking uses aligned 10-minute BTC-relative return, sorted high
to low with a stable symbol tie-break. Unaligned or unavailable inputs are
unranked. A possible next ranking baseline compares the same return only
within a prespecified minimum depth and maximum spread; evaluate coverage,
net forward return and drawdown rather than choosing a cutoff after seeing
the outcome. Neither ranking implies a trade recommendation.

For opportunity cost of abstention, freeze a shadow comparator that uses
the same eligible quotes and recoverable marks. Separate data-quality
abstentions (no valid causal reference, unavailable) from forecast
abstentions, then compare paired net results; avoid post-hoc best buys,
overlap double counting and gross close-to-close estimates. The one-shot
trial has no such comparator, so the attribution is explicitly unavailable.
