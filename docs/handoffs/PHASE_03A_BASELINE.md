# Phase 3A part 1: freeze a cheaper challenger before seeing the data

- Question: can a minimal breakout filter reduce turnover and beat cash and the original
  breakout under the same fee and delay assumptions?
- Calendar: December 2026 warm-up; January through March 2027 prospective decisions;
  April 1 UTC opening mark. Run only when official checksum-verified monthly inputs
  exist, including the April boundary archive. Do not replace this interval after seeing
  results or use either opened Phase 2 or protected P5C material.
- Venue and universe: Binance public spot, hourly TAO/PENDLE/SOL/AAVE USDT bars; reuse
  Phase 2's closed 4h candles and 30-day liquidity screen. Compare cash, passive
  allocated spot exposure, original breakout, and breakout with a fixed 50 bps buffer
  above the previous 20 closed 4h highs. The buffer is an entry filter, not a profit target.
- Primary: buffered vs original breakout and cash, 15 bps all-in per side and one extra
  hour of approval delay above Phase 2's structural one-hour lag. Report 0/1/2 extra
  hours crossed with 15/35 bps without tuning the rule. Passive starts at the first
  open without approval. Exit behavior and position sizing follow the original comparison.
- This is an hourly open proxy, not bid/ask reconstruction. It does not simulate
  discretionary rejections, intrahour spread/expiry or fills. Longer delays stress the
  information lag rather than imitate the deployed 15-minute expiry. No recommendation,
  statistical confirmation, or promotion is authorized by this screen.
- MoSCoW: must freeze assumptions, compare baselines, use checksum-verified data;
  should add per-asset/calendar evidence and uncertainty before any promotion; could
  add calibrated logistic after this slice; won't use RL or execute orders here.
- Next: use a frozen block-resampled comparison and per-asset breakdown, then test
  calibration using a separately planned forward split. Until prospective evaluation
  is available, use synthetic fixtures and keep cash as the fallback.

From the Phase 3A branch at repo root, once the inputs are available:

```powershell
python -m scripts.research.phase3a_replay --cache .local/phase3a-cache --output .local/phase3a-result.json --download
```

Before that date, the same command writes WAITING_FOR_PROSPECTIVE_DATA and exits 2
without downloading. Use a private scratch/cache directory; do not commit raw data.