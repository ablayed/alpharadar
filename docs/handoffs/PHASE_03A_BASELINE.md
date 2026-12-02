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
## Known-data rehearsal (separate; no promotion)

The companion runner only accepts June–December 2024 archive months plus the January 2025
file's opening boundary. It verifies the 32 public archives against both the provider's
checksums and the hashes recorded in the original Phase 2 comparison. The decision interval
is July–December 2024, already-seen Phase 2 development data. It cannot load Phase 2's 2026
holdout, the P5C research data, or the prospective Phase 3A window.

    python -m scripts.research.phase3a_development --cache .local/phase3a-dev-cache --output .local/phase3a-dev-result.json --download

Omit --download for a network-free rerun. Aggregate evidence, per-asset details and
archive hashes are in artifacts/phase3a/development_rehearsal.json. No raw archives are
committed. At 15 bps per side and one extra hour, the fixed breakout returned +4.30%
from 181 closed trades; the buffered rule returned +16.40% from 150, with maximum
drawdown falling from 12.81% to 10.49%. Cash returned 0%. Passive exposure rose
75.52% with a 41.20% drawdown, illustrating the strongly directional known window.
Under 35 bps and two extra hours the buffered rule lost 9.27% and the fixed breakout
lost 13.13%; both failed to beat cash. This is not evidence of an edge or a reason to
retune the prospective threshold. Next: inspect asset concentration and fill assumptions
on development data while leaving the prospective study and paid deployment unchanged.

## Known-data slower-cadence check

The 8h variants keep the 4h bars and indicator calculation unchanged and observe only
alternating 4h close slots. Offset 0 uses 00:00/08:00/16:00 UTC closes and offset 4
uses 04:00/12:00/20:00. Both offsets were included; neither was selected from results.
Cash and the full 4h reference share the same 15/35 bps cost and 0/1/2h extra-delay grid.

At 15 bps per side and one extra hour, 4h returned +4.30% (181 trades), 8h offset 0
returned -0.06% (120), and 8h offset 4 returned +3.79% (116). All 8h variants
reduced turnover in that cell but neither improved the 4h net return. At 35 bps
and two extra hours the same returns were -13.13%, -16.54% and -10.55%; cash
was flat. The lower frequency alone does not survive execution stress. This
development comparison is not a reason to choose an offset or change the forward protocol.

    python -m scripts.research.phase3a_development --cache .local/phase3a-dev-cache --output .local/phase3a-cadence.json --cadence

See artifacts/phase3a/development_cadence.json for all scenarios and input hashes.
