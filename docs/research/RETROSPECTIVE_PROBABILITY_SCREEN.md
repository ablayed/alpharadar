# Retrospective 2025 daily probability screen

This is a fixed follow-up on the same selected 2025 cohort, not independent
validation. The module has no loader and makes no network requests.

- At 00:15 UTC use the existing contiguous 25-hour lookback and registered
  15-minute candle availability lag. Predict whether a 100 USDT gross-notional
  long selected then, entered at 01:00, and exited at the following 01:00 would
  have positive net P&L after base cost (35 bps per side BTC/ETH; 60 bps alts).
  A label is treated as available at scheduled exit plus 15 minutes.
- Train pooled across the five symbols, fixed once for Q2, Q3 and Q4 using
  expanding earlier-day samples only. Exclude any training label reaching
  evaluation start and any test label reaching evaluation end, including at
  equality. No optimization. The baseline is Beta(1,1)-smoothed empirical
  frequency. Logistic features are unchanged 4h return, 24h return, and the
  standard deviation of the last 24 hourly returns, standardized on training
  only. Fixed mean log-loss plus L2 0.1 (unpenalized intercept); deterministic
  200 full-batch steps at 0.2. Require 60 eligible training rows.
- Score the shared forecasts with Brier and log loss, excluding unavailable
  labels from scores but counting them. An admissible label needs every hourly
  bar from entry through exit; a later gap never cancels an assumed entry.
  Record the forecast and loss per row.
  An observed return is a label even if a fill can't be assumed, so diagnostic
  forecast accuracy and modeled economic usefulness can disagree.
- Per model choose at most one candidate per day: highest probability >=0.60,
  breaking ties by symbol ascending, then inspect simulated execution. No
  alternate on a missing open or insufficient size. Require each gross order
  to fit 0.1% of the prior available hourly quote volume; do not use its own
  hour's volume or the candle that closes at the exit timestamp.
- Reuse the same selections through one-way cost scenarios 20/35/60 bps for
  BTC/ETH and 30/60/110 for alts. Report exposure as completed notional-hours
  and cumulative opening notionals rather than portfolio weights/equity.
  Each opportunity uses its own hypothetical fixed clip: the sums do not
  imply a self-financing portfolio. A missing exit leaves total net P&L
  unavailable and is counted separately; completed-only aggregates remain
  labelled. Candle opens are references, not executable quotes.
