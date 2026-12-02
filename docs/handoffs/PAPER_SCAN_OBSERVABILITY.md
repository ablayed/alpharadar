# Bath pilot follow-up: paper scan observability

- **Why:** A zero-alert scan did not show whether the strategy found no setup or the feed could not be evaluated.
- **What changed:** `/paper_scan` reports per-symbol fresh/no setup, outside the existing 15-minute window, stale or incomplete candles, feed failure, or alert processing outcome. It shows the latest closed candle timestamp when available. `/paper_status` also shows the last completed scan and its UTC time since process startup. Scheduled scans update the snapshot without sending a status message. A stale feed means the latest expected UTC four-hour candle was missing, rather than a healthy feed being outside the signal window.
- **Scope:** No cadence, strategy parameters, approval behavior, spend, holdout, or deployment change. Scan snapshots are in-memory and reset on restart. This reports health at the time of the last scan, not continuous feed availability.
- **Tests:** The isolated pilot's registered manual commands and scheduled handler were exercised with a fake Telegram bot, synthetic venue candles, and simulated feed errors. No live bot messages or deployment changes.
