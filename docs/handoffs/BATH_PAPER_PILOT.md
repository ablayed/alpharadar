# Bath Azure paper pilot

Purpose: verify scheduled paper proposals and private Telegram approvals, not performance.
The normal application startup is deliberately excluded; it starts research training.
The standalone entry point uses only Telegram and public exchange quotes, with no real
order path or private account credentials. Its SQLite ledger is pilot-only.

- Must: verified private owner and dedicated bot; one instance; absolute expiry within 24h;
  hosting preflight under $5 and a host-side timeout; zero paid upgrades.
- Should: verify Telegram startup delivery, a manual scan/status and a simulated
  approval or expiry. No alert is expected if the unchanged paper rule finds no candidate.
- Won't: deploy P5C candidates, run ML, or migrate data from the old Azure account.

Run locally with `python -m src.paper_pilot` only after securely setting
`PILOT_TELEGRAM_TOKEN`, `PILOT_TELEGRAM_OWNER`, and an absolute Unix time in
`PILOT_EXPIRES_UTC`. Use `PILOT_DB` to set an isolated ledger path. Never run
the laptop and Azure pollers simultaneously. Azure must use a secure environment
variable for credentials and a never-restart container with a hard 24h process timeout.
Offline validation uses fake credentials and does not contact Telegram.
Local verification: Ruff clean; 11 focused paper/launcher tests passed; missing-config startup refused before polling.

Automatic path verification: the integration test calls the registered 300-second job without a user command, verifies silence without a signal, one prompt for a qualifying synthetic signal, no fill before owner approval, and a simulated fill using a fresh quote after approval. Twelve focused tests pass. The current Azure image is unchanged; no live candidate was forced.

Paper scan follow-up: [scan status and feed health](PAPER_SCAN_OBSERVABILITY.md).
