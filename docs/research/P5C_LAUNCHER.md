# P5C launcher (P5C-1c) - handover

Status: manifest **v3** is frozen and registered. The scientific specification is unchanged. No protected
value was read, no claim exists, no `HOLDOUT_*` record exists.

| Item | SHA-256 |
|---|---|
| manifest v3 (authoritative, supersedes v2) | `86f9209493d96df1f8e6297c9f0a7fcea8cc283a8f1a3e0fcbb03dd3079a1da7` |
| evaluation spec (unchanged) | `b31b850752bfee2d46433c4d6b3c9e4ec98eb1e33b863ec973309615f9a9c5a5` |
| specification amendment (registered before v3) | `253838c7a22514d0b439f9e8fd5a12369e519c72785b87bf6abbd818c273f14c` |
| manifest v2 (superseded, retained) | `b456869c9f3645047abeaedfe3f0135052d80b3904fb644cd7315875f6ec5c26` |

## The two commands (you run them, from the repository root)

```powershell
.\.venv\Scripts\python.exe -m src.research.p5c.open_holdout --dry-run   # 1. writes nothing
.\.venv\Scripts\python.exe -m src.research.p5c.open_holdout             # 2. the one-time opening
```

The launcher accepts no other option. The opening asks you to type exactly
`J'AUTORISE L'OUVERTURE UNIQUE DU HOLDOUT`. Exit codes: 0 complete, 2 refused before any claim,
3 authorisation write failed, 4 `AUTHORISED_NO_CLAIM`, 5 claim consumed before any read, 6 post-claim
incomplete/deficient, 130 interrupt.

## Blockers from the P5C-2 audit and their fixes

| # | Blocker | Fix |
|---|---|---|
| 1 | No safe token intake | VERIFIED: one launcher; token is `secrets.token_hex(32)`, in memory only, never printed, logged, stored or on argv/environment; only its SHA-256 is recorded |
| 2 | Weak token rule, shadowing authorisation | VERIFIED: token must be exactly 64 lowercase hex; exactly one `HOLDOUT_AUTHORISATION` record, bound to this run's nonce and PID; a later record cannot shadow it |
| 3 | Overridable guard arguments | VERIFIED: production entry points take no override; a non-production context is refused outside pytest; the test-only API cannot be imported outside pytest and is unreachable from the launcher; raw pre-claim errors are wrapped as `OpeningRefused` (PRE_CLAIM); post-claim failures are `ClaimConsumed` (POST_CLAIM) |
| 4 | Promised post-claim gates missing | VERIFIED: locked-label identity, bar-content identity, bar coverage, then the unchanged `value_gate` and `tail_gate`, in that order |
| 5 | Results only in memory | VERIFIED: H_A, H_B, summary are written atomically as each completes, then `HOLDOUT_RESULT_RECORDED`; any failure (incl. Ctrl-C) writes `deficiency_record.json` + `HOLDOUT_DEFICIENCY` |
| 6 | Claim could be consumed with no read | VERIFIED: mandatory pre-claim readiness (model/policy dry-load, name-only existence checks, writability probes, calendar/cap/config check, registered-digest consistency) |

## Approved decisions (recorded in the amendment)

- GAP 1: after the claim, one integrity-only read of the whole locked label file reproduces P4a's original
  `table_hash`; only the digest leaves the reader. VERIFIED: the function reproduces the development file's
  recorded hash after a Parquet round trip.
- GAP 2: BTC 260 days, ETH 10 days (the registered engine). VERIFIED by source audit: TB1 trades only BTC,
  BTC-TREND uses BTC only, ETH needs only the 7-day liquidity median.
- GAP 3: after the claim, the registered per-symbol content hash is recomputed for every consumed symbol
  (BTC, ETH and all symbols of the authorised labels), including months after 2026-09, digest only.
  VERIFIED: reproduced on 25 of 25 development-only symbols.

## What the dry run does and does not do

It runs the authoritative-manifest, dependency-hash, environment, previously-used, model/policy dry-load,
name-only protected-input, writability and calendar/cap checks. It reports authorisation-record validation and
all post-claim gates as `NOT_EXECUTED`. `PRECLAIM_TECHNICAL_CHECKS_PASS` does not mean the protected data are
complete. The real opening repeats every pre-claim check right before it writes the authorisation record.

## Limitations and remaining risks

- LIMITATION: the typed phrase is a local human acknowledgement, not a cryptographic identity check.
- LIMITATION: if a crash leaves an authorisation record without a claim, the single-record rule blocks a second
  authorisation (`AUTHORISED_NO_CLAIM`); reopening then needs a new approved freeze.
- LIMITATION: a forced kill or power loss may prevent the deficiency record; the claim file is then the final
  fail-closed evidence. No universal crash recovery is claimed.
- LIMITATION: bar content of symbols outside the consumed set is not verified.
- LIMITATION: HOLDOUT-mode code has run end to end only on synthetic data (real math, real gates); the real
  protected data are untested until the opening.
- RISK: readiness requires the BTCUSDT/ETHUSDT `month=03..10` partition files by name. If `month=10` is absent
  the dry run fails before any claim.
- RISK: any post-claim deficiency (identity mismatch, coverage, IMMATURE tail, missing BTC date, final-mark
  tail) consumes the single claim. Nothing is retried or shortened.
- INFERENCE: the identity reads re-hash several million bar rows at about 17.7k rows/s, so a real opening may
  take several minutes before H_A starts.
- Carried over: the h14 model is coarse (best_iteration=1); H_B has accepted low power.

## RECOMMENDATION

Run the dry run. Open only if it prints `PRECLAIM_TECHNICAL_CHECKS_PASS` and you accept the printed risks.


## P5C-1c verification closeout (2026-12-02)

- **READY_FOR_USER_DRY_RUN.** P5C-specific suite: 162 passed. Full collection, run in memory-bounded batches: 717 passed, 1 known failure, 2 skipped across 76 test modules.
- The sole failure is the pre-existing LLM wrapped-array parser test; Ruff and strict mypy passed (117 research source files).
- Verified 91 manifest entries, all three frozen protocols, and 243 unchanged frozen files. Rehearsal H_A, H_B and summary are byte-identical across v1, v2 and v3.
- No protected evaluation, opening record, or claim. This closeout did not run the operator dry run and supplies no opening authorization.
- Evidence: `artifacts/p5c/P5C1C_VERDICT.json` and `artifacts/p5c/manifest_integrity_v3.json`.
