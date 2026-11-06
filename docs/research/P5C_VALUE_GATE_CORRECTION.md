# P5C-1 correction v2 — `value_gate` contract conflict

**Status: READY_FOR_P5C2_REVIEW (v2 freeze).** This supersedes the v1 freeze for P5C-2 purposes. The holdout remains unopened: zero protected-value reads, no opening claim, no `HOLDOUT_OPENING*` registry record, no access-log entry. Nothing is staged or committed.

## Original defect and corrected behaviour

- **Defect (VERIFIED by source and fixtures):** `value_gate` in `src/research/p5c/ha.py` failed the opening on any censored BTCUSDT label row (codes `CENSORED_BY_GAP`, `CENSORED_END_OF_SERIES`, `NO_DATA`). `label_spec_v1` excludes censored rows from evaluation; it does not treat them as errors, and the frozen spec text lists only the `IMMATURE` and 214-BTC-date conditions. Development has 27 censored BTC h14 rows out of 2,981, so a legitimate BTC censoring could have consumed the one-time claim.
- **Corrected behaviour:** fatal only for (a) an eligible (`reason == 0`) `IMMATURE` row on an authorised decision date, meaning global outcome data ends before 2026-10-13 23:00, and (b) a missing BTCUSDT decision-date record. Present-but-censored rows of any symbol are excluded by `rows_for` and counted informationally (`btc_rows_present_but_censored_informational`), never as a deficiency.
- G1 needed no reinterpretation: `IMMATURE` is a dataset-wide condition (endpoint slot later than the last bar of the whole dataset) and is distinct from a symbol's own series ending (code 2).
- Untouched by design: label construction, population eligibility, `quality`, thresholds, episode anchors, statistical methods, model predictions, the evaluation spec. The source hashes of `evaluate_cell`, `build_frame`, `tie_diagnostics`, `_boundary_ties`, `endpoint_bar_open_slot`, `FrozenModels`, `overall` and `rows_for` were recorded before the edit (`value_gate_correction_v1.json`) and are asserted unchanged by a test.

## Changed files

Source: `ha.py` (the gate), `guard.py` (authoritative manifest resolution), `constants.py` (v1/v2 paths), `freeze.py` (versioned freeze and supersession), `evaluate.py` and `rehearse.py` (versioned output names, comparison with the previous rehearsal), `readiness.py` (design issue recorded), `verdict.py` (v2 verdict). Tests: `test_p5c_contract_audit.py` (conflict test replaced by seven contract regression groups), `test_p5c_engine.py` (artifacts now read v2; supersession and byte-comparison tests), `test_p5c_guard.py` (four authoritative-manifest tests). New records: `value_gate_correction_v1.json`, `holdout_model_manifest_v2.json`.

## Versioning

| | SHA-256 |
|---|---|
| v1 manifest (superseded, file retained unchanged) | `9c44ec32e128e8049e4c3fed9f61532b743141402606f6becd91950d9b0ae5b2` |
| v2 manifest (authoritative; `supersedes` points to v1) | `b456869c9f3645047abeaedfe3f0135052d80b3904fb644cd7315875f6ec5c26` |
| Evaluation spec (unchanged) | `b31b850752bfee2d46433c4d6b3c9e4ec98eb1e33b863ec973309615f9a9c5a5` |
| Correction record | `3f429ffcea689903630e42972d86523557a2d62244e96724d1b41f0663e4af57` |

New registry entries, in order: `p5c1-value-gate-correction-v1` (recorded before any code change), `p5c1-freeze-v2` (registration), `p5c1-freeze-v1-superseded`, `p5c1-rehearsal-v2` (`RUN_STARTED`, `RUN_COMPLETED`), `p5c1-handover-v2`. The v2 hash was registered before the new rehearsal started. Existing entries are untouched (append-only against HEAD verified).

The guard no longer defaults to a hard-coded manifest: `authoritative_freeze` takes the latest `P5C_FREEZE_REGISTRATION` whose manifest is not in a `P5C_FREEZE_SUPERSEDED` entry, refuses a supplied manifest that is not that one, and refuses if every freeze is superseded. The registry holds the manifest hash; the manifest never holds the registry hash, so there is no cycle. The v2 manifest covers every changed module.

## Verification

- Two corrected rehearsals are byte-identical to each other and to the v1 rehearsal (H_A, H_B and summary hashes equal). This is expected: `value_gate` runs only in HOLDOUT mode, so it cannot move any rehearsal number. All outputs remain `REHEARSAL_NOT_EVIDENCE`.
- Benchmark reproduction from 2022-07-01: maximum difference 0.0 USDT, identical fills and positions. Feature builder equals stored `features_v1` (max abs difference 0.0).
- 84 P5C tests pass; full suite 639 passed, 2 skipped, 1 failed (the known `test_llm` case); Ruff and mypy (109 files) clean.
- All 81 manifest hashes, the three protocols, 243 frozen P2-P5A files, the v1 manifest bytes and the append-only registry were re-verified. Zero protected-value reads, zero opening claims.

## Still unverified until the single opening

Canonical hourly coverage 2026-03..2026-10, locked-label coverage and tail maturity, universe membership and label-quality inputs remain `UNKNOWN_FROM_METADATA`. A deficiency found by the post-claim gate (eligible `IMMATURE`, missing BTC date, final-mark tail) still consumes the claim.

## Open P5C-2 design issue (not authorised here)

A pre-claim Parquet-footer inspection (row counts and timestamp min/max of the 2026-03..2026-10 partitions and the locked label file) is **not authorised**. A footer carries statistics for every column, including outcome columns, so it is not a filename-only check, and it would change the guard's read order. It needs its own versioned decision in P5C-2. The present readiness report uses only manifests and listings.

## Remaining technical risks (unchanged)

Coarse final h14 model (median 4 distinct scores per date; 87.3% of controlled candidate picks decided by the historical alphabetical-symbol tie rule); HOLDOUT-only code paths exercised by fixtures only; H_B compares two nearly identical policies (accepted low power).
