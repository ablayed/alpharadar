# P5C-1 — Frozen holdout manifest, evaluation engine and development rehearsal

> **Correction (v2):** the `value_gate` described below was corrected before commit and the v1 freeze is superseded; see `P5C_VALUE_GATE_CORRECTION.md`. The authoritative manifest is `holdout_model_manifest_v2.json` (`b4568696...`); the evaluation spec hash `b31b8507...` is unchanged.

**Status: READY_FOR_P5C2_REVIEW.** This block prepared the single protected-holdout evaluation (2026-03-01..2026-09-30). It read no protected value, opened no holdout, created no opening claim, committed nothing. Every rehearsal number is `REHEARSAL_NOT_EVIDENCE`: the frozen models saw this stand-in period (2025-06-02..2025-12-31) in training, selection or calibration.

## Approved prospective clarifications (registered before implementation)

`artifacts/p5c/prospective_clarifications_v1.json`:
- **G1** H_A outcome-only tail through 2026-10-14T00:00Z (exclusive bar-open); last outcome bar opens 2026-10-13 23:00. Post-September values may only mature authorised outcomes. Insufficient coverage fails closed after the claim; the window and the test are never shortened.
- **G2** H_B: `last_day` 2026-09-30, last Monday decision 2026-09-28, final as-of mark 2026-10-01 00:15, last permitted bar open 2026-09-30 23:00; any bar opening at or after 2026-10-01 00:00 is refused. Role caps are separate for H_A features, H_B market and H_A outcomes.
- **G3** Both hypotheses are kept unchanged (alpha 0.025 each, no transfer). H_B's low power (TB1 is nearly BTC-TREND) was known and accepted before opening.
- **G4** Tie rules recorded exactly (below). Manifest location `artifacts/p5c/` is a prospective location amendment of the path named in the frozen holdout protocol.

## What was built (`src/research/p5c/`)

| Module | Purpose |
|---|---|
| `access.py` | Role-aware `DataAccess` (checks mode, role, date caps before any loader runs) and a process-wide read trap on `pyarrow.parquet`, `open`, `Path.read_*`. REHEARSAL refuses any protected or mixed path. |
| `guard.py` | One-time opening guard: nine preconditions, exclusive `O_EXCL` claim file, fsync'd registry reservation, then and only then a claim object. Interrupted attempts stay "potentially opened". Token is stored only as SHA-256. |
| `features.py` | `features_v1` builder with an explicit bar-open cap that opens only partitions below the cap. Equal to the stored features on 21,300 development rows: max abs difference 0.0, identical NaN masks and feature order. |
| `ha.py` | H_A: loads the frozen h14 LightGBM and B3, scores, `evaluate_cell` (calls the frozen `paired_controlled`, `natural_comparison`, `component_p`), tie diagnostics, post-claim `value_gate`. Reproduces the frozen P5A primary-cell controlled/natural lift, SE and p exactly. |
| `hb.py` | H_B: `WindowConfig` (drops only the frozen "window may not reach the holdout" check; HOLDOUT mode only), explicit bar-open cap loader, TB1 versus BTC-TREND on the unchanged simulator, B13 with the 14-day bootstrap, separate p and observed-drawdown conditions, `tail_gate`. |
| `evaluate.py` | One `run_evaluation(mode, claim)` used by both modes; `rehearsal_main` (no HOLDOUT option) and `holdout_entrypoint` (P5C-2 only, never executed here). |
| `freeze.py`, `rehearse.py`, `readiness.py`, `verdict.py`, `clarify.py` | Spec/manifest writer with import-closure hash coverage, rehearsal + verification, metadata-only readiness, verdict, clarifications. |

## G4 tie audit (VERIFIED)

- Saved h14 model: 3 trees = 1 boosting iteration x 3 classes, 15 leaves each, 15 distinct leaf values per tree. `best_iteration = 1` is one iteration, not one tree. Feature order equals `features_v1.NAMES`.
- Controlled top-k: `compare.topk_mask` uses a stable `np.lexsort((0, -score))`; ties keep **input row order**. The historical order is day ascending then symbol ascending by code point (`rows_for`), verified on the stored `P4A_PURGED_TEST` frame. The raw function is order dependent; the evaluator sorts by (day, symbol) first, which reproduces the historical order exactly (shuffle-invariance tested). No new tie rule, tolerance or limit was introduced.
- Natural policy: `score >= frozen threshold` (equality selects); thresholds are `method="higher"` quantiles.
- **Rehearsal diagnostics (final model, stand-in window):** median 4 distinct candidate scores per date over about 100 rows (B3: 100); 16 episode dates; boundary ties on 16/16 dates; 961 rows tied at the boundary; **192 of 220 controlled candidate picks (87.3%) are decided by boundary ties** (B3: 0); 66 candidate rows exactly at the natural threshold (B3: 1); realised natural coverage 25.5% (B3 13.8%), not forced to 10%.
- **RISK:** the controlled comparison for the final one-iteration model is largely decided by the alphabetical-symbol tie rule. The rule is deterministic and historical, so this block did not change it; the holdout controlled lift will carry that artefact. Development models had a median of 62 distinct scores per date, so the development controlled evidence does not transfer to this final model one-for-one.

## Rehearsal (all `REHEARSAL_NOT_EVIDENCE`)

H_A: `DO_NOT_REJECT`, p_joint 0.4035 (controlled lift +0.0091, natural lift +0.0308). H_B: `NON_REJECTION_OR_GATE_FAILED`, B13 0.0, p = 1.0 (TB1 and BTC-TREND identical, SE zero, drawdown 18.70% both). Two full runs were byte-identical. 169 data reads, all `DEVELOPMENT`, zero protected reads, zero trap denials.

**Benchmark reproduction (separate test):** BTC-TREND and TB1 replayed from 2022-07-01 with 2,000 USDT through the evaluator's own loader and runner match the saved P5B equity (all 1,281 days, hence the 214-day overlap) with maximum difference 0.0 USDT (tolerance 1e-9), identical fills and position shares. The explicit bar-open cap gives results identical to the frozen default loader. The fresh 2025-06-02 portfolio is never compared in absolute terms with the 2022-start portfolio.

## Metadata-only readiness (`data_readiness_v1.json`)

`AVAILABLE_BY_METADATA`: source-archive inventory lists BTCUSDT/ETHUSDT 1h archives for 2026-03..2026-09 (and 2026-10) with checksum files; pre-holdout lookback inputs (features through 2026-02-28); frozen dependency files. `UNKNOWN_FROM_METADATA`: canonical hourly coverage per month, locked-label coverage and tail maturity, universe membership, label-quality inputs. `MISSING_BY_METADATA`: none can be established. `READY_FOR_OPENING` is not concluded.

## Freeze and verification

Order: implement, test, fix, freeze source, write spec, write manifest (80 files, import-closure coverage), register both hashes, then rehearse. Spec `b31b8507...`, manifest `9c44ec32...`; both registered (`p5c1-freeze-v1`) before the rehearsal `RUN_STARTED`. All 80 hashes, the three protocols and the registry prefix were re-checked after the rehearsal. Tests T144-T151: 61 tests in `tests/research/test_p5c_*.py`; full suite 616 passed, 2 skipped, 1 failed (the known `test_llm` case). Ruff and mypy are clean.

## Remaining technical risks

1. Coarse final h14 model: see G4 risk above.
2. HOLDOUT-mode branches (locked-label read, protected partitions, value/tail gates) cannot run end to end without protected data; they share every calculation with the rehearsal and are covered by fixtures and gate unit tests.
3. A data deficiency found by the post-claim value gate consumes the one-time claim (fail closed, no retry).
4. Canonical hourly coverage, universe membership and outcome-tail availability are unknown from metadata.
5. H_B compares two nearly identical policies (known, accepted).
6. After a Git commit, post-commit hash checks (`manifest_integrity`) must be repeated before P5C-2 authorisation.

P5C-2 is not authorised by this block.
