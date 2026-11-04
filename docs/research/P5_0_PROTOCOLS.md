# P5.0 — lifecycle and protocol registration

**VERIFIED** — `lifecycle_v3` is the shared source for event mappings. Quantities use exact Decimal ratios with rounding `NONE`; reviewer-supplied rows remain unverified unless evidence or a later user flag allows credit. The holdout stayed locked, assets remain `UNSCREENED`, and no model was trained.

**VERIFIED** — Track A, Track B, and final holdout protocols were SHA-256 registered before any P5 training entry. The P4b rerun used `portfolio_sim_v1.2`; its RANDOM percentiles are 0.507 / 0.617 as recorded and 0.498 / 0.617 when conditionally verified (same-date / timing).

**INFERENCE** — Six endpoint classifications changed: AGIX, FRONT, MC, OCEAN, RNDR, and TOMO moved from `CANDIDATE_UNRESOLVED` to `CORPORATE_ACTION_REGISTERED`. The 1:100 MC event had unresolved BEAMX archive coverage and was credited in neither pass. Conditional FET merger credits affected 29 RANDOM-TIMING seeds holding AGIX or OCEAN.

**LIMITATION** — The baseline suite had the known `test_llm` failure. `test_cache_expiry_logic` passed. MC and TOMO successor coverage is unresolved, so their ratios do not create a credited position in the economic rerun.

**RECOMMENDATION** — Keep both protocols frozen through P5A/P5B. Open the holdout only in a later block, after manifest hashes are recorded and the user explicitly approves the single opening.
