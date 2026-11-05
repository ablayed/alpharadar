# P5A Track A handover

**VERIFIED:** The frozen P4a B3 path was reconstructed twice through the existing implementation. All 17,352 available aggregate fields match (atol 1e-12, rtol 1e-10); exact counts, populations, folds and classifications agree. The P4a/P4b overlap has 86,892 rows with zero score difference.

**VERIFIED:** D4 uses the full observed scored-date grid before the episode mask: 874 scored dates and 377 absent calendar dates. All 13 gaps are 29-day fold purge intervals; 351 of 847 non-wrapping 28-position windows cross a gap. T130 passes. The corrected r6 null validation passes: controlled false-positive rates are 3.1% / 5.6% at component alpha .025 / .05; natural rates are 2.7% / 5.4%. Holm rejected 0/1,000 synthetic 18-candidate families (95% CP interval 0% to 0.368%). B3 self-comparison is zero lift with p=1.

**VERIFIED:** All 18 registered candidates were trained and evaluated. **No candidate beat B3 after Holm in the primary cell:** 0/18 rejected at development alpha .05; minimum adjusted p is 1.000000. The mechanically selected candidate is `lgb_l15_m1000_l20_raw`, controlled lift 0.0207 (descriptive 95% interval [0.0042, 0.0373]), Holm p 1.000; it did not survive Holm. Logistic candidates had 86.0% complete-case rows and were ineligible for final selection. Full results are in `artifacts/p5a/primary_cell_results.csv`.

**INFERENCE:** The economic check is a separate, unadjusted simulation result. Under portfolio_sim_v1.2 with `_r1` successor coverage, selected-candidate net return was 66.39% as recorded and 100.87% conditional, versus B3 at -75.21%; both exceed the 1.9% reference hurdle. P4b B3 RANDOM percentile references (same-date / timing) are 50.7% / 61.7% as recorded and 49.7% / 61.1% conditional. These results do not alter selection or establish a statistical claim.

**LIMITATION:** The earlier r4 null run remains invalid and preserved: it compacted episode dates before bootstrapping. The interim continuous-calendar r5 run is not authoritative under D4. D4 records historical bootstrap-axis behavior; this audit does not claim the missing-date effect is statistically harmless. The development period was consulted, so all candidate results are exploratory. The known `test_llm` failure remains. Holdout access was none.

**VERIFIED:** Final pre-holdout models and manifests are hashed. Maximum used label maturity is 2026-02-28, before the locked 2026-03-01 boundary. Ruff and mypy pass; the full suite reports 512 passed, 2 skipped and only the known LLM failure.

**RECOMMENDATION:** Make no claim of Track A predictive improvement. Keep the holdout locked until its separate manifest and explicit opening authorization are in place.
