# exp_046 v2 recovery — executed 2026-10-26

Hypothesis: inference corrections and bounded repair can recover useful value from the completed wildcard weights without retraining.

| NP proxy MRR@25 | Selected direct generation | Database control |
|---|---:|---:|
| C1 (210) | 0.6167076604 | 0.6190886128 |
| C2 (240) | 0.2619127436 | 0.2623396236 |
| Deleted-C3 (240) | 0.0023343396 | 0 |

Selected: ensemble, production fusion, direct generation, offset -2, network weight 0. C3 paired gain CI95 [0.0004970760, 0.0047869674]; C1 delta -0.0023809524; C2 delta -0.0004268800 (CI crosses zero). Equal-proxy average does not improve. Forced bridges C3 0.002548 but lower C1 0.615517.

**Verdict: recovery improves retrieval versus v1; generation does not establish a useful net gain or a route to 0.7.** Prefer the corrected database control pending the next experiments. NP report is iterative development. The printed 16/45/39 proposal oracle is 0.636875, conditional on unverified shares and this proxy candidate universe, not a hidden-test ceiling.

Follow-up source audit: execution completion is not proof of optimal/correct fusion. The 20-ppm library list is clipped to the 10-ppm ranker window, while its unfiltered maximum confidence still controls the retained-list lead. This is a remaining inference inconsistency; affected counts are unknown from printed outputs. All reported seed arms use production fusion, so 0.26234 is not a standalone neural-ranker ceiling. Prioritize saved-state ranker-only/lead/confidence controls and independent 20-ppm library handling. Zero calibration edges also leave network coupling untested; key-ordered proposal caps leave bounded-search headroom.

A100-SXM4-80GB, 51.9-minute session versus provisional 2–6 hours. Source 9a79585a7477; RDKit 2026.03.3. FP32 parity max error 1.90735e-6; BF16 dtype failure handled by FP32 fallback. Same original eligible competition/COCONUT/own-weight assets; no training or hidden score. Complete increasing execution counts 1–9; no error outputs; archive succeeded.

Executed input: `C:/Users/Josh/Downloads/exp_046_wildcard_molecular_sudoku_v2.ipynb`; SHA256 `98721a2d6bd7a929469c44242feeb63929ef6fc34633d1ad80bbd2c1fb8fac6e`. Drive run: `ckpts/exp_046/v2-recovery/16c91d31b29ff96569c0`.

Next: cheap inference-only fusion audit before final adoption; exp_049 ranking controls and independent exp_050/051 remain justified. Do not rerun 046 solely for BF16. The library-only control includes database tail padding; its C2 score is not spectral-library recovery. Detailed NP reach and legacy-filter summaries were saved on Drive but not printed in the uploaded notebook. Production/wildcard ensembling must use their shared unseen fold-4 identities; the current production ranker trained on many of the full NP examples.
