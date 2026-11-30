# exp_148 v1 results

Author J. Run 2026-11-26 at ckpts/exp_148/v1/20261126-0633 on Drive. Executed download exp_148_test_families.ipynb. Best, seed 42, Colab CPU with eight workers, 1.3 min versus 5-15 min estimated. Code dataset v39 at b33ec9d and RDKit 2026.03.3. Competition training data only, with no model weights or external data.

One-step relatives could seed candidate generation from within a cohort. Cell 03 found 48/250 seedable structures, median three keys, and 38/250 with a partner seen at cosine 0.7. The cutoff recovered 23/31 exact-edit pairs at 23/39 precision. The +0.0102 scenario at 50% partner solve rate cleared the +0.005 follow-up gate. All 250 structures had a matching key in another training library, and the scenario uses the smallest known correct covers. Paired MRR and hidden-set gain remain unmeasured.

**Verdict FAMILIES_SOME.** Supports evaluating the mechanism. On a masked replay, seed from baseline top predictions, compare incremental absent-key reach and paired MRR against the fixed baseline and exp_121, and count leader damage. Drive artifacts include exp148_structure_pairs.parquet, exp148_spectral_pairs.parquet, exp148_per_molecule.parquet, and exp148_metrics.json.
