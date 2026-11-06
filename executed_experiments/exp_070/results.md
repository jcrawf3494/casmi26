# exp_070 — combined real + synthetic MS/MS fingerprint training

**Author:** J · **Executed:** 2026-11-06 UTC (Nov 5 US Eastern) · **Tier:** Good, 60 steps × 4 arms · **Runtime:** Colab GPU 11.4 min · **Code:** `casmi26-code` v9, commit `22be9a59a5a12ba649fea79f7b378978a879d619`.

**Hypothesis:** CASMI26 measured spectra plus deduplicated eligible MassSpecGym and/or GLACIER-synthetic COCONUT spectra improve heldout NP MRR@25 by ≥+0.03 with paired 95% CI above zero on an identical candidate pool.

**Printed findings:** All four models trained, evaluated and reported `FOUR_ARMS_EVALUATED` (notebook cells 05–08). Among **48 heldout NP** structures: baseline MRR@25 **0.10058**; +MassSpecGym **0.10959** (Δ **+0.00901**, CI95 **[−0.00425, +0.03226]**); +GLACIER **0.09782** (Δ **−0.00276**, CI95 **[−0.01400, +0.00795]**); +both **0.10850** (Δ **+0.00792**, CI95 **[−0.01188, +0.03396]**). All gains below +0.03 with intervals crossing zero; all winner gates FALSE. Full reporting sample n=50; novelty proxy C1/C2/C3 counts **40/6/4**, inadequate for a hidden-class assessment.

**Observed data:** Source rows after identity filtering/dedupe: CASMI26 **1,510,269** (164,512 keys); extra MassSpecGym **13,366** (5,055 keys) of 176,670 eligibility-passed rows; GLACIER **100** of the 9,991 nonempty exp_069 corpus due to Good-tier `synthetic_cap=100`. Fold4 report withheld from both new training sources and fold3 calibration only. No explicit test labels, NIST or FRIGID. GLACIER checkpoint's original training-identity exposure remains unverified.

**Verdict: INCONCLUSIVE for accuracy; SUPPORTED for pipeline smoke.** Four-arm training/evaluation and output archiving completed, but **60 steps per arm, 100 synthetic molecules, 48 NP targets and only 6 C2-proxy cases** cannot judge real-data versus synthetic benefit or a ≥0.03 lift. No Kaggle leaderboard inference or score was measured. Report was archived as `ckpts/exp_070/v1/20261106-0441/metrics.json` and `executed_experiments/exp_070/20261106-0441/` by the notebook (Drive contents not independently fetched).

**Next:** create the mandatory versioned exp_070 Better notebook using **≥9,000 GLACIER spectra**, ≥1,200 training steps/arm, ≥900 report cases and an explicit heldout NP/C2 stratified analysis; exp_071 Good may now test Qwen's runtime only if the exp_070 Drive outputs are accessible.
