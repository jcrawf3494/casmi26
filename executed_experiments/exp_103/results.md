# exp_103 v1 — FRIGID unchanged on the class 3 benchmark

Author: J. Reviewed 2026-11-19.

**Hypothesis (idea_168):** FRIGID run unchanged (MIST fingerprints, FRIGID DLM), fed our formula hypotheses instead of the true formula, shows how much class 3 recall a published de novo generator adds.

**Run:** `ckpts/exp_103/v1/20261117-1600`, Colab (L4, then A100 after a resume at job 1,929 of 2,759), casmi code v31 / `22b0553`, FRIGID `5adba44`, venv torch 2.6.0, safe-mol 0.1.14 (session patch). Final session 348 min; generation summed ~29 h of GPU time across levels. 552 of 595 molecules had supported spectra (43 unsupported), 0 empty jobs. The notebook prints only `MEASURED`; numbers below are from `evaluation.json` / `metrics.json`, which J printed afterwards.

**Numbers (exp_099 benchmark; recall = exact answer among proposals; report n=298, judge baseline):**

| level | inputs | absent recall any / @1 | present any | report MRR@25 delta [95% CI] | improved / worsened | rank-1 lost | s/molecule |
|---|---|---|---|---|---|---|---|
| L1 | true formula + true fingerprint | 0.857 / 0.843 | 0.848 | +0.195 [0.159, 0.230] | 122 / 1 | 1 of 110 | 38 |
| L2 | true formula + MIST fingerprint | 0.104 / 0.068 | 0.073 | +0.018 [0.006, 0.032] | 11 / 0 | 0 | 36 |
| **L3** (deployable) | our formulas + MIST fingerprint | **0.100 / 0.061** | 0.063 | **+0.024 [0.010, 0.042]** | 13 / 0 | 0 | **115** |

MIST fingerprint Tanimoto to truth, mean 0.41. Merge chosen on calibration: δ=1, λ=0.5 (L2/L3).

**Verdict: SUPPORTED as a recall source, fails on runtime.** Deployable L3 matches exp_101's edits on absent recall (~10%) with the best report delta of any proposer so far (+0.024, no rank-1 loss; Qwen L3 was 3.2% / +0.0057). It needs 115 s per molecule against Gate 1's 20 s limit (400 test molecules ≈ 12.7 h on A100, over Kaggle's 9 h). The L1→L2 collapse (86% → 10%) says the generator is not the bottleneck: the predicted fingerprint is.

**Warning:** L1 is a ceiling diagnostic. FRIGID's DLM was trained on large public structure sets; only FRIGID's own exclusion list was removed from the benchmark, so part of L1 may be recall of structures FRIGID saw in training (imported exposure unknown). L2/L3 share that exposure.

**Eligibility:** competition data, registered COCONUT, FRIGID and MIST checkpoints under J's 2026-11-12 working assumption; NIST gradient provenance of FRIGID/MIST open.

**Next:** exp_104 (adapt MIST to our spectra) is now the highest-value run; then Gate 1 v2 compares FRIGID L3 with edits and the union. New idea_197: give FRIGID the exp_100 judge's fingerprint instead of MIST's; idea_198: cut FRIGID's L3 cost (fewer attempts, one batch per hypothesis) to fit 20 s/molecule.
