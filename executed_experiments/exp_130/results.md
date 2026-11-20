# exp_130 v1 — faster, gated FRIGID measured as promotion

Author: J. Reviewed 2026-11-20.

**Hypothesis (idea_198, idea_189):** generating only for molecules a label-free detector flags as "nothing fits", with one exp_122 formula hypothesis and fewer decoding attempts, keeps most of exp_104's class 3 recall at a third of its time, and promoting the best-judged FRIGID structure to slot 1 or 2 on flagged molecules raises report MRR@25 without losing a correct leader.

**Run:** `ckpts/exp_130/v1/20261120-0540`, Colab A100, tier Good, casmi code v34 / `f538aab`, RDKit 2026.03.3, 183.7 min (plan 3–4 h). Cells in order, no errors. FRIGID venv rebuilt as in exp_104 (safe-mol 0.1.14 and setuptools fixes applied).

**Gate:** 310 of 595 benchmark molecules (share 0.5); class 3 captured 0.65 on calibration (out-of-fold), 0.78 on report; report AUC 0.804. 283 gated molecules had supported spectra and were generated.

**Arms (report n=298; recall over absent molecules; promotion = calibration-chosen tau/slot, report scored once):**

| arm | s/mol | projected hidden h (T4 x2.5) | recall absent (all) | recall gated absent | merge delta | rule | promotion delta [95% CI] | better/worse | rank-1 lost | C3-oracle delta |
|---|---|---|---|---|---|---|---|---|---|---|
| ref_exp104 | 75.6 | 10.50 | 0.075 | 0.104 | +0.0162 | tau 0.9 slot 1 | +0.0034 [0.0000, 0.0101] | 1/0 | 0 | +0.0168 |
| **h1 (chosen)** | 23.2 | 3.22 | 0.064 | 0.090 | +0.0127 | tau 0.6 slot 2 | +0.0029 [−0.0026, 0.0095] | 3/5 | 0 | +0.0067 |
| h1_a40 | 11.0 | 1.53 | 0.043 | 0.060 | +0.0127 | tau 0.8 slot 1 | +0.0050 [−0.0034, 0.0168] | 2/1 | 1 | +0.0101 |
| mined_exp121 (comparison, never chosen) | 10.6 | – | 0.129 | 0.179 | +0.0280 | tau 0.7 slot 1 | +0.0144 [−0.0011, 0.0317] | 6/5 | 3 | +0.0336 |

Per-class C2/C3 report MRR for each arm is in `exp130_arms.json` on Drive; the notebook prints only the paired deltas above. C1 is not measured on this benchmark.

**Verdict: NOT_SUPPORTED (pre-registered).** The chosen arm (h1, best calibration promotion MRR within the 4 h budget) has a report lower bound below zero. The speed half worked: one hypothesis cuts exp_104's 75.6 s/mol to 23.2 (and 11.0 at 40 attempts) for a gated-recall loss of 0.014 (0.040). The promotion half did not: even promoting on true class 3 molecules only, h1 adds +0.007, so FRIGID with MIST's fingerprint has almost no slot-1 value. Mined edits beat every FRIGID arm on recall, merge and promotion at the same speed; their promotion loses 3 leaders, so exp_128's protected-leader tail rule (+0.023 [0.012, 0.036], 0 lost) remains the way to deploy them.

**Eligibility:** competition data, registered coconut, frigid, mist_encoders under J's 2026-11-12 working assumption; no new asset, no NIST.

**Next:** exp_131/132 not run (FRIGID stays off the submission path). FRIGID returns only if a better conditioning fingerprint exists (relative-conditioned FRIGID, proposed 2026-11-20). Run exp_129.
