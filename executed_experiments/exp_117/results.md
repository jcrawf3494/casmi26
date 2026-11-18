# exp_117 v1 — Package the exp_105 Qwen generator for a Kaggle check

Author: J. Reviewed 2026-11-18.

**Hypothesis:** the exp_105 L3 generator survives packaging at Kaggle's fp32 precision, and the exp_101 tail rule (leader protected or open) keeps exp_105's gain without losing a correct leader. A check, not a gate.

**Run:** `ckpts/exp_117/v1/20261118-0219`, Colab GPU (CUDA), casmi code v30 / `6cd1304`, torch 2.14.1+cu130, RDKit 2026.03.3. Cells in order, no errors, 18.2 min (plan ~7–26 min). All 7 package files uploaded to the private Dataset `casmi26-qwen-generator-v1`.

**Numbers (cell 03, report role n=298, C2 157 / C3 141; C1 not measured):**

| arm | role | base → new | Δ [95% CI] | C2 / C3 Δ | better / worse | rank-1 lost |
|---|---|---|---|---|---|---|
| exp105_merge | report | 0.4196 → 0.4253 | +0.0057 [+0.0000, +0.0148] | +0.0000 / +0.0121 | 3 / 0 | 0 |
| leader_protected | report | 0.4196 → 0.4219 | +0.0023 [+0.0000, +0.0067] | +0.0000 / +0.0050 | 2 / 0 | 0 |
| leader_free | report | 0.4196 → 0.4219 | +0.0023 [+0.0000, +0.0067] | +0.0000 / +0.0050 | 2 / 0 | 0 |
| leader_free | calibration (n=297) | 0.4391 → 0.4495 | +0.0103 [+0.0017, +0.0217] | +0.0000 / +0.0221 | 6 / 0 | 0 |

Smoke test (packaged weights, fp32, 6 molecules): 402 samples, 33 formula-matched unique (exp_105: 45 on the same molecules), 5/6 molecules non-empty, overlap with exp_105's structures 1, 9.6 s/molecule.

**Verdict: SUPPORTED as a check (QWEN_PACKAGED).** The replay reproduces exp_105 exactly, the packaged fp32 weights generate at exp_105's yield, and no arm loses a leader. The Kaggle tail rule keeps +0.0023 of the +0.0057; protecting the leader changes nothing on report. Overlap 1/33 means a fresh draw proposes mostly different structures, so the 2–3 improved molecules may not recur. Decision: run exp_118 as a mechanism check (canary), predicted LB 0.481.

**Eligibility:** competition data, registered COCONUT via exp_099/100, J's own exp_100 judge and exp_105 adapter, Qwen3-0.6B (Apache-2.0, LICENSE packaged) under J's 2026-11-16 clearance (working assumption). Private Dataset; no answers, spectra or benchmark tables packaged.

**Next:** once Kaggle finishes processing the Dataset, run exp_118 (Kaggle 2×T4, internet off) and record the Dataset version it attached.
