# exp_105 v1 — Qwen3-0.6B LoRA class-3 generator

Author: J. Reviewed 2026-11-17.

**Hypothesis:** pretrained Qwen3-0.6B with LoRA, conditioned on a fingerprint prefix, the formula and one relative, generates class 3 answers; the three-level ladder locates where it fails. Gate 1 (exp_107) decides.

**Run:** `ckpts/exp_105/v1/20261117-1534`, Colab G4 High-RAM, casmi code v29 / `72c3dff`, torch 2.14.1+cu130, RDKit 2026.03.3. Best tier: stage 1 20,000 steps on 417,960 structures, stage 2 3,000 steps on 3,935 adaptation items, all 595 benchmark molecules. 150.8 min against the header's 3–10 h A100 estimate. No errors. The notebook prints only `MEASURED`; the numbers below were read from the run's `evaluation.json` / `metrics.json` by a follow-up cell. Execution counts were not saved.

**Numbers.** Recall is over all 595 molecules (absent 280, present 315). MRR@25 is on the report role after the calibrated merge (n=298: C2/present 157, C3/absent 141). Baseline report MRR@25: all 0.4196, C2 0.7964, C3 0.000.

| Level | Inputs | Absent recall any / @1 | Present any | Mean list | Merged MRR all / C3 | Paired Δ [95% CI] (+/−) | s/molecule |
|---|---|---|---|---|---|---|---|
| L1 | true formula + true fingerprint (labels) | 0.064 / 0.032 | 0.187 | 12.0 | 0.4306 / 0.0233 | +0.0110 [0.0025, 0.0222] (8/0) | 1.0 |
| L2 | true formula + judge fingerprint (labels) | 0.054 / 0.025 | 0.143 | 13.1 | 0.4246 / 0.0106 | +0.0050 [0.0000, 0.0134] (2/0) | 0.9 |
| L3 | our formula hypotheses + judge fingerprint (deployable) | 0.032 / 0.021 | 0.133 | 10.8 | 0.4253 / 0.0121 | +0.0057 [0.0000, 0.0148] (3/0) | 2.3 |

At every level, calibration chose δ=2.0 and λ=0, no molecule got worse, and none of the 110 baseline rank-1 answers was lost. For L3, all of the gain is in molecules with a close relative (n=121: 0.4119→0.4259). Molecules without one are unchanged (n=177: 0.4249). Stage 1 validation loss fell from 0.901 to 0.490 and was still edging down. Stage 2's best check was its first (step 500, 0.486); loss then rose at every check to 0.875 at step 3,000, and the step-500 checkpoint was used.

**Verdict: SUPPORTED as a mechanism, too weak to deploy.** It does generate class 3 answers with no damage, and the ladder places the main loss in the decoder. Even with the true formula and fingerprint (L1, though binary fingerprints are off its training distribution), it reaches only 6.4% of absent answers. The deployable L3 reaches 3.2%, against the ~10% that exp_101's edit baseline is recorded to recover (ideas.md idea_188; not re-checked here). L3 meets Gate 1's admission, CI ≥ 0, damage and runtime conditions, but is expected to fail the recall condition (edit baseline + 0.02).

**Eligibility:** competition data, registered COCONUT, J's own 076 development checkpoints via the exp_100 judge, Qwen3-0.6B (Apache-2.0) under J's 2026-11-16 clearance (working assumption, PROJECT_STATE §7). The model was downloaded from Hugging Face `main` at run time; the resolved commit is recorded in `metrics.json`.

**Next:** run Gate 1 (exp_107) with 101/102, adding 103/104 once they finish. Do not invest more in this generator unless Gate 1 says otherwise (idea_191).
