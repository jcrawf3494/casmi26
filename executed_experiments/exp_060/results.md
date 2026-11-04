# exp_060 — Ranker v2 is NP-ONLY (ships to Kaggle as a probe); DreaMS SSL features REJECTED

**Author:** J · **Run:** 2026-11-04, Colab A100-40GB, 24.3 min · **Code:** casmi26-code v5, commit 65702679a2b2 ·
**Run folder:** `ckpts/exp_060/v1/20261104-0644` · **Notebook:** v2, with two in-session cells added (08d, checkpoint class names; 09b, pickle saves)
**Eligibility:** competition data; COCONUT (CC0 / CC BY 4.0); DreaMS `ssl_model.ckpt` only (CC BY 4.0, cleared 744556); own weights; LightGBM MIT; no NIST.

**Hypotheses:** (A) ranker v2, with class-share group weights and ndcg@25 stopping, beats the gate by ≥ +0.02. (B) DreaMS SSL embedding features add ≥ +0.02 over v2.

| report half (cell 13) | v2 + DreaMS | v2 | v1 (exp_059) | gate | ranker alone |
|---|---|---|---|---|---|
| in-library | 0.8728 | 0.8776 | 0.8880 | 0.8871 | 0.4050 |
| not-in-library | 0.1279 | 0.1277 | 0.1264 | 0.1185 | **0.1305** |
| weighted | 0.1972 | 0.1979 | 0.1990 | 0.1952 | 0.1235 |

| NP arm, 48 molecules | v2 + DreaMS | v2 | v1 | gate | ranker alone |
|---|---|---|---|---|---|
| in-library | 0.8030 | 0.8104 | 0.8750 | 0.8611 | 0.2549 |
| not-in-library | 0.4153 | 0.4471 | 0.4146 | 0.3900 | **0.4745** |
| weighted | 0.3154 | **0.3309** | 0.3266 | 0.3133 | 0.2543 |

**A, v2 vs gate: NP-ONLY.** Report +0.0026 [−0.0015, 0.0070]; NP +0.0176 [−0.0066, 0.0467]. NP not-in-library **+0.0572 [0.0088, 0.1171]** clears. v2 trades in-library rank (NP 0.861 → 0.810) for not-in-library rank (0.390 → 0.447). Best iteration 72 (v1 stopped at 40).

**B, DreaMS vs v2: REJECTED.** Report −0.0007 [−0.0034, 0.0019]; NP −0.0155 [−0.0338, 0.0003]; NP not-in-library **−0.0319 [−0.0698, −0.0021]**, a significant loss. DreaMS carries 4.9% of gain importance. Only 49.8% of slate rows have library spectra to score.
- DreaMS alone in-library is 0.810 against Layer A's 0.886 (report).
- Analog quality, Tanimoto of the answer to the top-1 hit (not-in-library): DreaMS 0.200 vs Layer A 0.210 (report), 0.279 vs 0.294 (NP).
- **The un-fine-tuned SSL embedding is a weaker spectral matcher than our entropy similarity on every reading.**

**Real weights confirmed:** smoke mean cosine 0.122 (cell 09); 263 spectra/s on A100; 310,708 spectra embedded in 4.8 min.

**Verdicts:** A **NP-ONLY** → exp_061 ships `ranker_v2` to Kaggle as the board probe of which population the test resembles. B **REJECTED** → DreaMS stays off the submission path; no Kaggle packaging of DreaMS.

**Next:** exp_061, Kaggle offline inference of `ranker_v2` (model at `ckpts/exp_060/v1/20261104-0644/ranker_v2`).
