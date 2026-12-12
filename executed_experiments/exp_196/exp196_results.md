# Exp_196 · The frozen exp_178 ranker in ranks 2-5 of our own held-out Enveda NP lists

Author J. Run December 12, 2026 on Colab GPU in 9.1 minutes. casmi code v50 (commit 2271b07), RDKit 2026.03.3. Outputs are in Drive `ckpts/exp_196/v1/20261212-2208`. Inputs found automatically: the Exp_195 export `ckpts/exp_195/v1/20261212-215028-953991/enveda_np_labeled_msms.parquet` and the exp_178 v2 checkpoint `ckpts/exp_178/v2/20261212-0424/exp178_package`. [Executed notebook](exp_196_np-rerank-replay__20261212-2208.ipynb) · [Configuration](../../configs/exp_196.json)

**Hypothesis.** On labeled natural products the frozen exp_178 isomer ranker does not improve our own ranking when it may only reorder ranks 2-5 with rank 1 locked. The decision it drives: whether an exp_178-driven tail rerank is worth a board slot.

**Result (cell 04; paired against the unchanged ordering, 2,000-draw bootstrap over molecules).**

| Scope | n | eligible | MRR@25 base | MRR@25 reranked | delta [95% CI] | improved | worsened |
|---|---|---|---|---|---|---|---|
| all | 46 | 40 | 0.4482 | 0.4533 | +0.0051 [-0.0152, +0.0261] | 5 | 3 |
| eligible only | 40 | 40 | 0.3905 | 0.3963 | +0.0058 [-0.0183, +0.0292] | 5 | 3 |
| C2 | 46 | 40 | 0.4482 | 0.4533 | +0.0051 [-0.0167, +0.0250] | 5 | 3 |

Correct answers: 5 moved up, 3 moved down, 32 unchanged, of the 40 answers inside the top 25. Eligibility (cell 03): 40 of 46 lists; the other 6 had fewer than two same-formula candidates at ranks 2-5; no list lacked a usable timsTOF spectrum and no leader failed to parse. 39 of the 40 eligible lists were reordered. C3 is empty here: the pool holds all 46 answers. Base MRR@25 0.4482 reproduces exp_190's 0.4482 on the same cohort exactly, so the replay's pipeline half is the control it claims to be.

Cohort (cell 03): 46 held-out `enveda-np-examples` molecules, 22 calibration and 24 report in the exp_074 split, with 204 train-role Enveda molecules excluded. 202 of the export's 1,184 rows belong to the 46 queries, and all 46 had usable spectra. exp_178's own GO gate still fails on its report set: contested top-1 0.158 against 0.45, MRR over random 0.099 against 0.20.

**Blinding.** The ordered top 25 were written before any answer column was joined (cell 03 stage 1), and `normalized_smiles`, `inchikey14`, `inchikey` and `molecular_formula` were dropped from the spectra frame handed to the ranker (cell 03, `label_columns_dropped`). In this cohort a molecule's id is its metric key, so the blinding is procedural, not cryptographic.

**Eligibility.** Our own exp_076 v2 checkpoints and our own exp_178 ranker, both trained on competition train data; COCONUT is a registered external asset. No NIST, no competitor weights.

**Caveats.** 46 molecules give a ±0.02 interval, so this run cannot resolve a true effect smaller than that. 22 of the 46 sat in the exp_077 calibration role, as in exp_190. Rank 1 was locked, so top-1 is identical by construction and this says nothing about exp_186's rank-1 mode, which is the riskier half of that policy.

**Verdict.** INCONCLUSIVE in the strict sense and RERANK_FLAT in effect: the interval spans zero and the point estimate is +0.005. 39 of 40 eligible lists were reordered yet only 8 molecules' answer ranks moved at all, so the ranker is permuting mostly non-answers — the behaviour its 0.158 contested top-1 predicts. Do not spend a board slot on an exp_178-driven tail rerank.

**Next.** Headroom on this cohort is in ordering, not reach: 40 of the 46 lists already hold the answer in the top 25, so perfect ordering of what we retrieve is worth 0.870 against today's 0.448, while finding all six missing structures is worth at most 0.13 even if each landed at rank 1. Weigh a generation arm against that bound before funding it.
