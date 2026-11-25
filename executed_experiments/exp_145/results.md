# exp_145 v1 — chemotaxonomy prior on the 0.481 lists

Author: J. Reviewed 2026-11-25.

**Hypothesis (idea_185):** a LOTUS organism term (log enrichment of a candidate's families and genera in the `enveda-np-examples` profile against all of LOTUS) separates the true structure from same-formula decoys, and reranking the top of the 0.481 lists by it raises MRR.

**Run:** `ckpts/exp_145/v1/20261125-0314`, Colab CPU, casmi code v37 / `7768232`, RDKit 2026.03.3, 6.2 min (plan 10–20). Cells 1–5 in order, no errors. LOTUS frozen metadata (Zenodo 19360665): 709,740 structure–organism rows, 151,885 structures. Standard InChIKey first block equals the metric key for 0.889 of a 2,000-structure sample. Publication of `casmi26-taxonomy-v1` requested (create); integer version not yet recorded.

**Enveda profile:** 250 structures, 202 with a LOTUS family. Top-10 family share 0.355 against 0.349 for the same families in all of LOTUS: not concentrated at the top (predicted 2–4x).

**Information test** (leave one out, truth against same-formula decoys within 10 ppm in the pool; 225 molecules, 180 with the truth and decoys in LOTUS):

| score | AUC all decoys | AUC LOTUS decoys | truth top among LOTUS candidates | random |
|---|---|---|---|---|
| family | 0.730 [0.690, 0.769] | 0.734 [0.695, 0.775] | 0.217 | 0.109 |
| family + genus | 0.770 [0.731, 0.810] | **0.819 [0.784, 0.853]** | 0.294 | 0.109 |
| LOTUS membership alone | 0.743 [0.723, 0.764] | n/a | n/a | n/a |

**Replay** on the exp_089 union (the 0.481 lists for 512 exposed molecules, 12,754 rows; settings chosen on train 256 + calibration 128, report 128 read once). Report is all C2 proxy (C1 n = 0, C3 n = 0) and holds no Enveda molecule (one in the whole cohort):

| arm | chosen λ / depth / w_genus / signed | report MRR (0.481 order 0.7571) | delta [95% CI] | leaders +/− | verdict |
|---|---|---|---|---|---|
| enveda | 0.005 / 5 / 1.0 / yes | 0.7571 | +0.0000 [0.0, 0.0] | 0/0 | NOT_SUPPORTED |
| library | 0.01 / 5 / 1.0 / yes | 0.7571 | +0.0000 [0.0, 0.0] | 0/0 | NOT_SUPPORTED |
| consensus | 0.02 / 5 / 1.0 / yes | 0.7584 | +0.0013 [0.0, 0.0039] | 0/0 | WEAK_POSITIVE |
| both | 0.01 / 5 / 0.5 / yes | 0.7571 | +0.0000 [0.0, 0.0] | 0/0 | NOT_SUPPORTED |

**Verdict: INFORMATIVE (pre-registered bar met: LOTUS-only lower CI 0.784 > 0.55); the replay read is a no-op, not a damage signal.** The enveda term ranks the truth above same-formula LOTUS decoys 82% of the time and puts it top among LOTUS candidates 2.7x as often as chance, well above the predicted 0.55–0.70. The replay could not test the deployable arm: its report holds no Enveda chemistry, and the chosen λ 0.005 cannot move a leader (the largest shift, 0.005 · 6 = 0.03, is below the 0.05 gap between slots 1 and 2 under 1/(3 + rank), so only slots 3–5 can reorder). Under the declared rule the taxonomy read's condition ("enveda arm not NOT_SUPPORTED") is not met, and the packaged setting would leave the board at 0.481. Whether to read at a λ that can move leaders is J's call.

**Secondary findings:**
- The signal is in the long tail, not the head: the top-10 families match the background, and genus lifts the LOTUS-only AUC from 0.734 to 0.819.
- Same-formula pool decoys are easier than the 0.481 runner-up, which is spectrally close and often from the same compound class; AUC 0.82 is an upper bound on the board effect, not a rate.
- 11% of LOTUS structures are keyed differently from the metric key, so lookups by metric key miss them and score 0. A fix keys the table by both (metric keys from `structure_smiles_2D`).
- T is a log likelihood ratio. With the assumed 0.481 rank shares (0.74 at slot 1, 0.06 at slot 2), a slot 1↔2 swap pays only when the ratio passes 0.74 / 0.06 ≈ 12, so ΔT > 2.5. λ 0.02 puts the 1↔2 swap exactly there (0.05 / 0.02 = 2.5) and is conservative lower down (slot 2↔3 at ΔT 1.67, Bayes 0.69).
- The consensus arm (transductive) changed no leader at λ 0.02 on report, so λ 0.02 at depth 5 did no damage on this cohort.

**Next:** exp_146 can run now (it reads `workflow/class3/taxonomy.json`). The exp_147 taxonomy read waits on J's choice of λ.
