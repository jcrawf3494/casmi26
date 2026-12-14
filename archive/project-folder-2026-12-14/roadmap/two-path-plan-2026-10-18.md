# Two-path plan — 2026-10-18 (approved by J; building)

J, 2026-10-18: lift the external-data hold as a **second path**. Keep one path on competition data only
and push it as far as it goes. The second path uses COCONUT, or whatever external source pays most right now.

## The one fact that shapes both paths

Class 2 is defined as "in PubChem/COCONUT, no public spectra", so a class-2 structure is **never in train**.
A competition-only path can still reach class 2, but only by *generating* the structure, the same way it has
to reach class 3. So the two paths split by mechanism:

- **Path A (competition data only) is a generation engine.** It aims at C2 and C3 together.
- **Path B (external data) is a retrieval engine for C2.** It also gives generation better building blocks.

Both paths end in the same fused 25-slot list, so the two compete per molecule rather than duplicating work.

## Shared work (both paths need it, built once)

1. **Kaggle ranker submission notebook.** This is the gap today: only Layer A (0.149) can be submitted. It
   needs the fingerprint ranker trained and packaged as our own Dataset, offline, under 9 h. It is the first
   build, because it unblocks the idea_075 ablation probes and every later submission.
2. **Fusion layer (idea_074).** Confidence-gated routing across Layer A, analog propagation, the ranker and
   generated candidates. exp_016 already measured a routing signal we have never used.
3. **Config switch `external_data: False|True`.** It goes in every notebook from here on. Path A runs assert
   that no external asset is attached, and their outputs go to separate `ckpts/` directories. That keeps
   path A's results provably clean.

## Path A — competition data, pushed to the extreme

In order. Items 1 to 3 are already built:

1. **exp_024 + exp_025 (CPU, now), exp_026 (A100, now).** Settle the window, the slate filter and the encoder pretraining.
2. **exp_020 v2 (CPU).** Analog graph edits are our only measured class-3 reach so far (8/100).
3. **exp_017 v3 (A100)**, then **rewire exp_018/019 to v3** (code), then run 018 → 019. That is
   formula hypotheses plus the fingerprint→SMILES decoder.
4. **New: idea_069 on train scaffolds.** Biosynthetic one-step transforms (±CH2, ±O, hexose, prenyl…) on train
   structures, mass-filtered to the query. This is the competition-only version of the idea; path B repeats
   it on COCONUT.
5. **New: idea_070.** Localize the modification site from which fragments shifted. Pure spectrum reasoning; it
   turns item 4's candidates into a ranked list.
6. **Forward-model scoring (idea_072), trained ourselves** on competition spectra (ms-pred MIT code, our
   weights). It scores generated candidates that have no reference spectrum.
7. exp_022 / exp_023 / exp_021 as secondary encoder and reranker improvements, run after exp_026 reports.

Ceiling: everything here lives or dies on generation quality. 0.65 needs C3 MRR ≈ 0.24; today we have
< 0.08.

## Path B — external data

**Recommended source to start with: COCONUT.** It beats PubChem and the alternatives right now because:
- it is natural products, which is what this test set is (Enveda NP chemistry, 157–1,159 Da);
- it is about 0.7M structures, so it fits in one Kaggle Dataset and a ±10 ppm window stays rankable;
- it is CC0 / CC BY 4.0 and host-cleared by name (743234), with no sub-collection filtering;
- two teams added PubChem *whole* and measured +0.002 and +0.001. Density without slate control does not pay (idea_073).

In order:

1. **Coverage check first (CPU, about 1 h, new small notebook).** What share of train structures, and of
   enveda-np-examples, is in COCONUT? That is the best available proxy for C2 reach, and it decides whether
   PubChem-NP is needed at all.
2. **exp_005 pool on COCONUT (CPU).** Canonical keys with the pinned RDKit, structure masses and a mass index,
   packaged as our own Kaggle Dataset.
3. **Honest pool CV — built 2026-10-18 as `exp_029_honest-pool-cv` (`casmi.pool_cv`).** Hold out structures
   **not** in the pool, which fixes the standing hazard in PROJECT_STATE §3. Then run the ranker against the real COCONUT windows with exp_025's filter. This is the
   first C2 number that means anything about the hidden test.
4. **Submission: Layer A + ranker on COCONUT, then with fusion.** These double as the idea_075 ablation probes.
5. **Reuse COCONUT for generation:** idea_069 on COCONUT scaffolds, and idea_071 (decoder trained on COCONUT
   structures, no spectra needed).
6. **Add PubChem only if step 1 shows a coverage gap,** and then only an NP-filtered or organism-sourced slice
   (idea_073), never PubChem whole.
7. **Optional: DreaMS checkpoint (idea_076).** It is host-cleared and is not a competitor's weights, but it is
   external pretrained weights, so it only runs as a head-to-head against exp_026 and only with your OK.

Every asset gets logged in PROJECT_STATE §7 before use. NIST stays banned.

## Order across both paths

| Step | Path | Where | Needs |
|---|---|---|---|
| exp_024, exp_025 | A | Colab CPU High-RAM ×2, in parallel | nothing |
| exp_026 | A | Colab A100 | nothing |
| COCONUT coverage check | B | Colab CPU | COCONUT download (Colab has internet) |
| Ranker submission notebook | shared | build, then Kaggle offline | exp_024/025 outcomes |
| exp_005 COCONUT pool + Dataset | B | Colab CPU, then Kaggle Dataset upload | coverage check |
| exp_020 v2, exp_017 v3 | A | CPU / A100 | nothing |
| Honest pool CV | B | Colab A100 | pool |
| exp_018/019 rewire + runs | A | code, then A100 | exp_017 v3 |
| idea_069/070 (train scaffolds, then COCONUT) | A then B | CPU | exp_024 window |
| Fusion + first fused submission | shared | Kaggle offline | ranker notebook, pool |

## Recorded

- Decision: PROJECT_STATE Decisions 2026-10-18; rule: rules.md §0.8; enforcement: `casmi.external_pool.check_external_policy`.
- Path B steps 1 and 2 are one notebook, `exp_005_candidate-db_v2`: computing the metric key for every COCONUT
  structure is both the expensive part of the coverage check and the pool build, so it is done once.
- Shared item 1 (the ranker submission) is `exp_027_production-ranker` (Colab A100, trains and packages
  `casmi26-ranker-a` / `-b`) plus `exp_028_fused-submission` (Kaggle offline, Layer A + ranker + fusion,
  which also covers shared item 2 in its simplest form). Run exp_027 with `candidate_ppm` set to exp_024's verdict.
- Path B step 3 is `exp_029_honest-pool-cv` (Colab T4, after exp_027 path B). It reports coverage, MRR given
  reach, their product, and the overstatement against the inflated pool. Pre-registered bar: honest C2 >= 0.20.
- exp_026 ran 2026-10-18: INCONCLUSIVE (paired C2 +0.0053, CI [-0.012, +0.023] against a +0.020 bar), so
  masked-peak pretraining is not used and exp_027 goes ahead unchanged.
- Open: the DreaMS checkpoint (step 7) stays out until J says otherwise.
