# CASMI26 — Class-3 generation and synthetic-spectrum training plan

> **SUPERSEDED AS THE ACTIVE EXECUTION PLAN (2026-11-04).** The user's priority is rapid C2 + C3 progress toward public LB **0.450**, **without using or attempting to deploy FRIGID or FRIGID-derived data/checkpoints/code**. See [C2_C3_FAST_PATH_TO_045_2026-11-04.md](C2_C3_FAST_PATH_TO_045_2026-11-04.md). This older document is retained as a historical proposal only; its FRIGID pilot schedule and checkpoint-verification tasks are **parked**. Research-level description of FRIGID's training method may be used for inspiration, not its assets.


**Date:** 2026-11-04 · **Author:** J · **Status:** Proposed, NOT executed · **Deadline:** 2026-12-14 23:59 UTC (Kaggle final submission)

## Decision

Run two connected but independently evaluated tracks:

1. **C3 reach:** Generate genuinely pool-absent, exact-connectivity candidate structures. Start with corrected official FRIGID and our existing exp_051 fragment-assembly approach (exp_020 edits as control). Add biosynthetic mass-shift transformations only if these first arms miss the reach gate.
2. **Model strength:** Train a stronger spectrum→fingerprint / ranking model with *two independently measured data additions*: a) the ~176,670 permitted MassSpecGym rows surviving exp_055's provenance/leak gate (not necessarily unique new spectra), b) GLACIER-generated spectra for structure-only COCONUT / approved PubChem molecules. Use the published MIST code/recipes as a candidate architecture; compare with our own exp_046 and exp_050 systems, and combine with GLACIER forward-evidence scoring.

This is deliberately **not another exp_061/065 fixed 25-slot reorder**. C3 needs new exact structures, and a new model must improve evidence on realistic dense slates. We do not assume an unverified ~39% hidden C3 share is a measured fact.

## Compliance: hard gate, before downloading or packaging weights

The competition permits public external data and pretrained models, but requires **a Kaggle notebook, Internet OFF, ≤9 hours GPU/CPU, and submission.csv** (official Kaggle evaluation/rules). Project **rules.md §0 and §5** additionally require public/equal accessibility, ability to redistribute derivative model weights, a NIST-free gradient path, public training code and permitted training data for each pretrained weight; **no competitor-trained artifacts**; all assets registered in **PROJECT_STATE.md §7** and **src/casmi/external_pool.py** before use. A published code license is not proof of a checkpoint license.

| Asset | What is established | Outstanding before use |
|---|---|---|
| Official FRIGID DLM + released ICEBERG checkpoints | Organizers explicitly cleared *official FRIGID checkpoints* **with reference to public training code and data** (Marie Killian, 744556); FRIGID code Apache 2.0; public training script/config | Audit precise corrected 2026 release files, SAFE pretraining collection \`datamol-io/safe-gpt\`, decoder and ICEBERG training source lists, token-length NGBoost model training data and complete reproduction recipe; record applicable artifact redistribution rights |
| Updated coleygroup/MIST implementation | MIT code and published single-GPU and DDP training recipes; full processed-feature and model release on Zenodo record 23303289 (2026-10-20) | **MIST pretrained weights themselves not yet approved for the CASMI pipeline:** Zenodo HTML does not display a definitive separate checkpoint license. Verify artifact rights and all training sources, and whether the hosts' FRIGID ruling covers these separately published updated MIST EMA checkpoints. Otherwise **train our own MIST weights** from clean public code/data; never quietly bundle unverified weights |
| MassSpecGym v1.5 | Host-approved, documented MoNA/MassBank/GNPS/MSnLib provenance; exp_055 recorded 176,670 permitted rows after holdout exclusions but only 78 added structures | Deduplicate real spectra, freeze the data/exposure exclusions per fold, avoid assuming these are 176,670 independent new observations |
| Official **MassSpecGym-trained** GLACIER | Host-approved by name 744556/744338; exp_065a private package v1 exists; model exports spectra from structures | Use ONLY permitted MassSpecGym checkpoint; prohibit NIST-trained variants. Every generated sample records source structure, model version, conditioning and split |
| COCONUT / PubChem structures | Organizers approved by name (COCONUT 743234; PubChem 741857); structure-only augmentation is distinct from expanding the test candidate pool | Versioned public source and license notes; never join Kaggle test labels/target formulae to choose augmentation molecules. Split and prune held-out molecular identities before synthesis |
| Formula input | In CASMI test, the correct formula is **not** supplied as an oracle | A deployable formula predictor/top-K hypotheses must feed every generator; report a true-formula oracle separately for ceiling only |

**Important unresolved upstream checkpoint records (checked 2026-11-04):** [FRIGID issue #10](https://github.com/coleygroup/FRIGID/issues/10) documents that the original Zenodo weights archive 19685145 is marked **CC BY-NC 4.0** while code and some third-party mirrors say Apache-2.0; do **not** assume the code license attaches to weights. [FRIGID issue #11](https://github.com/coleygroup/FRIGID/issues/11) asks for the exact CANOPUS encoder training run, training data, NIST status and instrument flag; these are not fully evidenced by a checkpoint alone. Although FRIGID is host-cleared **by name**, our internal no-unverifiable-derivative rule still applies to each dependent checkpoint. The newer Zenodo MIST record 23303289 lists checkpoints and recipes but the public HTML displays a 'License' field without an unambiguous text value; mark MIST *weights* as HOLD pending author or record verification. Open questions are not affirmative evidence of disallowed data; they are a reason not to assert compliance prematurely.

FRIGID's own README documents a **corrected** MIST release: the old synthetic augmentation selected PubChem structures resembling test **formulae**. **Never use that earlier synthetic/model release.** Use the updated randomly sampled / official 2M and 4M data recipes, and additionally apply our own held-out-identity exclusions. FRIGID's revised reported top-1 is 14.16% NPLIB1 and 9.05% MassSpecGym with 10 refinement rounds **in the known-formula setting**; this is not a CASMI C3 or leaderboard forecast. The README cites 247M-parameter DLM, Python 3.10, separate MIST and ICEBERG checkpoints, and an NGBoost token-length model not included in the primary archive.

**Source URLs:** https://github.com/coleygroup/FRIGID ; https://github.com/coleygroup/MIST ; https://zenodo.org/records/23303289 ; https://zenodo.org/records/23543494 ; https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation .

## Experimental contract — do before training

1. **Freeze three split-safe evaluation populations** keyed by the actual CASMI metric: strip stereo → canonical tautomer → InChIKey14 (RDKit 2026.03.3). A. natural-product *known and reachable* report (C2-like); B. *pseudo-C3* report in which exact query identities are absent from every retrieval pool and any **our-own** generator training/augmentation structure lists; C. separate C1 control so generators and rankers do not harm confident library hits. No class-3 label is inferable for hidden Kaggle test.
2. **Disclosure:** For third-party pretrained weights we may be unable to prove every test analogue was absent from pretraining. Treat that arm as *potentially exposed* unless training lists permit an audit. Report a fully structure-disjoint **own-trained** arm for clean generalization claims. Do not claim pseudo-C3 equals the competition's unobserved C3 class.
3. **Formula:** report an *oracle formula* arm as upper-bound diagnostics only; primary operational evaluation uses predicted top-K formulae computed solely from observed input spectra and precursor/adduct, with correct-formula top-1/top-3/top-5 recall reported.
4. **Metrics:** raw valid rate, canonical unique molecules/query, chemically feasible and mass-consistent rate, **new exact-structure recall@25 / @100 / @500**, generated-only **MRR@25 / top-1 / top-3**, existing baseline same metrics, and paired fusion uplift and 95% molecule-bootstrap CI. Break out C1/C2/pseudo-C3 and NP chemistry, with library-stratified failures. No 'hit' based merely on molecular formula or fingerprint similarity.
5. **Pre-registered feasibility gates:** corrected FRIGID and our exp_051 each get the same formula hypotheses and approximately matched candidate-generation budget. Progress a generator if it achieves **≥0.15 exact-structure recall@100 on held-out pseudo-C3** *and* **≥0.08 standalone MRR@25** or credibly beats the exp_020 ~0.05–0.07 pre-ranking recall control; reassess the budget if these two targets prove statistically underpowered. Require evidence that the candidate **is absent from the frozen baseline pool** rather than merely reordering known structures. A gate is a decision target, not a predicted result.
6. **Safety:** No model consumes hidden test labels, true structures, exact true formula at inference or oracle candidate injection. Keep source and checkpoint provenance manifests with names/versions, no new content hashing/digests/checksums of our own artifacts (§0.9).

## Track A — new molecular structures

**A0. Compliance and reproducibility package (first, 1–3 days).** Record the exact official corrected FRIGID checkpoints (DLM, ICEBERG, MIST encoder and token model), code/dependency versions, NIST-negative provenance and publicly retrainable recipes. Confirm the updated MIST checkpoint rights or train our own. Do not add a weight to a submission unless every dependency passes.

**A1. Cheap benchmark: corrected FRIGID-base vs exp_051 and exp_020 (next, 3–5 days).**
- Reuse exp_051's existing code but bring its stale generated cell 00/Drive startup into the project's current Colab-only notebook template when a new exp is authored. Do not confuse exp_051 with fully executed results; it is **built, not executed**.
- Batch 100–300 held-out NP queries; fixed mass/adduct, *predicted* top-K formulae (oracle parallel diagnostic), equal generation time/chemistry budget per arm.
- Compare unrefined FRIGID, optional ICEBERG-refined FRIGID, exp_051 fragment assembly and exp_020 local edits. Report new-structure reach; use both formula error and genuinely novel graph metrics. Begin with 20-molecule CUDA and disk/runtime probe.
- Pick the most complementary generator; **no handwaving from a published benchmark top-1 to our own data**.

**A2. Full pseudo-C3 validation (next, 4–6 days).** Run fixed generator configurations on untouched held-out structure-disjoint molecules with multiple adduct/instrument strata. Check generated-only recall/MRR, leakage controls, invalid-chemistry dropouts and compute scaling. Compare the union's incremental exact-structure recall over either alone.

**A3. Candidate scoring.** Rerank a *frozen generated slate* with independent GLACIER simulated spectral cosine/entropy, a spectrum→fingerprint model (Track B), existing exp_050 fragment evidence, formula agreement and observed-peak fragment support. Train a light ranker only on fold-safe generated slates; calibrate retrieval-vs-generation risk on held-out C1 and C2. High-confidence C1 baseline leaders are protected; no arbitrary rule that puts every generator candidate at rank 21–25.

**A4. Alternative if FRIGID fails reach:** biosynthetic analog modification (idea_069) using oxygenation, methylation, glycosylation etc. and precursor mass shift + fragment-shift localization (idea_070), plus input-only spectral molecular networks (idea_096). The replacement must add real connectivity keys, not molecular near-misses.

## Track B — stronger MS/MS → fingerprint evidence

**B0. Reproduce the baseline and make augmentation ablations independent.** Keep exp_046 (ours) and a clean MIST real-only recipe (code permitted, checkpoint subject to A0). The published MIST record offers prepared MSG real and synthetic datasets, including **78.45M feature rows from 4M structure collection**: these are not independent measured spectra. We can test the published preparation recipe but must apply our split/identity restrictions.

**B1. Cheap new-measured-spectrum ablation (2–4 days).** Start from the exp_055 saved harmonized dataset: ~176,670 permitted rows on *mostly already-known* structures. Compare training **base competition spectra only** vs **base + filtered MassSpecGym extra spectra**, with identical model/compute/seeds and identity-disjoint NP report. Remove exact and near-identical duplicate spectra, stop training identities leaking into validation, and balance source frequency to prevent a few prolific molecules dominating. Report C2 NP ranking-given-reach, C1, pseudo-C3 fingerprint agreement and actual rank changes. Need meaningful paired lift and CI before production.

**B2. Controlled synthetic GLACIER ablation (5–10 days, scalable).** From permitted COCONUT structures first, synthesize spectra at declared collision-energy/instrument profiles in **10k → 50k → 250k structure** chunks. Stream features to Drive and attach later as versioned private Kaggle datasets; record per-group source/version, distinct structure keys, #output spectra, GPU seconds, observed-vs-synthetic peak statistics and any failures. Avoid expensive millions-scale work until a smaller pilot shows benefit. Optionally add permitted structure-only PubChem, for hard **same-formula training negatives**, not as an indiscriminate deployment pool.
- Compare matched training: **real only**; **real + MassSpecGym**; **real + GLACIER-synthetic**; **real + both**. Use same validation and training budget, with optional matched-step and matched-examples controls, and freeze the selection split before NP reporting.
- Keep the MIST 4M-aug recipe as an engineering reference/upper-scale option, not an assumed legal permission to use its published pretrained EMA weights.
- Fine-tune on eligible measured NP spectra, but **not** the NP identities reserved for model selection/report. Instrument-domain shift from GLACIER to timsTOF must be measured, not assumed away.

**B3. Generate hard training examples.** Within each formula/mass cluster, contrast true structures against structural isomers; leave additional isomers **out of inference** unless an independent pool experiment shows worthwhile new-structure recall. This uses the exp_047 measured same-formula ranking gap without suffering exp_048's deployment-pool dilution.

**B4. Pick the best scorer on frozen realistic slates.** Measure original ranker-b, exp_046/050, MIST-style trained model, and the new matched ablation arms. Select primarily by C2-like and pseudo-C3 ranking/recall. A better fingerprint-Tanimoto score alone is not sufficient to declare success.

## Final fusion / Kaggle delivery

1. **Frozen common candidate union:** existing exp_061/065 baseline + approved new generator proposals, canonicalized and deduped by InChIKey14. Score candidates using all *available independent evidence*, but don't include unexplained additional database candidates.
2. **Joint head-placement policy:** per molecule, calibrated likelihood of the existing retrieval result being wrong, predicted formula confidence, and measured generator agreement decide whether new candidates may enter top 1–3. Train/evaluate this policy on disjoint groups, not library identity shortcuts (exp_038 already failed that test).
3. **One-platform deployment:** Colab for training/synthesis and Kaggle for Internet-OFF inference; every output model/environment packaged in a versioned Kaggle Dataset. Pip/conda/GPU compatibility validated in a Colab or Kaggle smoke prior to full rerun. Instrument-profile and collision energy proxies explicit.
4. **Kaggle budget:** run first 25–50 molecules, project whole-runtime including unpack and scoring. Keep ≤9h hard, aim ≤6h. Prefer precomputed *training* features, not hidden-test predictions from any external source. No network or external API inside Kaggle.
5. **Final submission:** \`submission.csv\` (exact 400 molecule IDs, 25 valid unique SMILES, no nulls); keep an unmodified exp_061 control, a generation-only diagnostic, and the integrated candidate. Never publish under a failed incomplete candidate; tag and record the predicted LB before submission. Compare to measured 0.247 exp_061 and 0.248 overall best, not to unverified prospective scores.

## Schedule to the 2026-12-14 deadline

| Period | Milestone | Must produce |
|---|---|---|
| Nov 4–8 | A0 legal/asset gate, independent NP/pseudo-C3 splits; B1 existing MassSpecGym ablation ready | License/provenance matrix, pre-registered cases and baselines |
| Nov 8–14 | A1 FRIGID-base / exp_051 / exp_020 fair reach benchmark; first real-extra-spectra run | Exact-structure recall table, no-oracle and oracle-separated, accepted/rejected B1 |
| Nov 14–24 | A2 generation benchmark with frozen output; B2 10k→50k synthetic pilot and first trained scorer | Paired C3 reach/MRR and NP scorer uplift with 95% CI |
| Nov 24–Dec 3 | Scale only winning generation / synth settings; B3/B4 hard negatives and scorer selection; A3 integrated scoring | One frozen best generator + fingerprint/fragment/GLACIER scorer package |
| Dec 3–9 | Kaggle offline ≤9h dry run + baseline/candidate validations; leaderboard probes, archive | Explicit final submission version with audited assets |
| Dec 9–14 | Bug fixes, robustness, final submission choice | Fully reproducible selected notebook by Dec 14 UTC |

**Decision discipline:** A large uplift hypothesis must either change **new-structure recall** or produce **a paired scorer gain on identical candidate lists**. If after the first 10k–50k synthetic structures there is no relevant NP improvement, stop synthesizing millions. If a generator does not raise exact C3-like recall, do not spend compute fine-tuning a scorer for its near misses.

## Existing repo evidence and non-goals

- **exp_020 v2:** local-edit pre-ranking reach ~5–7%, not a deployable C3 solution.
- **exp_051:** scaffold assembly built, unrun.
- **exp_046 + exp_050 v2:** frozen NP C2 **0.311452 → 0.365876** under matched local evaluation; forward evidence already measured helpful, but **C3 remained 0** due to absent candidates.
- **exp_047 v2:** true-formula ORACLE gain **+0.074 given reach**, not deployable; do not assume true formula for generation.
- **exp_055:** MassSpecGym adds only **78 novel structures** but retains **~176,670 eligible measured rows**, whose incremental *spectral training* benefit was never tested.
- **exp_065a:** GLACIER feasibility MRR@10 0.6468 on 40 × 10 candidate test; not hidden competition accuracy.
- **exp_037:** head slots 1–2 carry ~85% of current score; generated candidates cannot all live in the bottom of the list.
- **exp_038:** prior pool-failure router did not generalize; any new one needs within-library validation.
- **exp_048 v2:** adding more deployment pool entries dilutes ranking; synthetic training structures and hard-negative training **do not automatically become deployment candidates**.

### Approval boundary

This file is a plan, not permission to attach unverified weights. **FRIGID's named host clearance is conditional**; the new MIST checkpoint license is not yet verified in our register. No new checkpoint, model, data download, notebook, or leaderboard submission has been executed by writing this plan.
