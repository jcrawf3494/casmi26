# Training our own weights toward 0.500
Author: J  
Research date: 2026-10-13 (America/New_York)  
Status: research and proposed experiments only; no model training or submission performed.

## Evidence reviewed
Reviewed GitHub main at [1164818](https://github.com/jcrawf3494/casmi26/tree/11648183513694d2bec703a654f149202c1b5cb1), including recent commits/PRs 50–54, rules.md, CLAUDE.md, PROJECT_STATE.md, ideas.md, scored_notebooks.md, results.md, experiments.csv, research notes, exp_015/016 notebook sources, fp_ranker.py and ladder.py. Remote records dated October 14 include work available on October 13 Eastern time; their original tags are retained.

This research was prepared from GitHub main at 1164818. The PR is based on that same current main and preserves its existing ledgers; only the research note and this session's ledger additions are included. New entries 059–065 continue the reviewed remote maximum, 058. No experiment ID is reserved.

| Evidence | What it supports | Limitation |
|---|---|---|
| exp_002: public LB 0.127 → 0.149; subsequent cap/window/filter probes stayed at 0.149 | Keep the proven entropy/20-ppm baseline; prioritize new capability | Plateau is observed, not a mathematical ceiling; v7 has no executed outputs |
| exp_015: C2-proxy MRR 0.7387, 296 molecules; 41.6 minutes on A100 80GB | Own-weight spectrum-to-fingerprint ranking works | Train-derived candidate pool; C3 unreachable; this is not predicted LB |
| exp_016: at mass K=1024, ranker 0.3780 vs analog 0.2813; formula K=64, 0.7635 vs 0.6365 | Prefer learned ranking for C2 in this comparison | Synthetic slates, guaranteed answer insertion and formula-label use in formula mode |
| exp_012: 1,812 cross-instrument keys, below the 5,000 gate | Do not revive exp_013 unchanged | Other supervised or masked-peak objectives do not need that pair supply |

Sources: [scoreboard](https://github.com/jcrawf3494/casmi26/blob/11648183513694d2bec703a654f149202c1b5cb1/scored_notebooks.md), [exp_015](https://github.com/jcrawf3494/casmi26/blob/11648183513694d2bec703a654f149202c1b5cb1/executed_experiments/exp_015/results.md), [exp_016](https://github.com/jcrawf3494/casmi26/blob/11648183513694d2bec703a654f149202c1b5cb1/executed_experiments/exp_016/results.md).

## Corrections before choosing a strategy
1. **0.149 / 0.9306 does not identify the hidden C1 share.** It assumes local C1 performance transfers exactly and other contributions vanish. Thus the claimed 16%/84% split and 0.1601 absolute ceiling are unsupported. Freezing Layer A is still sensible prioritization.
2. **A train-only retrieval pool cannot return an absent structure; a generator can.** The remote claim that a database is the only possible route beyond 0.149 is too strong. Conversely, no evidence currently establishes that competition-only generation can reach 0.5.
3. **The density slope is not a universal law.** exp_016 inserts the answer, truncates small slates, and uses true formula for a diagnostic mode. K=4 is not the measured natural window (median ~43). Larger mass slates also admit candidates beyond the original mass tolerance. The comparison is useful; extrapolating its slope to an unbuilt PubChem pool is not a forecast.
4. The scorer and ppm window changed together between 0.127 and 0.149. Their separate leaderboard contributions are unknown.
5. Fold 1 has now informed architecture choice through exp_016. Reserve a new untouched report fold before further tuning; do not keep calling fold 1 untouched.

## Recommended training sequence
The database hold was explicitly reconfirmed in the latest remote research note. All proposals below use competition training data and our own weights. Literature provides hypotheses, not downloadable pretrained components.

### 1. Calibrated, precise, multi-spectrum fingerprint encoder — idea_059
Keep exp_015 as the control. Its input is a fragment/neutral-loss histogram at 0.5-Da resolution, followed by an MLP. The training notebook does not load collision_energy_ev; its merged view combines spectra before inference.

Train a compact peak-set transformer from random initialization using precise m/z embeddings, intensity, precursor-relative features, adduct, polarity, instrument and collision-energy metadata. Treat collision energy as a list with explicit missingness. Pool the spectra of each molecule with a small set-attention layer; sample views during training without multiplying the weight of molecules having many spectra. Handle different adducts before combining peak evidence.

Add a supervised fingerprint-bit loss alongside retrieval ranking. The current loss is candidate cross-entropy on f·z, not bitwise BCE: sigmoid(z) is not established as calibrated bit probability. Train/calibrate a bit head before feeding a decoder thresholded fingerprints. Keep a separate ranking head if the objectives conflict.

Ablate one change at a time: calibrated MLP; precise-peak model; metadata; molecule-level pooling. Report fingerprint calibration and final molecular MRR, not merely fingerprint Tanimoto.

Motivation: [MIST](https://github.com/samgoldman97/mist) uses chemical representations of peaks; [DreaMS](https://www.nature.com/articles/s41587-025-02663-3) motivates continuous mass representations and masked-peak learning. Our architecture and scale are a new proposal, not a reproduction of their scores.

### 2. Fingerprint-to-structure decoder trained for real encoder errors — idea_060
This is the first proposed component that expands answer coverage under the database hold.

Train a modest autoregressive SMILES decoder from scratch on the allowed training-fold structures, conditioned on fingerprints and elemental composition. Randomized SMILES provide multiple representations, not additional molecules. Start with existing RDKit/PyTorch tooling rather than adding a new representation package.

First test exact fingerprint + exact formula on held-out structures as a clearly labelled oracle diagnostic. Then replace fingerprints with our out-of-fold predictions and formulas with predictions. Never report the oracle run as deployable performance.

Train on a mixture of clean fingerprints and realistic errors. Estimate bit false-positive/false-negative patterns inside the training partition; use cross-fitted predictions so the decoder cannot rely on unrealistically accurate in-sample fingerprints. Keep outer validation/report structures out of decoder pretraining, encoder fitting, calibration and synthetic augmentation.

Generate a bounded pool, initially 128–256 proposals per molecule, canonicalize/dedupe, and rank down to 25. Compare beam search with temperature sampling at an equal runtime budget. Repeated SMILES for the same identity do not earn extra votes.

The general two-stage approach is supported by [fingerprint decoding research](https://arxiv.org/abs/2508.04180); [CoRe-Gen](https://arxiv.org/abs/2605.12980) specifically motivates training for imperfect fingerprint inputs. We adopt only the error-aware training hypothesis, not its external simulated corpus, checkpoints, or claimed accuracy.

### 3. Our formula model, retaining uncertainty — idea_061
Train a spectrum-conditioned formula scorer using competition labels. Enumerate feasible elemental compositions from precursor/adduct mass with our own bounded enumerator; score using fragment and neutral-loss evidence across the molecule's spectra. This creates formula candidates without an external structure database.

Retain several formula hypotheses with calibrated scores instead of discarding everything except top 1. During decoding use elemental budgets and final RDKit formula/mass validation. Formula predictions constrain atoms, not their connectivity; isomers still require structural evidence.

Measure top-1/top-5 formula recall, unsupported-element rate, answer retention, candidate reduction and end-to-end MRR. Include high-mass/halogen/adduct strata. The test schema supplies no true formula and no isotope envelope, so neither is a deployable input.

[MIST-CF](https://github.com/samgoldman97/mist-cf) provides a relevant learned formula-scoring design, but its published enumeration setup calls SIRIUS. Do not import that dependency or its pretrained models.

### 4. Train a forward spectrum model for generated-candidate reranking — idea_062
Train structure + adduct + energy + instrument → spectrum on competition training folds. Begin with a small graph-to-spectrum baseline; only build an expensive fragment decoder after showing incremental value.

Rerank the top generated/retrieved candidates by how well their predicted fragments explain observed spectra, together with inverse-model scores. Fit fusion on out-of-fold predictions grouped by molecule. Preserve strong baseline matches using a gate chosen on development data rather than importing a competitor's threshold.

A later experiment may perform one constrained repair round on poor generated structures. Do not start with many iterative rounds: a forward model can reward its own errors and inference must fit offline Kaggle.

[ms-pred](https://github.com/coleygroup/ms-pred) supplies forward-model design references. [FRIGID](https://github.com/coleygroup/FRIGID) motivates generation followed by spectrum-consistency refinement, but its reported large-scale pretraining is far beyond our current competition-only corpus.

### 5. Distinct hard negatives and targeted pretraining — ideas_063/064
Repair the exp_015 sampler: sample without replacement, mask variable-length slates, and log actual distinct counts. Mine high-scoring wrong structures from permissible training-fold structures, emphasizing same-formula isomers where available. Broader-mass negatives may help training but must not redefine evaluation windows.

For an encoder that still generalizes poorly, compare masked-peak pretraining on training-fold competition spectra with the same model trained directly under the same compute allowance. Balance molecules/sources and evaluate a timsTOF subset. There is no retention-time field to support DreaMS's retention-order objective here. Do not use held-out spectra for pretraining.

These improve ranking and conditioning. They do not create new candidates by themselves.

## First experiment and decision gates — idea_065
Start with the decoder feasibility experiment and cheap encoder calibration, before committing to a large diffusion run.

Use a fixed training/development/new-report split. Report C1/C2/C3 and overall with explicit query counts, plus timsTOF-only results and uncertainty by molecule.

| Diagnostic | If it fails | Next investment |
|---|---|---|
| Exact fingerprint + exact formula decoding | Decoder cannot recover even ideal conditions | Representation/decoder/data coverage |
| Predicted fingerprint + exact formula | Large drop from oracle | Encoder quality and realistic fingerprint noise |
| Predicted fingerprint + predicted formulas | Large extra drop | Formula recall/calibration |
| Correct structure is generated but ranks below 25 | Generation already reaches answer | Ranking, forward model and fusion |

Also report exact-match proposal recall@256, final recall@25, MRR@25, validity, unique candidates, formula retention and incremental wins/losses versus frozen Layer A. Generation recall, rather than chemical similarity alone, decides whether more compute is warranted.

Proposed, unexecuted promotion gate: fused MRR improves by at least 0.020 on a predeclared proxy mixture, paired molecule-bootstrap interval excludes zero, and C1 loss is no more than 0.010. Show sensitivity to class mixtures; the chosen mixture is not an estimate of hidden composition. Do not modify thresholds after viewing report outcomes.

Planning allowances, not measurements: compact encoder ~1–4h A100 / 2–12h L4 / 4–24h T4; compact decoder ~4–12h A100 / 8–36h L4 / 16–72h T4. CPU unsuitable for full training. Benchmark 50 steps before deciding, include preprocessing/validation costs, and use resumable sessions. A100 80GB exp_015 timing does not establish A100 40GB throughput for a transformer. Each eventual notebook needs its own measured estimate, meaningful tiers, progress and durable checkpoints every epoch and 15–30 minutes.

## What reaching 0.5 entails
We need +0.351 absolute MRR. Holding existing contributions fixed, suppose new capability solves a fraction q of all molecules that previously scored zero, with average reciprocal rank r. Its gain is q × r.

| Newly solved share of all queries (illustrative) | Average reciprocal rank needed for +0.351 |
|---|---|
| 40% | 0.8775 |
| 50% | 0.7020 |
| 60% | 0.5850 |

These are requirements, not forecasts or class estimates. Finding answers only in tail slots cannot close the gap: rank 10 contributes 0.1 and rank 25 contributes 0.04. We need broad exact-structure coverage and many early-ranked answers.

My assessment: 0.5 remains a stretch target with no demonstrated competition-only path yet. Train the generator to measure that path. External structure candidates would be a separate potential accelerator while still training every model ourselves, but the existing hold remains in force.

## Licensing and research scope
Read the current remote rules; no missing-rule clarification is needed. Competitor artifacts remain prohibited regardless of permissive labels. The existing competitor review is historical idea context only; its licensing claims and leaderboard numbers were not independently reverified here, and no competitor notebook/code/artifact is adopted.

Source license texts read on 2026-10-13:
- [MIST MIT](https://raw.githubusercontent.com/samgoldman97/mist/main_v2/LICENSE.md)
- [MIST-CF MIT](https://raw.githubusercontent.com/samgoldman97/mist-cf/main/LICENSE)
- [ms-pred MIT](https://raw.githubusercontent.com/coleygroup/ms-pred/main/LICENSE)
- [DiffMS MIT](https://raw.githubusercontent.com/coleygroup/DiffMS/master/LICENSE)

These permit commercial code use/redistribution subject to notices; they do not license every dependency, dataset or checkpoint. No external weights or datasets were downloaded or approved. MolForge's [CC BY-SA 4.0 license](https://github.com/knu-lcbc/MolForge/blob/main/LICENSE.md) is not a noncommercial license, but its share-alike obligations need compatibility review before code adoption; use an independent implementation here. FRIGID advertises Apache-2.0 in its README; full implementation/dependency approval remains pending. CoRe-Gen is a paper-only design reference, with code/artifact licensing unverified.

The [2026 MassSpecGym audit](https://arxiv.org/abs/2606.19624) reports leakage, candidate shortcuts and encoder batching defects. Its corrected MolForge example drops from 31.75% to 10.73% top-1. That is a warning against transferring headline numbers, not a CASMI prediction. Keep all auxiliary models inside the same fold boundaries and distinguish oracle formulas from inferred formulas.

No experiment rows, scores or executed notebooks are fabricated. Eventual experiments must use J as author, pinned RDKit 2026.03.3, notebook orchestration with stamped reusable code, molecule-level aggregation, canonical identity dedupe and 25 filled submission slots. Submission artifacts must be attached versioned Kaggle datasets, with internet off and runtime below nine hours.
