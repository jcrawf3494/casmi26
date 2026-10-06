# ideas.md — Idea Ledger (CASMI 2026)
> Every idea lands here the moment it exists. Ideas are NEVER deleted — status changes,
> reasons accumulate. `Why` is mandatory for valid AND invalid. Every `no`/`blocked` idea
> gets a `Revisit when`, and all `not-executed`/`blocked` entries are re-read at the first
> session of each week to check whether a revisit condition has been met. See rules.md §3b.

Status: `not-executed` · `executed → exp_NNN` · `blocked` · `superseded by idea_MMM`
Valid path?: `yes` · `no` · `unknown`

| ID | Idea | Added | Status | Valid? | Why | Revisit when |
|----|------|-------|--------|--------|-----|--------------|
| idea_001 | Layer A: precursor-mass filter + spectral similarity (modified cosine) vs 2.5M train spectra | 09-30 | not-executed | unknown | Expected main scorer for Class 1; cheap | — |
| idea_002 | LB class-distribution probe: submit library-match-only, then retrieval-only; deltas estimate hidden class mix | 09-30 | not-executed | unknown | Class mix dictates where effort pays; costs 2 of 5 daily subs | — |
| idea_003 | Spectral entropy similarity instead of / blended with modified cosine | 09-30 | not-executed | unknown | Entropy similarity often beats cosine for small molecules (Li et al. 2021) | — |
| idea_004 | Per-molecule aggregation: score-level fusion (max vs mean vs noisy-or) across a molecule's 1–16 spectra | 09-30 | not-executed | unknown | Predictions are per molecule; fusion choice likely worth real MRR | — |
| idea_005 | Curation sweep: intensity floor / top-N peaks / top-6-per-50Da / sqrt-log transforms, tuned on enveda-np-examples | 09-30 | informed by exp_001 | yes | EDA (exp_001 cell 09): top-64 peaks keep 97.8% intensity, top-128 keep 99% — default to top-64–128 and sweep on np-examples | execute inside exp_002 Layer A |
| idea_006 | Candidate DB: COCONUT + PubChem slice (150–1,200 Da), mass-indexed parquet for ±ppm lookup | 09-30 | not-executed | unknown | Prerequisite for all of Layer B | — |
| idea_007 | Formula inference: precursor m/z + adduct → neutral mass → constrained formula enumeration; MIST-CF as learned upgrade | 09-30 | not-executed | unknown | Formula is the strongest single constraint on candidates | — |
| idea_008 | Layer B ranker: spectrum encoder → fingerprint prediction, rank candidates by fingerprint similarity (MIST/CSI:FingerID paradigm) | 09-30 | not-executed | unknown | Proven paradigm; trains on our 2.5M pairs (A100) | — |
| idea_009 | Layer B alternative: contrastive spectrum–structure joint embedding, rank by cosine | 09-30 | not-executed | unknown | Simpler head than fingerprints; compare against idea_008 | — |
| idea_010 | Initialize spectrum encoder from DreaMS pretrained weights | 09-30 | blocked | unknown | Could shortcut repository-scale pretraining | Weights license + training-data provenance verified eligible (rules.md §5) |
| idea_011 | Layer C: DiffMS-style formula-constrained graph diffusion for de novo (Class 3) | 09-30 | blocked | unknown | SOTA de novo (~4.1% top-10 on MassSpecGym) — small but Class 3 scores 0 without it | Checkpoint/weights license verified; else retrain from scratch on eligible data |
| idea_012 | Forward-simulation reranking: predict spectra from top-50 candidates (ICEBERG/SCARF-style), rerank by match to observed | 09-30 | not-executed | unknown | Orthogonal signal to retrieval scores; check model licenses first | — |
| idea_013 | SIRIUS/CSI:FingerID in the pipeline | 09-30 | not-executed | **no** | License restricts commercial use (conflicts with competition eligibility) AND CSI:FingerID needs internet, which is disabled at submission. The *paradigm* is fine (see idea_008) — the software is not | Only if license re-verified as commercially usable AND a fully offline mode exists |
| idea_014 | Collision-energy conditioning: feed collision_energy_ev into encoder / stratify similarity by CE | 09-30 | not-executed | unknown | CE governs fragmentation; test set convention matches collision_energy_ev column | — |
| idea_015 | Domain adaptation: calibrate/fine-tune on enveda-np-examples (instrument+pipeline-matched) to bridge Orbitrap→timsTOF shift | 09-30 | informed by exp_001 | likely | EDA (exp_001 cell 08): same-compound cross-library cosine median only 0.127 — large gap — BUT naive binned cosine understates matchms modified cosine; re-measure (idea_021) before treating as critical-path | after idea_021 confirms the gap survives modified cosine |
| idea_016 | Use precursor_error_ppm as a train label-quality filter | 09-30 | informed by exp_001 | yes | EDA (exp_001 cell 07): \|ppm\| p99=2884 overall, with aggregator libs (riken/gnps/drug_plus/mona) in the tens of thousands while timsTOF-style libs are <7 — field is unusable raw; filter/recompute per library | apply when building Layer A train index |
| idea_017 | NP-likeness prior: weight candidate ranking toward natural-product-like structures (test set is NP-flavored) | 09-30 | not-executed | unknown | Cheap prior; risk of hurting synthetic-analog molecules — measure per class | — |
| idea_018 | Confidence-gated fusion: near-perfect library match ⇒ rank 1; else Layer B leads; pad tail with Layer C + NP-weighted DB hits; tune slot allocation on CV | 09-30 | not-executed | unknown | Class is hidden per molecule, so routing must be confidence-based | — |
| idea_019 | Self-supervised pretraining on unannotated MassIVE/GeMS spectra (if not using DreaMS weights directly) | 09-30 | not-executed | unknown | Doc calls MassIVE "a natural corpus for self-supervised pretraining"; heavy A100 cost | Only if idea_010 blocked AND encoder underfits |
| idea_020 | Candidate DB mass slice narrower than planned: test neutral mass is ~246–439 Da (not doc's 157–1,159) — slice COCONUT/PubChem to ~200–480 Da | 10-06 | not-executed | unknown | EDA (exp_001 cell 05): recomputed test mass range is tight; smaller slice = faster ±ppm lookup, less memory | confirm against full test before building idea_006 |
| idea_021 | Re-measure the instrument gap with matchms modified cosine / spectral entropy on CE-matched same-compound pairs (gate for idea_015) | 10-06 | not-executed | unknown | exp_001's 0.127 same-compound cosine used naive exact-bin cosine; modified cosine tolerates fragment shifts and should score higher — need the real gap before spending A100 on domain adaptation | run before any idea_015 build |

## Detail notes (optional, add when one line isn't enough)

### idea_013 — SIRIUS/CSI:FingerID
Killed 09-30 during planning, before any build. Two independent blockers, either fatal alone:
(1) eligibility — recent SIRIUS licensing restricts commercial use, conflicting with the
competition's requirement that the winning solution be commercially licensable;
(2) mechanics — CSI:FingerID's scoring calls a web service, and submission notebooks run
with internet disabled. Kept on the ledger because the fingerprint-prediction *approach*
is fully usable with our own models (idea_008), and because licenses change — if both
blockers are ever cleared, this becomes a strong Layer B baseline overnight.
