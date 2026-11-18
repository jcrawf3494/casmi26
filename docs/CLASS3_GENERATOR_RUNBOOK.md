# Class 3 generator plan and Track A checks: exp_099–111 runbook

Author: J. Built 2026-11-12 from the final plan in the project thread (which assumes Qwen, LoRA
and FRIGID are cleared). Nothing here has executed on competition data. No score forecast is made.

## What the notebooks answer

The 0.481 baseline cannot rank a structure it never lists. About 39% of hidden molecules (forum
figure) have no structure in any retrieval list we can build. This suite measures, on a leak-free
benchmark, whether any generator puts those answers in the list and whether merging them costs us
molecules we already solve.

| exp | Notebook | Runtime | Reads | Writes pointer |
|---|---|---|---|---|
| 099 | class3-benchmark | CPU High-RAM | 074 cache + pool, train.parquet, FRIGID exclusion list | benchmark |
| 100 | class3-judge | GPU (L4/A100) | 099, 076 development run | judge |
| 101 | class3-edit-baseline | CPU High-RAM | 099, 100 | edits |
| 102 | derivative-proposer | CPU High-RAM | 099, 100 | derivatives |
| 103 | frigid-unchanged | A100, internet ON | 099, 100, FRIGID + MIST | frigid |
| 104 | frigid-encoder-adaptation | A100, internet ON | 099, 100, 103 | frigid_adapted |
| 105 | qwen-lora-generator | A100, internet ON | 099, 100, Qwen3-0.6B | qwen |
| 106 | exp019-audit | CPU | train.parquet | exp019_audit |
| 107 | class3-gate1 | CPU | 099, 100 and every listed stage | gate1 |
| 108 | pool-key-hygiene | CPU | 074 pool + cache, train.parquet | pool_hygiene |
| 109 | mz-offset | CPU High-RAM | train.parquet | mz_offset |
| 110 | isotope-satellites | CPU High-RAM | train.parquet, test.parquet (label-free) | isotopes |
| 111 | off-database-structures | CPU, internet ON | 074 pool, NPAtlas, PubChem key file | off_database |

Order: 099 → 100 → (101, 102, 103 → 104, 105 in any order or in parallel runtimes) → 107.
106 and 108–111 are independent and can run any time. Pointers live under `workflow/class3/`;
any stage can be pointed at an exact run with `CONFIG['<stage>_run']`.

Schedule from the plan: Nov 12–18 run 099, 100, 101, 103 at Good tier (measure runtime first),
106 and 108–111. Nov 19–25 run 102, 104, 105 on identical molecules. Gate 1 (107) on Nov 25.

## Benchmark design (exp_099)

- Held-out molecules come only from the 074 cache's calibration and report roles, so the four 076
  development models never trained on them. Production 078 weights are refused.
- Two cohorts, seeded: **absent** (structure removed from the pool, from relatives, from edit and
  derivative seeds and from Qwen training structures; the class 3 proxy) and **present** (structure
  kept, reference spectra unused; the class-2-like damage control).
- Removal is by metric key (stereo removed, RDKit tautomer canonical InChIKey14), so tautomers and
  stereoisomers of a held-out molecule go with it. Raw train `inchikey14` first blocks are kept
  too, for FRIGID's exclusion list.
- Proposers read `queries.parquet` only: opaque ids (`c3_00000`), spectrum rows, neutral mass,
  formula hypotheses. Answers and groups are in `answers.parquet`, read by evaluation only.
- Groups: `close_relative` vs `no_close_relative` (nearest allowed pool structure, Tanimoto ≥ 0.7,
  other benchmark molecules excluded), `frigid_excluded` vs `frigid_unknown` (whether FRIGID's own
  pretraining excluded the molecule), ionization mode. Imported-model exposure is otherwise unknown.
- Formula hypotheses come from the exp_018 v3 scorer **retrained on 074 train-role molecules only**
  (exp_018's folds overlap the benchmark). They are weights, never a hard filter.

## Shared judge and evaluation (exp_100, class3_eval)

- Judge score = mean logit across the four 076 models (set-independent; adding proposals never
  changes a baseline score). Predicted fingerprint = mean sigmoid of the auxiliary heads.
- Relatives = top-scoring allowed pool structures within ±150 Da. Blocked structures never appear.
- Adaptation molecules: 074 calibration/report molecules outside the benchmark. The judge's
  predictions on them are genuinely out-of-sample, so decoders adapt on real predictions from
  models that never saw the target molecules (reviewer requirement).
- Four measures per proposer: exact-answer recall (any, @1/10/25/100), final MRR@25 after merge,
  damage (molecules worse, baseline rank-1 answers lost), runtime per molecule.
- Merge: a proposal enters on its own judge score minus margin δ plus λ × formula log prior; δ and λ
  are chosen on calibration, with "leave the baseline alone" always an option and preferred on ties.
  Report role is scored once, with a paired bootstrap against the baseline.

## Proposers

- **101 edit baseline**: the exp_020 v2 one-edit operator, unchanged, on the shared judge relatives.
  exp_020 v2 reached 5.2% of 1,000 with its own seeds; here the seeds are shared so the gate
  compares proposers, not seed sources.
- **102 derivative proposer**: glycosylation (hexose, pentose, deoxyhexose, glucuronide), O/N-
  methylation, aromatic/aliphatic hydroxylation, acetylation, C/O-prenylation, sulfation,
  malonylation, reductions, dehydrogenation and every reverse, applied at every site, depth ≤ 2,
  only for combinations whose summed shift matches query minus seed mass. Ranked by the judge.
- **103 FRIGID unchanged**: pinned source archive, isolated Python 3.10 venv (uv), Zenodo
  checkpoints cached on Drive. Our driver (`frigid_driver.py`) assigns subformulae for each formula
  hypothesis with FRIGID's own code, encodes with `mist_msg_aug`, averages a molecule's spectra and
  decodes with `generate_with_formula_filter`. Ladder: L1 true formula + true fingerprint, L2 true
  formula + MIST fingerprint, L3 our hypotheses + MIST fingerprint (deployable). MIST supports
  positive mode only; negative-mode molecules are counted as unsupported.
- **104 FRIGID encoder adaptation**: fine-tunes MIST (`ft-transformer`) on train-role spectra with
  true formulae and Morgan-4096 targets, then reruns L2/L3 and compares fingerprint Tanimoto with 103.
- **105 Qwen LoRA**: Qwen3-0.6B + LoRA, fingerprint → 8 soft prefix tokens, prompt with formula and
  one relative. Stage 1 trains on train-role + COCONUT structures minus all benchmark keys, with
  fingerprints sampled from the judge's real error profile; stage 2 adapts on real judge
  predictions for adaptation molecules. Same three-level ladder. Refuses to load the model unless
  `provenance_working_assumption` is set (it records J's 2026-11-12 decision).

## Gate 1 (exp_107)

On the report role, a deployable proposer passes only if all hold: absent-cohort recall beats the
edit baseline by ≥ 0.02 absolute; calibration admits it into the list (it does not choose "leave the baseline alone"); paired MRR@25 delta 95% CI lower bound ≥ 0; baseline rank-1
answers lost ≤ 1%; ≤ 20 s per molecule. L1/L2 are diagnostics and never gated; the edit baseline is the reference and is not gated. A failed gate stops
that implementation; it is not a verdict on class 3.

## Round 2 (exp_120–123, Gate 1 v2) — 2026-11-18

- **exp_121 mined edits** (`mined_edits.py`, stage `mined_edits`, proposer `mined_edit`): cuts every acyclic heavy-atom single bond of allowed pool structures (benchmark and blocked rows removed), pairs substituents that share a context, and counts support as distinct contexts. Hydrogen is a substituent when the H-capped context is itself a mined structure. Proposals: one step from any transformation, two steps only from the `two_step_top` most frequent, within `ppm` of the query mass. Also writes `exp121_virtual_structures.parquet`, which never contains a pool structure (blocked answers included).
- **exp_122 timsTOF formula** (`formula_v2.py`, stage `formula_v2`): subtracts the exp_109 offset on timsTOF spectra (charge-scaled) and adds four isotope columns. Chosen on calibration timsTOF top-1 (falls back to all molecules below `min_selection_molecules`).
- **exp_123 scaled Qwen** (`qwen_scaled.py`, stage `qwen_scaled`, proposers `qwen_scaled_L1/L2/L3`): see the notebook header for the kill check and resuming.
- **exp_120 reach** (`class3_reach.py`): diagnostic only; writes no stage pointer.
- **Gate 1 v2**: `stages` = edits, derivatives, mined_edits, frigid, frigid_adapted, qwen, qwen_scaled; `allow_missing_stages` True. Same rule.

## Track A checks (exp_108–111)

- 108: how many pool and label keys change under LargestFragmentChooser + Uncharger.
- 109: precursor and fragment residuals against true-formula subformulae by library, mode and
  instrument; reports positive-minus-negative fragment offset next to the electron mass (0.55 mDa).
- 110: +1.003355 Da satellites of strong assigned peaks vs the ~1.07% × nC expectation, plus the
  label-free satellite rate on test spectra by instrument.
- 111: NPAtlas structures in neither our pool nor PubChem (PubChem first blocks are not tautomer
  canonical, so "in neither" is an upper bound).

## Open items J should know before running

1. **Provenance**: FRIGID, MIST and Qwen3-0.6B run under J's 2026-11-12 working assumption only.
   The PROJECT_STATE §7 rows say so. The conservative final excludes all three.
2. **GitHub downloads in a notebook**: 099 downloads FRIGID's exclusion CSV and 103/104 download the
   FRIGID source archive from github.com (no clone, no authentication, not our repo). CLAUDE.md says
   notebooks do not clone or pull from GitHub; if J reads that as covering third-party archives too,
   upload both files to Drive and set `frigid_exclusions_url` / `frigid_archive_url` to the Drive paths.
3. **NPAtlas**: URL and licence recorded but unverified; check before running 111.
4. **Deferred**: the Kaggle integration notebook (Nov 26–Dec 5) is not built. Its contents depend on
   which proposer passes Gate 1 and on measured offline packaging of FRIGID's Python 3.10 stack.
5. Runtime estimates are unmeasured; run Good tier first where the header says so.

## Host question drafts (for J to post; nothing was posted)

**Q1, Qwen3-0.6B.** "We would like to fine-tune the official Qwen/Qwen3-0.6B checkpoint
(Apache-2.0, https://huggingface.co/Qwen/Qwen3-0.6B) with LoRA, as a SMILES generator conditioned on
spectrum-derived fingerprints. Its general-purpose pretraining corpus is not disclosed, so we
cannot prove NIST spectra are absent from it. Is this model acceptable for a prize-eligible
solution, and if so, does the eligibility depend on anything beyond the Apache-2.0 licence?"

**Q2, FRIGID 2026-10-21 release.** "Is the FRIGID release of 2026-10-21 (coleygroup/FRIGID,
Apache-2.0; DLM decoder checkpoint on Zenodo 23543494; MIST encoder checkpoints on Zenodo 23303289,
MIT) acceptable for a prize-eligible solution? Specifically: (a) the MassSpecGym-trained
`mist_msg_aug` encoder, whose augmentation uses synthetic spectra, and (b) the DLM decoder,
pretrained on structures only (no spectra). We would fine-tune the encoder on competition data."
