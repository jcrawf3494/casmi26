# results.md — exp_014 (idea_041: train-only mass-shifted analog propagation)

- notebook: `exp_014_analog-propagation__20261012-2058.ipynb` (archived here; see "Archived copy" below)
- date/time: 2026-10-12 20:58:24 · elapsed 49.6 min · tier=Best · runs_on=colab
- environment: colab · NVIDIA A100-SXM4-80GB · rdkit 2026.03.3 (pin OK) · matchms 0.33.1 (ModifiedCosineGreedy)
  · torch 2.11.0+cu130 · casmi stamp `cc5610978193` · key fingerprint `2979db353f27`
- eligibility: competition train data only (organizer exemption 2026-10-11); own exp_004 v3 canonical-key
  cache (derived competition data); RDKit BSD, matchms Apache-2.0, scipy BSD (code only).
  No pretrained model, nothing NIST-derived, no competitor artifact.

## Hypothesis (pre-registered)
Scoring a candidate by `max_a sim(a)^3 × Tanimoto(c, a)` over library analogs within ±200 Da beats the
spectrum-blind mass-only ranker by ≥ +0.020 MRR@25 on C2, with C2 candidate recall ≥ 0.25.

## Key numbers (cell 07, official metric)

| novelty | n molecules | candidate recall | MRR@25 | mass-only MRR@25 | gain |
|---|---|---|---|---|---|
| C1 | 36 | 1.0000 | 0.6942 | 0.3746 | +0.3196 |
| C2 | **495** | **0.9818** | **0.5444** | **0.2426** | **+0.3018** |
| C3 | 487 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| all | 1018 | 0.5128 | 0.2893 | 0.1312 | +0.1581 |

- scale: 2,505,977 train spectra / 274,186 metric keys; class keys C1 205,636 · C2 41,127 · C3 27,423
- representatives 205,636 (205,259 on formula mass) · candidate pool 246,763 (246,297 on formula mass)
- screening index nnz 18,679,847 · 1,018 molecule queries (C2 495 · C3 487 · C1 36) · 0.0470 s/pair

## Verdict
**SUPPORTED** — C2 gain **+0.3018** against the +0.020 bar, with C2 candidate recall 0.982 well clear of
the 0.25 gate (cell 07). The mechanism works: a C2 molecule with no reference spectrum of its own is
reachable through a mass-shifted library analog, and the ranking is far from arbitrary.

## What these numbers do and do not license

**They license the mechanism, not the absolute level. Do not use 0.5444 to predict the leaderboard.**
The candidate pool here is train-only: 246,763 structures (C1 ∪ C2 keys), which over a ±10 ppm window
around a ~300 Da precursor (~0.008 Da wide) leaves only a handful of candidates per query. The mass-only
baseline measures exactly that: a blind ranker scoring 0.2426 implies on the order of **four candidates
per window** (1/0.2426 ≈ 4.1; C1's 0.3746 ≈ 2.7). A PubChem- or COCONUT-scale pool puts thousands in the
same window, and both the baseline and the propagated score will fall by a large factor. The honest
reading is the *gain over the blind baseline on the same pool*, which is what the pre-registration asked
for and what is SUPPORTED here. The absolute 0.5444 is a property of a sparse pool.

Three further reservations, each visible in the run:
- **C1 n=36 is too small to quote.** The C1 row's +0.3196 sits on 36 molecules, where one molecule is
  worth ~0.028 MRR. It is consistent with the C2 result and nothing more; this was flagged as expected
  before the run.
- **C3 is 0.0000 by construction, not by failure.** The pool is built from C1 ∪ C2 keys only (cell 04
  asserts no C3 key leaks in), so a C3 answer is not in the candidate set at all. The `all` row (0.2893)
  is therefore dominated by 487 structurally unreachable molecules and is not a model-quality number.
  C3 needs Layer C or an external candidate database.
- **33,631-spectra upstream loss, same as exp_010.** Cell 03 maps train through the exp_004 cache on
  `normalized_smiles` and retains 2,505,977 spectra / 274,186 keys of the 275,810 cached. The cause is
  exp_004 cell 03's `drop_duplicates('inchikey14')`, which caches one SMILES per raw key, so train rows
  carrying a different SMILES for the same key lose their key and are dropped. ~1.3%, not leakage, but
  free library that should be recovered.

## Review notes (2026-10-13)
- **Execution integrity: clean.** Nine code cells, execution counts 1–9 in order, zero error outputs.
  Runtime guard printed `runtime: colab (colab marker=True, kaggle marker=False)`; `paths.ENV` assert and
  the rdkit pin assert passed; cell 00 stamp `cc5610978193` matches the repo.
- **Canonical-key cache is the right one.** Cell 03's `KEY_FP` assert against `canonical_keys.meta.json`
  passed, so the cache was built by exp_004 v3 on the post-stereo-fix metric (fingerprint `2979db353f27`,
  independently recomputed from `src/casmi/metric.py` + rdkit 2026.03.3 during this review). The 50-key
  spot check re-derived every key from SMILES and passed.
- **Setup validity: no leakage.** Cell 04 withholds the C1 query library (`enveda-np-examples`) from the
  evidence side and asserts (a) every representative is a C1 key, (b) no representative is also a
  non-C1 key, (c) the pool shares no key with C3. The query side never sees its own spectra. Nothing is
  tuned on the visible test file.
- **The two review fixes landed and mattered.** `an.mass_array` is called with `CONFIG['adduct_shifts']`
  in both places (cell 04), and the printed counts confirm the formula path carries almost everything
  (205,259/205,636 reps; 246,297/246,763 pool) with the adduct-corrected precursor covering the rest —
  under the old raw-precursor fallback those ~500 structures would have sat ~1 Da outside their own
  window. Tier is `Best`, matching `configs/exp_014.yaml`.
- **Cosmetic noise only:** cell 03 printed RDKit `Can't kekulize mol` warnings on a minority of train
  SMILES and cell 02 printed Colab's own `google-colab requires requests==2.32.4` dependency note.
  Neither affects a result.
- **Archived copy.** The executed notebook as downloaded is 51 MB, almost all of it ipywidgets state for
  tqdm progress bars (30 MB in `metadata.widgets` plus 3,615 progress-bar output frames). The copy
  committed here has that widget state and those progress frames stripped; every stream output, the
  cell 07 metrics table and the cell 08 log are intact and execution counts are unchanged. The untouched
  51 MB original is on Drive under `casmi26/executed_experiments/exp_014/`.

## Next actions
1. **exp_015** next on the same A100 (two-view fingerprint ranker, fold 0 selection / fold 1 report).
2. Re-run the propagation against a real external candidate pool before any LB claim — this is what
   idea_006 / COCONUT is for, and J has it on hold. Until then exp_014 predicts no LB number.
3. Fix the exp_004 cache to key on `normalized_smiles` so the 33,631 spectra come back.
4. C3 stays unreachable under a train-only pool; it is Layer C's problem (and idea_042/exp_015 does not
   solve it either).
