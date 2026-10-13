# results.md — exp_015 (idea_042: two-view spectrum → fingerprint ranking)

- notebook: `exp_015_spectrum-fingerprint__20261013-0133.ipynb` (archived here; tqdm widget state stripped,
  all stream outputs / metrics / logs intact)
- date/time: 2026-10-13 01:33:42 · elapsed 41.6 min · tier=Best · runs_on=colab
- environment: colab · NVIDIA A100-SXM4-80GB · rdkit 2026.03.3 (pin OK) · torch 2.11.0+cu130 · fp32 throughout
  · casmi stamp `cc5610978193` · key fingerprint asserted against exp_004 v3's `canonical_keys.meta.json`
- eligibility: competition train data only (organizer exemption 2026-10-11); own exp_004 v3 cache;
  RDKit BSD, PyTorch BSD-style, scipy BSD. All weights trained from scratch in this run.
  No pretrained model, nothing NIST-derived, no competitor artifact.

## Hypothesis (pre-registered)
Independently trained single-spectrum and merged-spectrum views, scored by centred raw
fingerprint-logit dot products and ensembled, beat a mass-only ranker on C2 by ≥ +0.020 MRR@25,
with C2 recall ≥ 0.25, ≥30 C2 queries, and best-checkpoint selection on a fold disjoint from the
reported one.

## Key numbers (cell 07, official metric, report fold only)

| novelty | n molecules | candidate recall | MRR@25 | mass-only MRR@25 | gain |
|---|---|---|---|---|---|
| C1 | 44 | 1.0000 | 0.7932 | 0.4683 | +0.3249 |
| C2 | **296** | **0.9865** | **0.7387** | **0.2590** | **+0.4797** |
| C3 | 291 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| all | 631 | 0.5325 | 0.4018 | 0.1542 | +0.2476 |

- scale: 2,505,977 train spectra / 274,186 keys; C1 205,636 · C2 41,127 · C3 27,423
- training: C1 only, query library `enveda-np-examples` withheld — 205,636 keys / 1,883,177 spectra
- pool 246,763 structures (246,297 on formula mass) · fingerprints 1.88 GiB
- selection fold (fold 0): C1 36 · C2 79 · C3 80 · report fold (fold 1): C1 44 · C2 296 · C3 291
- single view early-stopped at 9,500 steps, best C2 0.7741 @ 4,500; merged early-stopped at 17,500,
  best C2 0.8264 @ 12,500 (both selection-fold numbers, both below max_steps=20,000)
- 0.051 s/step single · 0.065 s/step merged · 1,397,371 training examples

## Verdict
**SUPPORTED** — C2 gain **+0.4797** against the +0.020 bar, recall 0.9865 against the 0.25 gate,
296 C2 molecules against the 30 minimum, tier Best (cell 07).

**Beats exp_014 on the same pool and metric: C2 0.7387 vs 0.5444, with near-identical blind
baselines (0.2590 vs 0.2426).** On this evidence the learned ranker, not analog propagation, is the
Layer B channel to build on.

## Caveats, in order of how much they should change what we believe
1. **The absolute level is a property of a sparse pool, as in exp_014.** The blind baseline at
   0.2590 implies ~3.9 candidates per ±10 ppm window (1/0.2590), against a 246,763-structure
   train-only pool. A PubChem/COCONUT-scale pool puts thousands in that window. **No LB number
   follows from 0.7387.**
2. **The "63 decoys" in the hypothesis did not happen.** `fp_ranker.make_decoys` draws with
   replacement when the window holds fewer structures than `n_decoys`
   (`replace=len(other) < n_decoys`), so with ~4 structures per window the typical training slate
   is ~3 distinct negatives repeated ~21 times, not 63 distinct ones. The model was therefore
   trained at roughly the same sparsity it was evaluated at — it is NOT evidence that the ranker
   survives a dense pool, and the duplicated negatives also over-weight whichever few exist in the
   cross-entropy denominator. This is the single thing to fix before trusting any pool-scaling claim.
3. **C1 0.7932 is a seen-structure number.** C1 training rows are every C1 structure outside
   `enveda-np-examples`, and the C1 queries are that library's spectra of (partly) those same
   structures, so those 44 molecules were training positives via a different library's spectra.
   Held-out at the spectrum level, not at the structure level. C2 is unaffected — cell 04 asserts
   no C2/C3 key is ever a training key.
4. **C3 0.0000 is by construction**, the pool being C1∪C2 only, so `all` (0.4018) is dragged by 291
   unreachable molecules and is not a model-quality number.
5. Same 33,631-spectra upstream loss as exp_010/exp_014 (274,186 of 275,810 cached keys), from
   exp_004's `drop_duplicates('inchikey14')`.

## Review notes (2026-10-13)
- **Execution integrity: clean.** Nine code cells, counts 1–9 in order, zero error outputs. Runtime
  guard printed `colab marker=True, kaggle marker=False`; `paths.ENV`, rdkit-pin and `KEY_FP` asserts
  all passed; the 50-key spot check re-derived every key from SMILES.
- **Fold hygiene is right, and this is the run that earns idea_049's discipline.** Checkpoints are
  selected on fold 0 C2 and reported on fold 1, with `assert not {ids(select)} & {ids(report)}`
  passing (cell 05). The report number (0.7387) sits below both views' selection-fold bests
  (0.7741 / 0.8264), which is the direction honest selection bias should go.
- **No label leakage into training.** Cell 04 asserts `trainrows ⊆ C1 keys` and
  `trainrows ∩ (C2∪C3 keys) = ∅`. C2 structures appear only as decoy negatives, which is legitimate:
  a candidate database is known at inference time in the real task, and being pushed away from a
  structure cannot inflate its rank.
- **Metric path correct:** `rank_candidates` → `metric.dedupe_candidates`, which dedupes by
  InChIKey14 after the stereo strip and tautomer canonicalization, capped at 25. The blind baseline
  uses the same windows, the same fallback and the same dedupe, so the comparison is fair.
- **Runtime: the header was ~4x pessimistic.** 41.6 min on an A100 against an estimated 2–5 h.
  Both views converged and early-stopped; neither was truncated.

## Next actions
1. **Fix the decoy sampler before any pool-scaling claim** (caveat 2): draw distinct negatives, and
   when the window cannot supply `n_decoys`, either widen the sampling pool beyond the mass window
   or record the true slate size per step so the discrimination difficulty is known rather than
   assumed. A new idea row covers this.
2. **Re-measure both exp_014 and exp_015 against an external candidate pool** (idea_006 / COCONUT,
   on J's hold). That measurement, not these two, decides the Layer B channel and any LB number.
3. Layer B channel preference, provisional on 1 and 2: the learned ranker (exp_015) over analog
   propagation (exp_014), on +0.1943 C2 at matched blind baselines.
4. C3 still needs Layer C or an external pool; nothing here touches it.
