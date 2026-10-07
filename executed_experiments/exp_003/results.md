# results.md — exp_003 (similarity function + Layer-A ceiling measurement)

- notebook: `exp_003_similarity-ceiling__20261007-0147.ipynb`
- date/time: 2026-10-07 01:47:02 · elapsed: **3.0 min** · rdkit 2026.03.3 · matchms **0.33.1**
- hardware used: CPU High-RAM, tier=`Good` — header estimated 20–40 min, actual 3.0 min (**13x over-estimate**, recalibrate; see secondary finding S4)
- eligibility: competition data only (`train.parquet`, `test.parquet`) — public, commercial use
  allowed, redistribution allowed, not NIST and not NIST-derived. No external datasets, no external
  weights. matchms (Apache-2.0) and RDKit (BSD-3) are code dependencies only. Verified 2026-10-07.
- environment note: cell 02 raised `ImportError` on `ModifiedCosine` (matchms renamed it to
  `ModifiedCosineGreedy` in 0.32.0; Colab Python 3.13 installs 0.33.1). Completed by a pasted
  `[cell 02b]` carrying the version-agnostic alias. See `docs/ENV.md`.

## Hypothesis
exp_001's same-compound cross-library cosine of 0.127 is an artefact of naive exact-bin cosine,
not a true measure of the instrument gap. Under matchms modified cosine the same-compound median
should rise **materially above 0.127** while the mass-matched decoy null stays near 0, and a
curated Layer-A library match should recover a non-trivial share of `enveda-np-examples`.
Decisions driven: (a) is idea_015 (domain adaptation) critical-path; (b) Layer A's similarity +
curation defaults; (c) the candidate-DB mass slice for idea_006.

## Results

### Similarity (cell 05) — 1,179 same-compound pairs + 1,133 mass-matched decoys
| similarity | same median | decoy median | separation |
|---|---|---|---|
| naive binned (0.01 Da) | 0.0337 | 0.0028 | 0.0309 |
| **modified cosine** | **0.1296** | 0.0112 | **0.1184** |
| cosine greedy | 0.0609 | 0.0112 | 0.0498 |

Split by collision-energy match (±5 eV):

| CE matched | n | naive binned | modified cosine | cosine greedy |
|---|---|---|---|---|
| False | 1,164 | 0.0341 | 0.1300 | 0.0598 |
| True | **15** | 0.0114 | **0.0627** | **0.0627** |

### Curation sweep (cell 06) — modified cosine, 589 pairs
top_n 16 → sep 0.1363 · 32 → 0.1449 · 64 → **0.1506** · 128 → 0.1496 · all → **0.1520**.
Spread across the whole grid is 0.016 — see WARNING W3, the decoy set is redrawn per `top_n`,
so this is not a controlled comparison and no curation setting is distinguishable from another.

### Layer-A ceiling (cell 07) — 60 np-examples molecules, own library excluded
- retrieval ceiling (true structure present in the ±10 ppm / same-mode / same-adduct candidate set): **0.967**
- MRR@25 C1-proxy = **0.9250** · overall = 0.9250 · C2/C3 = n/a by construction
- **This is not a cross-instrument ceiling** — see BLOCKER B1.

### Test mass slice (cell 08) — all 400 test molecules
246.1–439.1 Da (p05 270.1 · median 328.2 · p95 392.2). Reproduces exp_001's 246–439 exactly.
Proposed candidate-DB slice: **206–479 Da** (±40 Da margin) against the doc's 150–1,200.
All seven test adducts covered by `CONFIG['adduct_shifts']`; [M+H]+ 959 spectra / 366 molecules
(79%), [M-H]- 193/109, [M+CH2O2-H]- 31/17, [M+Na]+ 22/16, [M+NH4]+ 4/3, [M+Cl]- 2/1, [M+K]+ 2/1.

## Verdict — REJECTED on the primary claim; the decision it drives is CONFIRMED

The hypothesis predicted the same-compound median would rise **materially above 0.127** under
modified cosine. It did not: **0.1296** (cell 05), statistically indistinguishable from exp_001's
0.127. The decoy-null half of the prediction held (0.0112, near 0).

Modified cosine is nonetheless a large *within-run* improvement — 0.0337 → 0.1296, **3.8x** over
the naive control on the identical pair set — so the "naive binning understates similarity" part
of the claim is vindicated. What fails is the anchor: exp_001's 0.127 was measured on a different,
**easier** pair population (any cross-library pair, timsTOF↔timsTOF included), whereas this run
deliberately restricted the comparison side to non-timsTOF libraries. The notebook prints the
0.0337-vs-0.127 mismatch as a "reproduction check" and then passes over it (see W1); the two
numbers are not comparable, and nothing here reproduces or refutes exp_001's 0.127.

**Decision (a) — idea_015 (domain adaptation) stays critical-path.** Robustly. The gap survives a
fragment-shift-tolerant metric at 0.1296, far below the pre-registered 0.30 threshold, and the
cleanest subset available (CE-matched, same precursor) is **lower still at 0.0627**.

**Decision (b) — Layer A similarity default: modified cosine**, on separation (0.1184 vs 0.0498
for greedy and 0.0309 for naive). Curation default is **not** settled by this run (W3).

**Decision (c) — candidate-DB slice 206–479 Da.** Clean, full-test confirmation. idea_020 closed.

## Artifacts (Drive)
- `/content/drive/MyDrive/casmi26/ckpts/exp_003/similarity_pairs.csv` · `similarity_summary.csv` · `curation_sweep.csv`
- `/content/drive/MyDrive/casmi26/ckpts/exp_003/layerA_ceiling.csv` · `test_adduct_mass.csv` · `test_neutral_mass.csv`

## Caveats (do not quote these numbers without the fix)
- **cell 07 ceiling (MRR@25 0.9250) is INVALID.** Its candidate library excluded only
  `enveda-np-examples`, leaving the other four `timstof_libs` in the pool, so it measures a
  mostly same-instrument match, not the cross-instrument ceiling it is labelled as. CV columns
  in experiments.csv left blank for this reason.
- **cell 05 gap (0.1296) is an upper bound.** Pairs were matched on `inchikey14` alone, with no
  adduct/mode match and no ppm filter on the aggregator side; the clean same-adduct subset is
  0.0627 (n=15). Does not change the verdict.
- **cell 06 curation sweep is uncontrolled** (decoys redrawn per `top_n`); keep exp_001's top-64,
  do not adopt top_n=all.

## Next action
Re-run cell 07 excluding **all** `CONFIG['timstof_libs']`, split by whether the structure has a
timsTOF sibling, before any Layer-A ceiling number informs planning.
