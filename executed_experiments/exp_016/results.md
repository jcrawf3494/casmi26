# results.md — exp_016 (pool-density ladder, idea_051)

- notebook: `exp_016_pool-density-ladder__20261013-0331.ipynb` (archived; 12.4 MiB → 0.68 MiB after
  dropping `metadata.widgets` and 1,406 tqdm frames — every result output intact)
- date/time: 2026-10-13 03:31 · elapsed: **45.0 min** · A100-SXM4-80GB, Colab · tier=Best
- casmi stamp `9aacb98cdaaa` · rdkit 2026.03.3 · matchms 0.33.1 (ModifiedCosineGreedy) · torch 2.11.0+cu130
- eligibility: competition train data only (OK); own exp_004/exp_014/exp_015 caches. No NIST, no competitor weights.
- source: the v1 file with the v2 cell 07 pasted in (J's drop-in). The executed cell 07 is byte-identical to
  `notebooks/exp_016_pool-density-ladder_v2.ipynb`; only the archived copy's header is v1's.

## Hypothesis
On one shared query set and one shared slate grown from the natural ±10 ppm window to 1,024 structures, the
exp_015 learned ranker degrades more slowly than exp_014 analog propagation. The slope decides which Layer B
channel we build.

## Key numbers (as printed)
- cell 05: 385 queries on fold 1 — C1 44 (recall 1.000, median window 9), **C2 292 (recall 0.9555, median
  window 43)**, C3 49 (recall 0.000 by construction). Query gate PASS.
- cell 04: pool 246,763 · 48,426 formulas · **isomers/formula max 423, median 1, none ≥1024**
- cell 06: 1.63 s/query shared evidence (12.9 min); best analog similarity median 0.946, max 1.000
- cell 07: formula fill available for 377/385 queries; formula slates plateau at median 44.5 from K=64 up
- cell 08 — **C2 MRR@25 (ranker / analog / blind)**:
  - mass: K4 0.9278/0.8856/0.7440 · K16 0.8265/0.7454/0.4779 · K64 0.6984/0.5761/0.2738 ·
    K256 0.5193/0.4149/0.2476 · K1024 **0.3780/0.2813/0.2476**
  - formula: K4 0.9346/0.8921/0.7489 · K16 0.8578/0.7639/0.4836 · K64 **0.7635/0.6365/0.2836** ·
    K256 0.7181/0.5906/0.2575 · K1024 0.7159/0.5897/0.2575
- largest usable K: mass 1024, formula 64 (formula cannot be filled further — see the isomer ceiling)
- ranker − analog at the usable K: **mass +0.0967 · formula +0.1271** (tie band ±0.010)

## Verdict — SUPPORTED
**The learned ranker is the Layer B channel.** It beats analog propagation on C2 at every rung in both modes,
by +0.042 at the natural window and by +0.097 to +0.127 at the densest usable slate, far outside the tie band.
At matched range (K 4→64) its C2 slope is gentler than analog's in both modes: −0.0574 vs −0.0774 per doubling
(mass) and −0.0428 vs −0.0639 (formula).

## Caveats and corrections (one line each)
- **Correction to a number this project has been repeating, including in exp_015's results: the ±10 ppm
  train-pool window is ~43 structures for C2 queries (median), not ~4.** The "~4" came from reading
  1/0.2590 off exp_015's blind baseline, which is a mean reciprocal rank, not a candidate count.
- **Consequently idea_050 was overstated:** `make_decoys` did sample with replacement (42 < 63), but from ~42
  distinct negatives, so a slate held ~35 distinct ones on average — not the ~3 I wrote. The defect is real,
  the severity was not.
- The mode bracketing did not work as designed: mass mode is *harder* than formula mode at every matched rung,
  because formula fill runs out at ~44 while mass fill keeps packing a narrower mass neighbourhood.
- `blind` plateaus at ~0.25 by construction — its top-25 is the 25 nearest-mass candidates, which stop
  changing once the slate contains them. Past K≈64 it measures nothing about slate difficulty.
- **The train pool cannot support a dense-isomer ladder:** max 423 isomers for any formula, median 1. Real
  density only comes from an external DB (idea_006).
- C1 is n=44 and optimistic for the ranker (exp_015 trained on C1 structures), so it decides nothing — but see
  the routing signal in idea_056.
- Runtime estimate was ~3x pessimistic (45 min against 1.5–3 h) and the per-query cost ~6x (1.63 s against
  ~10 s), because exp_014's `screen.npz` was reused and the shared work is cheaper than exp_014's full pass.

## Next action
Build Layer B on the ranker. But **the slope says ranking alone cannot carry a dense pool** (idea_057): at the
mass-mode rate, a PubChem-scale window puts C2 near 0.1, so the next Layer B work is candidate-set reduction
(formula inference, retrieval filters) ahead of the ranker, not a better ranker. idea_006 remains the real test.
