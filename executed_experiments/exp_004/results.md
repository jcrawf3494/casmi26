# results.md — exp_004 (CV harness: canonical keys, novelty folds, leakage controls)

- notebook: `exp_004_cv-harness_v2__20261007-0327.ipynb` (Best re-run; supersedes the tier=Good run `__20261007-0158`)
- date/time: 2026-10-07 03:27:43 · elapsed: 19.0 min · rdkit 2026.03.3 · 8 workers, tier=`Best`
- eligibility: competition data only — public, commercial OK, not NIST. No external assets. Verified 2026-10-07.

## Hypothesis
The raw `inchikey14` column differs from the metric's tautomer-canonicalized InChIKey14 for a
non-trivial share of structures, so every split/dedupe/fusion must key on the canonical value.

## Key numbers (as printed, full 275,810-structure run)
- canonicalized **275,810** structures (0 unparseable); raw-vs-canonical agreement **98.416%**, **4,370** disagree (cell 05)
- **1,539** canonical keys cover >1 raw key — silent collisions that would hide a held-out structure under another key (cell 05)
- harness invariants: **5/5 PASS** (cell 07) — incl. "no C3 scaffold appears in C1/C2": 0 structures bleed
- C3 holdout: 14,050 scaffold components → 27,423 structures; 13,874 keys (5%) are acyclic → never C3-eligible (cell 06)
- spectrum-blind popularity baseline (cell 08): **C1=0.1372 · C2=0.0256 · C3=0.0000**

## Verdict — SUPPORTED; harness now TRUSTWORTHY (full cache built)
The raw column is unsafe (4,370/275,810 disagree, 1,539 collisions) → everything keys on the
canonical value. The Best re-run clears all three Good-run blockers: cell 07 reaches 5/5 (the
union-find scaffold fix, idea_034, holds at full scale with 0 bleed), the full 275k
`canonical_keys.parquet` cache now exists, and C2 blind fell to 0.0256 as predicted. The folds
and the cache are now usable by every downstream notebook and the Kaggle submission path.

## Caveats (one line each)
- C1 popularity floor is **0.137**, not the Good-run's 0.409 — the 0.409 was a 40k sparse-window artifact; 0.137 is the real floor a Layer-A method must beat on C1.
- C3 novelty proxy covers ring-containing structures only (13,874 acyclic keys are never C3); keep in mind when reading C3 CV.
- The executed copy predates the `_v2` filename + `## Changelog` header cosmetic (PR #15) but carries the union-find fix and tier=Best — the science is the v2 content; archive it under the `_v2` name.

## Artifacts (Drive)
`ckpts/exp_004/`: **canonical_keys.parquet (FULL 275,810 — reusable cache)** · fold_assignments.parquet ·
key_agreement.parquet · spectrum_blind_control.parquet

## Next action
Harness is done. Downstream notebooks and the Kaggle submission Dataset read
`canonical_keys.parquet` instead of recomputing; Layer-A scoring (exp_003 line) is measured against
the C1 blind floor of 0.137.

## Re-run 2026-10-11 (`exp_004_cv-harness_v2__20261011-1903.ipynb`) — INVALID-SETUP as a cache rebuild
- Meant to rebuild the cache after the metric stereo fix (PR #37). Cell 04 printed "resuming: 275,810 structures already cached" and "0 structures to canonicalize", so it **recomputed nothing**. Every number (cells 05–08) is identical to the 10-07 run.
- So `canonical_keys.parquet` on Drive **still holds the pre-fix keys**. The 10-07 verdict above stands for the hypothesis, but the cache is not yet safe to reuse.
- The notebook also has no stamped cell 00 (it imports `casmi` from Drive `src/`), so this run cannot prove which `metric.py` it used.
- Next action: exp_004 v3 with a stamped cell 00 and a cache that is invalidated when the metric changes (or move the old parquet aside), then re-run tier=Best (~19 min on 8 cores).
