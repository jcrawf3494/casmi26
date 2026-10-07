# results.md — exp_004 (CV harness: canonical keys, novelty folds, leakage controls)

- notebook: `exp_004_cv-harness__20261007-0158.ipynb`
- date/time: 2026-10-07 01:58:38 · elapsed: 3.9 min · rdkit 2026.03.3 · 8 workers, tier=`Good`
- eligibility: competition data only — public, commercial OK, not NIST. No external assets. Verified 2026-10-07.

## Hypothesis
The raw `inchikey14` column differs from the metric's tautomer-canonicalized InChIKey14 for a
non-trivial share of structures, so every split/dedupe/fusion must key on the canonical value.

## Key numbers (as printed)
- canonicalized 40,000 structures (1 unparseable); raw-vs-canonical agreement **98.457%**, 617 disagree (cell 05)
- 44 canonical keys cover >1 raw key — silent collisions that would hide a held-out structure under another key (cell 05)
- harness invariants: **4/5 passed** (cell 07)
- spectrum-blind popularity baseline (cell 08): C1=0.4090 · C2=0.2327 · **C3=0.0000**

## Verdict — SUPPORTED (hypothesis); harness NOT yet trustworthy — re-run required
The raw column is unsafe: 617/40k disagree and 44 canonical keys collapse multiple raw keys, so
all splits/dedupe/fusion key on the canonical value from here. But two things block using this
run's folds, and both need a re-run:

## Caveats (why the folds can't be used yet)
- **cell 07 FAIL — 6 C1/C2 structures share a C3 scaffold.** Root cause: scaffold is per-structure
  but novelty is assigned per canonical key off the representative structure only
  (`uniq = drop_duplicates('canonical_key')`), so the 44 multi-structure canonical keys leak
  sibling scaffolds. Tiny here (6/40k) but a real correctness bug that persists at every tier.
- **Ran at tier=Good (40,000), not Best.** The full 275k `canonical_keys.parquet` — the reusable
  cache the Kaggle submission path depends on — was NOT produced; only a 40k partial. The header
  called for Best tonight.
- **C2 blind 0.2327 is not "near 0" as the cell 08 comment claims.** Not a leak (C3=0.0 confirms
  the detector works) — at 40k structures the ±10 ppm mass window is often ≤25 candidates, so the
  popularity-masked answer stays in-slate; it should fall at full scale.

The `canonical_keys.parquet` cache is valid as far as it goes (40k structures); the hypothesis
needs no re-run. The folds and the full cache do.

## Artifacts (Drive)
`ckpts/exp_004/`: canonical_keys.parquet (partial, 40k) · fold_assignments.parquet ·
key_agreement.parquet · spectrum_blind_control.parquet

## Next action
Re-run at **tier=Best** with the scaffold fix: assign each canonical key one scaffold (or build C3
disjointness over all structures' scaffolds and exclude any canonical key touching a C3 scaffold),
so cell 07 reaches 5/5 and the full 275k cache is produced in one pass.
