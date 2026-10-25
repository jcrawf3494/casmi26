# exp_035 v1 executed review — 2026-10-25

- Author: J · notebook `exp_035_window-sweep__20261025-0204.ipynb` · casmi stamp `177b0e50e90b` ·
  key fingerprint `2979db353f27` · Colab, device cuda, tier Better, work 12.7 min / wall 14.7 min
  (RDKit 2026.03.3, torch 2.11.0+cu130). Artifacts
  `ckpts/exp_035/v1/a50fb81deb57bb8f28da/{window_report,window_summary}.parquet`,
  `window_metrics.json`.
- Path B. Eligibility: competition data (§5 exemption), COCONUT CC0 / CC BY 4.0 host-cleared
  743234, our own exp_027 path-B weights. No NIST, no competitor assets. Policy printed in cell 02.
- Hypothesis (idea_077): on the honest train ∪ COCONUT pool and exp_031/exp_032's 900 queries,
  a ±5 ppm candidate window beats ±10 ppm by ≥ 0.020 MRR@25, paired on the molecule, without
  pushing a material share of reachable answers out of the slate.
- Execution: 10 cells in order, no errors. All the identity guards held: the packaged ranker is the
  SUPPORTED path-B one, its `candidate_ppm` is 10.0 and therefore **is** the base arm (cell 04
  asserts this, so the sweep cannot confound the window with a different baseline), the key
  fingerprint matches, and `pc.assert_honest` passed on the §3 hazard. 900 queries (300/class),
  honest pool 654,295 structures (external 434,946 / train 219,349), **252 of 900 reachable** —
  the same ceiling every arm shares, and the same construction exp_029 v2 / exp_031 v3 / exp_032 v2
  scored, so the 0.1120 base level reproduces exp_031 v3's 0.1115.

## Results (cell 08)

| ppm | median window | mean rr | in-window rate | rescued by filler |
|-----|---------------|---------|----------------|-------------------|
| 3.0 | 14.5 | 0.10964 | 0.7897 | 12 |
| 5.0 | 24.0 | 0.11533 | 0.8532 | 4 |
| **10.0 (base)** | 43.0 | 0.11196 | 0.8770 | 2 |

Paired on the molecule, n = 900:

- **5 ppm − 10 ppm: +0.00338, CI [−0.00006, 0.00692]** · per class C1 +0.00400 · C2 +0.00272 ·
  C3 +0.00340
- **3 ppm − 10 ppm: −0.00231, CI [−0.00960, 0.00416]** · per class C1 +0.00057 · C2 −0.00469 ·
  C3 −0.00283

**Verdict: REJECTED.** No arm's interval clears the +0.020 bar; 5 ppm's lower bound sits a hair
below zero (−5.8e−05), so it does not even reach INCONCLUSIVE, and 3 ppm is negative at the point
estimate. `decide_window` returned `best_ppm: null`. **The window stays at ±10 ppm and idea_077 is
closed.**

## What this actually settles

The slate did shrink exactly as exp_024 said it would — median window 43 → 24 at 5 ppm, a 44% cut,
against exp_024's 49 → 30 (39%) — and the in-window rate fell about as little as it predicted
(0.877 → 0.853 on reachable answers, with the nearest-mass filler rescuing 4 of the ones that fell
out). **Both halves of the trade are where exp_024 put them. What did not survive is the
conversion between them.**

exp_024's half-measurement was turned into a +0.05 C2 MRR estimate by multiplying the slate cut by
exp_016's −0.069 MRR per doubling of the slate. 43 → 24 is 0.84 of a halving, which on that slope
predicts about **+0.058**. Measured: **+0.0027 on C2**, roughly **20× smaller**, with an interval
that excludes anything above +0.007. So the defect is not in exp_024's recall or slate numbers; it
is in exp_016's density slope, which does not transfer from its answer-inserted synthetic slates to
a real external pool. PROJECT_STATE §11 already warned that this slope "must not be extrapolated
into an external-pool score" — this run is the measurement that confirms the warning, and it
retires the whole chain of reasoning rather than just the one idea.

The mechanical reason the slope does not transfer is visible in the table: dropping 19 candidates
out of a 43-candidate window buys +0.003 because the candidates removed were never competitive. A
learned two-view ranker is not hurt much by decoys it already scores below the answer, which is
what a mass-only slate-density model cannot represent.

Caveat kept from the header and still binding both ways: the weights were trained at 10 ppm, so the
tighter arms are scored slightly off their training distribution. That makes +0.003 a *lower* bound
on what retraining at 5 ppm might give — but the bound is 6× short of the bar, and nothing here
suggests retraining would close a gap that size. Also unchanged: the hidden test's mass errors may
be wider than train's, which only ever argued against tightening.

## Defect (reporting only, does not touch the gate)

Cell 08's per-library split came back empty for all three arms —
`{"10.0": {"by_library": [], "weighted": null}, ...}`. The cause is a double split at the call
site: `pc.library_mrr` does `frame.libraries.fillna('').str.split(';')` itself, and cell 08 passed
`libraries` already exploded into lists via `.assign(libraries=lambda d: d.libraries.str.split(';'))`,
so the inner `.str.split` returned NaN on every row and the explode dropped the whole frame. **The
idea_082 per-library floor check therefore did not run**, and this run's headline cannot be read as
a floor for `enveda-np-examples` chemistry the way the header promised. The fix is to delete the
`.assign` and pass `ROWS[ROWS.ppm == p]` unchanged — one line, and `window_report.parquet` already
carries the `libraries` column, so it needs no re-scoring. Not worth a `_v2` run on its own given
the REJECTED verdict; fold it in if the notebook is ever revised.

## Scope

Queries are train structures held out of the pool, drawn from the NP libraries only
(`enveda-180` excluded). "Reachable" means COCONUT holds the structure. The C1/C2/C3 labels are
exp_004 novelty strata of **train** structures, which COCONUT can hold, so a C3 row here is
scaffold-novel retrieval and says nothing about the competition's class 3 (absent from both PubChem
and COCONUT, host ruling 742274). The query mix is dominated by `pluskal_ms2` and `gnps`
(idea_082), and the per-library check that was supposed to bound that is the defect above.

## Next

The window is settled at ±10 ppm; no leaderboard probe, no retrain, nothing to package. idea_077
closes, and with it the exp_016-slope half of idea_053's follow-up. Reach, not window width, is
still the binding term (exp_029 v2: coverage 0.269 × MRR-given-reach 0.4156).
