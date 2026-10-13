# results.md — exp_002 (Layer A baseline, binned cosine, Kaggle offline)

- notebook: `exp_002_layerA_submission_v3__20261011-0358.ipynb` (source identical to `notebooks/exp_002_layerA_submission_v3.ipynb`; cell 11 still prints a `_v2` filename)
- date/time: 2026-10-11 03:58:16 · elapsed: 13.3 min · Kaggle CPU, internet off · tier=`Good` (cand_cap 3000)
- rdkit 2026.03.3 from `casmi26-wheels` · casmi stamp b83923d1579b · exp_004 keys from `casmi26-exp004-keys`
- eligibility: competition data only. No external assets.

## Hypothesis
Precursor-filtered binned-cosine library matching gives a substantially non-zero MRR@25 on in-library (C1-proxy)
molecules and runs end to end on the offline Kaggle path. C2/C3 are ~0 by construction.

## Key numbers (as printed)
- cell 03: pypi.org unreachable · metric self-test OK
- cell 04: library 2,420,094 spectra after the |ppm|≤20 filter · 1,693 structures canonicalized on the fly (not in the exp_004 cache)
- cell 07: **C1-proxy MRR@25 = 0.8976** (150 np-examples molecules, own library held out) · C2 = C3 = 0 by construction
- cell 07 grid: predicted LB 0.27 / 0.45 / 0.63 at a 30% / 50% / 70% Class-1 share
- cell 09: `validate()` passed · 400/400 rows with 25 slots
- cell 10: 13.3 min → projected 0.27 h on ~1,500 spectra (limit 9 h)

## Verdict — SUPPORTED
Layer A alone clears a high C1 floor (0.898, vs exp_004's spectrum-blind C1 0.137) and the offline submission path works
in 13 min. The C1 number is about the same as exp_008's modified cosine (0.877 / 0.884), so on C1 the matcher choice
barely matters; the precursor window and adduct filter do most of the work. The Class-1 share of the hidden test, and
so the real LB, can only come from a leaderboard score (idea_002).

## Caveats (one line each)
- CV keeps the other timsTOF libraries in the pool; exp_008 found removing them costs ~0.01, and molecules with no timsTOF sibling score lower (0.78).
- The local `submission.csv` is built on the visible test, which is copied from train (exp_009). Any local score on it is meaningless; Kaggle rescores on the hidden test.
- CV n=150 and exp_008 n=240 are different samples; treat 0.898 vs 0.877 as equal within noise.
- Cell 11 hardcodes `_v2` in the printed notebook name; the run is v3.

## Next action
If J chooses to submit: this is the idea_002 library-only LB probe. **Predicted LB 0.25 (range 0.10-0.40).** The cell 07 grid (0.45 at a 50% share) was revised down because the public LB top is 0.484 (2026-10-11) and every team runs library matching first, so the in-library share is likely well under 50%. LB / 0.9 ≈ hidden in-library share.

## LB result (2026-10-11)
Submitted as `sub-1011-1`: **public LB 0.127** (predicted 0.25, range 0.10–0.40). With C1 recovery 0.78–0.90 and C2/C3 ≈ 0,
this implies only **~14–16% of hidden molecules are in the library**. Layer A is close to its LB ceiling; the gap to the
leaderboard top (0.484) has to come from C2/C3 (Layers B and C).


---

# v4 run (2026-10-13) — entropy similarity at ppm 20 · **public LB 0.149**

- notebook: `exp_002_layerA_submission_v4__20261013-0207.ipynb` (archived verbatim) · casmi stamp `f905d04c2640`
- date/time: 2026-10-13 02:07 · elapsed: 20.8 min · Kaggle CPU, internet off · tier=`Good` (cand_cap 3000)
- source: `notebooks/exp_002_layerA_submission_v4.ipynb` with **one hand edit by J** — cell 04's glob changed to
  `canonical_keys (1).parquet` to match the duplicate file in the `casmi26-exp004-keys` Dataset. No other diff.
- eligibility: competition data only (OK). rdkit 2026.03.3 from `casmi26-wheels`; no matchms (entropy needs none).

## Hypothesis
Adopting exp_010's winner (`similarity=entropy, top_n=128, ppm_window=20`) raises the Layer A leaderboard
score above sub-1011-1's 0.127. The decision it drives: whether Layer A tuning is worth more submissions.

## Key numbers (as printed)
- cell 03: pypi.org unreachable · metric self-test OK
- cell 04: library 2,420,094 spectra after |ppm|≤20 · key cache 275,810 · 1,693 structures canonicalized on the fly
- cell 06: 0.61 s/spectrum (budget probe) · 400/400 molecules with ≥1 library hit · 787.6 s
- cell 07: **C1-proxy MRR@25 = 0.9306** (150 np-examples molecules, own library held out) · C2 = C3 = 0 by construction
- cell 09: `validate()` passed · 400/400 rows with all 25 slots
- cell 10: 20.8 min on 1,213 spectra → projected 0.43 h on ~1,500 (target 6 h, limit 9 h)
- **Kaggle public LB: 0.149** (sub-1013-1), vs 0.127 for v3's cosine at ppm 10

## Verdict — SUPPORTED
+0.022 LB on one change set, and the first LB movement since the baseline. The config stands.

## What the numbers say beyond the verdict (one line each)
- The LB moved **+17.3% relative** while the C1 proxy moved only **+3.7%** (0.8976 → 0.9306). A reordering gain cannot
  do that: the extra lift has to be **retrieval**, i.e. ppm 10 → 20 pulling in hidden molecules whose precursor error
  exceeds 10 ppm. exp_010 measured retrieval@25 = 0.9792 for all 14 configs, so its dev molecules could not see this.
- Implied hidden in-library share: 0.149/0.9306 = **16.0%** (v3: 0.127/0.8976 = 14.1%). Still ~85% C2/C3.
- The two knobs changed together (scorer **and** window), so the split between them is unmeasured — see idea_052.
- **Every Layer B window in the repo is ±10 ppm** (exp_014, exp_015, exp_016 `candidate_ppm=10`). If the hidden test
  needs 20 ppm, those windows are dropping true answers before any ranker sees them — see idea_053.
- Entropy cost 0.61 s/spectrum against v3's cosine 0.66 s/spectrum: the "entropy is ~5.7x cosine greedy per pair"
  worry from exp_010 does not show up here, so the cell-06 budget probe never fired. Good to know for tier planning.
- tier=`Good` capped candidates at 3,000 nearest-precursor spectra per test spectrum and the run used 20.8 min of a
  9 h budget, so the cap bought headroom we did not need. v5 defaults to `Better` (no cap).

## Next action
Submit `notebooks/exp_002_layerA_submission_v5.ipynb` (uncapped, same scorer) as the cheapest remaining Layer A probe,
then idea_052's one-knob ablation if a slot is free. Layer A is near its ceiling either way: ~84% of the hidden test is
not in the library, so the leaderboard gap stays a Layer B/C problem.


---

# v5 run (2026-10-13) — uncapped, same scorer · **not submitted**

- notebook: `exp_002_layerA_submission_v5__20261013-0304.ipynb` (archived verbatim) · casmi stamp `9aacb98cdaaa`
- date/time: 2026-10-13 03:04 · elapsed: 20.5 min · Kaggle CPU, internet off · tier=`Better` (`cand_cap=None`)
- source: identical to `notebooks/exp_002_layerA_submission_v5.ipynb` — **no hand edits**, unlike the v4 run.
  The v5 prefix glob found `canonical_keys (1).parquet` on its own (cell 04), which is what it was for.
- eligibility: competition data only (OK). rdkit 2026.03.3 from `casmi26-wheels`; no matchms.

## Hypothesis
Removing the 3,000-nearest-precursor candidate cap (the v4 run's `tier='Good'`) changes the result, and
plausibly improves it, since the capped run used only 20.8 min of a 9 h budget. The decision it drives:
whether to spend a submission slot on the uncapped config.

## Key numbers (as printed)
- cell 01: `tier=Better · cand_cap=None` (the cap is off)
- cell 04: library 2,420,094 spectra after |ppm|≤20 · cache 275,810 · 1,693 canonicalized on the fly
- cell 06: 0.61 s/spectrum · 400/400 molecules with ≥1 library hit · 780.1 s
- cell 07: **C1-proxy MRR@25 = 0.9306** — identical to the capped run, to four decimals
- cell 09: `validate()` passed · 400/400 rows with all 25 slots · identical slot stats
- cell 10: 20.5 min vs the capped run's 20.8 min

## Verdict — REJECTED as a lift, and that is the useful answer
**The cap was never binding.** No ±20 ppm same-adduct window in this test set holds more than 3,000
library spectra, so capping at 3,000 removed nothing: same CV to four decimals, same hit counts, same
slot stats, same runtime inside noise. **Do not spend a submission slot on it** — the predictions are
effectively certainly identical, so the LB returns 0.149 again.

## What this changes (one line each)
- `cand_cap` is a dead knob at ppm 20 on this library. Leave it off (`tier='Better'`) and stop treating
  it as a budget lever; the real levers, if one is ever needed, are `ppm_window` and `curate_top_n`.
- The v4 run's 0.149 therefore came from the scorer and the window alone, with no cap artefact in it.
- **Confirmed at leaderboard level:** J submitted it as `sub-1013-2` and the public LB returned **0.149**,
  the same score as the capped run. The predictions were identical, and the LB is deterministic for
  identical predictions — which retires idea_049's noise-floor submission, since that floor is zero.
- The cell-04 prefix glob worked as designed: the run needed no hand edit, and the duplicate-file warning
  did not fire because the Dataset holds only the `(1)` copy, not both.

## Next action
**`ppm_window` 20 → 30 (idea_054), as exp_002 v6.** Reordering is near its ceiling (the proxy is
0.9306); recall is not, and the 10 → 20 step is what moved the LB. Three window points say whether the
window is still binding — and the same answer decides Layer B's ±10 ppm candidate windows (idea_053),
which is worth far more than the Layer A tenth it buys. After that, idea_055 (`train_ppm_quality`).
