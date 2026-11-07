# exp_018 — competition-only spectrum-conditional formula scorer

Author: J

## v3 — executed 2026-11-07 — SUPPORTED

Hypothesis: a self-trained, spectrum-conditional formula scorer reaches **≥0.50 unconditional
top-5 formula accuracy** on the fold-4 report population with **≥0.65 enumeration retention**.
Decision it drives: whether exp_047's deployable (predicted) arm is worth measuring.

Run `ckpts/exp_018/v3/20261107-0518` · Colab · code `casmi26-code v11 a17707b6bec8` · tier Better
· 13.2 min · report fold 4 (`enveda-180` excluded), calibration fold 3, train folds 0/1/2.

As printed (cell 08):

| | n | retained | top-1 | top-5 | top-5 given retained | truncated | unsupported |
|---|---|---|---|---|---|---|---|
| C1 | 3018 | 0.9390 | 0.6743 | 0.8257 | 0.8793 | 196 | 36 |
| C2 | 648 | 0.9352 | 0.6327 | 0.8025 | 0.8581 | 47 | 4 |
| C3 | 334 | 0.9491 | 0.6766 | 0.8443 | 0.8896 | 14 | 4 |
| NP | 12 | 1.0000 | 0.7500 | 0.8333 | 0.8333 | 1 | 0 |
| all | 4000 | 0.9393 | 0.6678 | **0.8235** | 0.8768 | 257 | 44 |

Gate: unconditional top-5 **0.8235 ≥ 0.50** and retention **0.9393 ≥ 0.65** at n=4000 ≥ 300.
**SUPPORTED.** Unconditional top-k: 0.6678 / 0.7398 / 0.7788 / 0.8060 / 0.8235 (k=1…5).
Training retention 0.9610 of 6,000 keys; best calibration CE 1.06538 over 6 epochs, falling every
epoch. Chance-corrected explanation contrast (true − decoy) +0.2422 overall, +0.2446 / +0.2374 /
+0.2317 by C1/C2/C3, so the new per-candidate spectral term carries signal rather than a size prior.

MRR@25 is **not applicable** and is not reported: this notebook emits formulas, not SMILES.
Converting a formula restriction into MRR@25 is exp_047's job.

What fixed v1 (4/300 top-5, 295/300 truncated) was the **enumeration**, not the model: the
mass-index join covers every carbon count before any candidate cap and `max_nodes` now caps only
the S/P/F/Cl/Br side. Truncation fell to 257/4000.

Export: `report_formulas.parquet`, 39,225 rows, long format `canonical_key` / `formula` / `rank`
(+ `log_prior`, `neutral_mass`, novelty, instrument, adduct, is_np). Cell 07 asserts the columns and
then calls `formula_window.hypotheses()` on the frame itself, which read 3,988 of 4,000 keys — so
v2's JSON-string column defect cannot recur silently.

Limitations: novelty classes are exp_004 scaffold proxies, **not** the competition's hidden
C1/C2/C3. One seed. 20 ppm is a generous precursor window. The population is fold 4 with
`enveda-180` removed — the NP-eligible slice, not the whole fold. Formula accuracy implies **no**
leaderboard score.

Next action: exp_047 **v3** (`formula_report = 'exp_018/v3'`, query draw restricted to these 4,000
report keys) measures the deployable arm. exp_047 v2 has executed and is not edited.

## v1 — reviewed 2026-10-14 — REJECTED

Executed file supplied: `exp_018_formula_hypotheses.ipynb` (Downloads; outputs retained).
Enumeration retention 5/300; top-5 4/300; truncation 295/300. Formula-only MRR not applicable.
No LB. Full evidence: [review](../../docs/REVIEW_EXP017_019_2026-10-14.md). v2 was repaired and
never ran — its `formula_report` path is the null input exp_047 v2 scored 0.0000 on.
