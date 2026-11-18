# exp_122 v1 — timsTOF formula hypotheses

Author: J. Reviewed 2026-11-18.

**Hypothesis (idea_193):** subtracting the exp_109 timsTOF precursor offset (+0.707 mDa positive, +0.204 negative) and adding a 13C-satellite carbon term raises top-1 formula accuracy on timsTOF molecules over exp_099's scorer.

**Run:** `ckpts/exp_122/v1/20261118-2121`, Colab CPU, casmi code v31 / `22b0553`, RDKit 2026.03.3, 28.2 min (plan 1.5–4 h). Cells in order, no errors. Training slates plain 5,669 / offset 5,697 (27 skipped for unparsable formulas; an All-NaN warning marks molecules with no usable neutral mass, which are skipped, harmless). Arm chosen on calibration timsTOF (n=183), report scored once.

**Numbers (top-1 formula accuracy):**

| arm | cal all | cal timsTOF | report all | report timsTOF | report other |
|---|---|---|---|---|---|
| recorded (exp_099) | 0.545 | 0.519 | 0.534 | 0.495 | 0.604 |
| retrained | 0.545 | 0.525 | 0.527 | 0.490 | 0.594 |
| **offset** (chosen) | 0.576 | 0.574 | 0.581 | 0.568 | 0.604 |
| isotope | 0.522 | 0.486 | 0.500 | 0.453 | 0.585 |
| offset_isotope | 0.572 | 0.568 | 0.584 | 0.562 | 0.623 |

Report paired top-1, offset minus recorded: timsTOF +0.073 [0.026, 0.120] (19 gained, 5 lost, n=192); all +0.047 [0.010, 0.084]. Minus retrained: timsTOF +0.078 [0.031, 0.130]. Validation CE: offset 0.583 vs retrained 0.854.

**Verdict: SUPPORTED for the offset; REJECTED for the isotope term.** Correcting the timsTOF precursor mass alone lifts timsTOF top-1 by about 7 points, with non-timsTOF molecules unchanged (as expected: the offset only touches timsTOF). The isotope columns hurt (−4 points on timsTOF without the offset). Formula accuracy, not MRR; C1/C2/C3 MRR not measured. Decision: proposers that condition on formula hypotheses use exp_122's `offset` hypotheses (`use_formula_v2` True), starting with exp_123.

**Eligibility:** competition data and registered COCONUT through exp_099; no new asset, no NIST.

**Next:** exp_123 with `use_formula_v2` True; package the offset scorer for the Kaggle generator path; the carbon term needs a different feature before retesting.
