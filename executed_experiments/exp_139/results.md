# exp_139 v1 — metric-key hedge and distinct-answers audit

Author: J. Reviewed 2026-11-22.

**Hypothesis (idea_187, idea_184):** (1) some correct candidates score 0 because the metric's tautomer canonicalisation depends on how the structure is written; if mismatch rate × hedge recovery × 400 ≥ 2 molecules, exp_140's hedge arm is worth a slot. (2) The distinct-answers rule gains report MRR on the benchmark judge lists.

**Run:** `ckpts/exp_139/v1/20261122-2144`, Colab CPU, casmi code v36 / `51e4ccb`, RDKit 2026.03.3, 47.8 min (plan 10–30; the standard-key pass over 704,174 pool rows dominated). No `submission_files` listed, so no count on real 0.481 lists.

**Results:**

| check | result |
|---|---|
| training labels in the pool whose label SMILES and pool SMILES give different metric keys | 14 of 271,458 (0.005%) |
| of those, recovered by the hedge (depth 5, 2 variants per candidate) | 4 |
| pool SMILES not idempotent under the metric | 21 of 20,000 (0.1%) |
| expected hidden molecules recovered (4 / 271,458 × 400) | about 0.006 (threshold 2) |
| benchmark molecules sharing a judge leader | 2; 1 swapped |
| distinct-answers report MRR delta | −0.0017 [−0.0050, 0.0000] |

**Verdict: HEDGE_TOO_SMALL (pre-registered).** The mismatch rate is about 40× below the low end of the prediction (0.2–1.5%), so the metric key is stable for almost every pool structure and the hedge would recover far less than one hidden molecule. Distinct answers almost never applies (2 shared leaders) and the one swap hurt. C1/C2/C3 not split: neither arm reaches a molecule count where a class split would mean anything.

**Next:** exp_140 is not run (no hedge slot; the distinct arm is closed on this evidence regardless of a host ruling). idea_184 and idea_187 closed.
