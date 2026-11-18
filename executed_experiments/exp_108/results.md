# exp_108 v1 — pool key hygiene

Author: J. Reviewed 2026-11-18.

**Hypothesis (idea_173):** salts and charges in pool or label SMILES may change metric keys; LargestFragmentChooser plus Uncharger measures how many keys move.

**Run:** `ckpts/exp_108/v1/20261118-0511`, Colab CPU, casmi code v30 / `6cd1304`, RDKit 2026.03.3. Cells 1–5 in order, no errors, 23.6 min (plan 5–30). The notebook prints only `MEASURED`; numbers are from `metrics.json`, which J printed afterwards.

**Numbers:** pool rows 704,174; with salt or charge 21,343 (3.0%); keys changed by cleanup 3,399 (0.48%), all from the external (COCONUT) source; newly matched train keys 0. Labels with salt or charge 4,826, with a dot (salt) 0, label keys changed by cleanup 0.

**Verdict: REJECTED as a lever.** Cleanup moves 0.48% of pool keys, recovers no train answer, and changes no label key (labels carry charges but no salts, and uncharging does not move InChIKey14). Decision: no pool cleanup step.

**Eligibility:** competition data plus registered COCONUT.

**Next:** none.
