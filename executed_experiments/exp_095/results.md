# exp_095 v1 — frozen calibration selection

Author: J. Reviewed 2026-11-17.

**Hypothesis:** calibration-selected model/blend choices should show a positive paired report effect before production refit.

**Run:** `ckpts/exp_095/v1/20261117-1539`, Colab CPU, casmi code v29 / `72c3dff`, RDKit 2026.03.3. `stages` set to `['encoders', 'cross', 'pretrained']` (exp_091, 092, 094), so exp_090 was deliberately left out; the runbook allows this smaller experiment. Challenger weights 0.1 / 0.25 / 0.5, 2,000 bootstrap draws, minimum gain 0.005. Cells executed in order, no errors, verdict `KEEP_BASELINE`.

**Numbers:** none printed. The selected arm, calibration grid and paired report effect are in `selection.json` in the run folder on Drive, which was not opened.

**Verdict: REJECTED.** No calibration-selected model or blend passed the confirmation gate, so the original public baseline stays. This matches 091/092/094, whose best arms scored 0.13–0.19 calibration MRR against the baseline's 0.787 on the same shortlist.

**Eligibility:** competition data, registered COCONUT, public-baseline candidates under J's v9 working assumption; reads only the upstream runs' saved scores.

**Next:** skip exp_096/097. With the baseline selected they would only rebuild the existing 0.481 submission. The post079 line is closed.
