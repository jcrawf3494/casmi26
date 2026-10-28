# exp_050 v2 — scoring-only forward evidence replay

Reviewed 2026-10-28; Author: J. Executed download: `C:/Users/Josh/Downloads/exp_050_forward_fragment_evidence_v2.ipynb`. Run: `exp_050/v2-evidence-replay/20261027-2213`; code `fd9daf2ab40b` matches all eight local embedded modules. Hypothesis: forward evidence improves final046 under corrected independent-library fusion, beyond uniform fragments/mass support.

Cell07 reports NP C1 n210, C2/C3 n240. Common fusion: independent20ppm, lead1; generation off. Weights selected on the original96 calibration identities: learned0.50, uniform0.25, coverage0.25.

| Arm | C1 MRR | C2 MRR | C3 MRR |
|---|---:|---:|---:|
| Frozen final046 | 0.659036 | 0.311452 | 0 |
| Calibration-selected learned50% | 0.684757 | 0.365876 | 0 |
| Fixed learned25%, diagnostic | 0.675078 | 0.372294 | 0 |
| Uniform50%, matched weight | 0.673941 | 0.350481 | 0 |
| Uniform50% with learned background | 0.678390 | 0.366337 | 0 |
| Mass coverage50%, matched weight | 0.675407 | 0.338656 | 0 |
| Calibration-selected uniform25% | 0.669981 | 0.364872 | 0 |
| Calibration-selected mass coverage25% | 0.664655 | 0.359889 | 0 |

Selected equal-proxy mean approximately0.350211 versus0.323496, computed from printed rounded class means; not a hidden-class mixture. Paired selected-frozen: C1 +0.025720727 CI95[0.001701844,0.051022012]; C2 +0.054424381 CI95[0.013951535,0.095231018], 17.5% relative. Learned-selected versus tuned uniform C2 +0.001004195 CI[-0.022167036,0.023690251]; versus background-matched uniform -0.000460440 CI[-0.017135209,0.017142336]. Learned intensity advantage is NOT ESTABLISHED. Fixed25% must not replace the calibrated50% by selecting on this NP report.

Original C2 replay exactly0.3205593576478748, absolute difference0. All experiment cells have ordered counts1–6/8–10 and completed outputs; no error outputs. Extra shutdown cell count11 intentionally has no output. No new result-invalidating defect found in source/controls/reference-isolation review or tiny CPU metric/probability checks. C1 intentionally uses a new clean spectrum split and cannot be compared directly with older0.615088 C1. Calibration/NP are previously inspected development populations; paired intervals omit selection/training-seed uncertainty. Saved full metrics, ranker-only scores and per-query diagnostics live on Drive and are not all printed in this download.

A10080GB, Python3.13.16, PyTorch2.11.0+cu130, RDKit2026.03.3; 210.1min versus forecast40–120min. C1 scoring152.7min dominates; budget3–5h for similar full replays. Best/resume/summary preservation and notebook archive succeeded: `ckpts/exp_050/v2-evidence-replay/20261027-2213/preserved_forward_training/` and `executed_experiments/exp_050/v2-evidence-replay/20261027-2213/exp_050_forward-evidence-replay__20261027-2213.ipynb`, under `MyDrive/casmi26/`.

Verdict: **SUPPORTED_DEVELOPMENT_GAIN** over final046; unique learned-intensity benefit **INCONCLUSIVE**. Keep the calibrated50% learned blend and tuned uniform competitor, preserve all weights/scores; no retraining or repeat of this replay is needed. Next: finish051 and test these scorers on its generated candidates; prioritize fragmentation vocabulary/background handling over an unchanged larger/longer intensity-network run. C3 remains structural zero; no hidden score or established0.7 route.

Eligibility: own competition-trained models/data and existing registered COCONUT-derived lists (CC0/CC BY4.0, register2026-10-17); no new external asset, competitor artifact or NIST. Original user notebook and training artifacts unchanged. Local review/ledger updates only; nothing pushed, merged, uploaded or submitted.
