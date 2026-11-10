# exp_081 v1 — failed visible baseline audit

Author: J · reviewed 2026-11-09

Source: user-supplied fork-of-notebookdade458e72.log and download (12).txt. Code commit 8380b91043ee6d5b9e3b0c0caa7a0b5471e89362, Best tier, 128 molecules / 1,177 spectra, seed 42. Run path printed in the log: /kaggle/working/ckpts/exp_081/v1/20261110-0205 (runtime timestamp; review uses the client date).

Hypothesis: instrument the attributed baseline to expose stages and ranking changes. Verdict: FAILED before evidence completion; hypothesis remains untested. No MRR@25 overall/C1/C2/C3 or LB score was produced. Existing public assets and the recorded v9 assumption were used; no new asset adopted.

Observed: Engine 2 completed 128 lists (~1,916 seconds), PubChem completed 128 lists (~895 seconds), library cache built, main models initialized. Source-neighborhood observation failed on its first molecule around 3,144 seconds (~52.4 minutes) with ModuleNotFoundError: No module named casmi.sprint_data. Cause: a lazy own-module import after the upstream casmi namespace takeover.

Runtime no longer active. Logs are evidence of completed stages but are not their recoverable artifacts. Saved output availability was not inspected. No evidence ZIP or successful archive is claimed. Permanent source fix and fresh-runtime repair cell: docs/EXP_081_NAMESPACE_FIX_2026-11-09.md. The expanded namespace regression and all 13 diagnostic tests pass locally; full real-asset rerun remains pending.
