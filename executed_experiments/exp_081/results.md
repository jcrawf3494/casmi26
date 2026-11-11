# exp_081 completed run — 2026-11-10

Author: J

Source xp-081-baseline-execution-audit-v2 (1).ipynb. Hypothesis: instrumentation exposes stages, costs and decisions. AUDIT_COMPLETE, five ordered cells, no exceptions. Kaggle CUDA/RDKit2026.03.3, code8380b91043ee; both adapter repairs verified. 128 molecules/1177 spectra, metadata elapsed1h50m44s. Inner baseline102.9min; engine2 1901s, forward models1259s, PubChem901s. Public/v80 per-spectrum passes128/128,46s each; completion follows parity checks. Documentation prior reorders124 secondary lists; Parallax25rows/38swaps;0 leaders changed by these layers. Mass prior touches73 lists,469 penalties; final mass lead0 moves. Rank2 insertions0, LOTUS backfills0, final outsider fills0. All128 library-hit flags limit generalization; no MRR or C1/C2/C3 values printed, no LB. Existing scoped assets/v9 assumption retained. Run ckpts/exp_081/v2/20261110-1512. ZIP announced at /kaggle/working/baseline_audit_evidence.zip; contents not independently opened. Transfer to MyDrive/casmi26/workflow/baseline_audit_evidence.zip, then082–086 may run concurrently. Do not submit081.


## Uploaded081 evidence inspected; tie/fallback behavior — 2026-11-10

- Read selected ZIP JSON/Parquet records directly without executing bundled code. evidence.json complete=true/AUDIT_COMPLETE;128 labeled training molecules,1,177 spectra. Final MRR.99609375,top1 127/128,recall25 128/128; C1/C2/C3 UNASSIGNED(n0/null). This is exposed diagnostic performance, not clean validation or a new LB.
- Candidate records show core_43 all128 at rank1; core_45 and all subsequent captured finals have127 rank1 and audit_00038 rank2. Frozen source cell45 contains two-engine rank fusion. One regression is localized to that transition; no claim that removing the stage helps hidden molecules. Source-membership coverage is incomplete (pubchem unknown125/128); unknown is not absent. Archive includes candidate/stage decisions, source windows and per-spectrum evidence for082–086.
- New ranker breaks exact score ties by ascending candidate_key, both individual ranking and fused output; no confidence-based secondary chemistry score. Fresh inference with empty challenger slate preserves attached/recomputed baseline choices. Weak nonempty slates are still ranked: no calibrated abstention threshold. Remaining slots use deterministic pool-order filler; this is format completion, not meaningful identification. Missing structures cannot be invented by the Qwen ranker. These behaviors were inspected, not changed.

## Earlier repair history (superseded by completed v2 above)

# exp_081 v1 — two failed audit attempts

Author: J · reviewed 2026-11-10

First attempt: supplied logs on Nov9, code8380b91, 128 molecules/1177 spectra, run ckpts/exp_081/v1/20261110-0205. Failed ~3144s on a lazy sprint_data import after the upstream casmi namespace takeover. Engine 2 and PubChem had completed. Eager binding fixes that adapter defect.

Second attempt: user-provided traceback on Nov10, after cell48/49/51 success. Cell49 reported changed_molecules1, changed_top1=0, measured_score=None. Cell52 failed because our adapter skipped cell50 and e004_verification.json was absent. Restore original cell50 and its original preflight28 with diagnostic path adaptation. The numerical overlay and its control verification remain active. Runtime ended; code version, duration and second run folder were not supplied.

Hypothesis remains untested; no complete audit/evidence ZIP, MRR@25 overall/C1/C2/C3 or LB score. Existing registered public assets and v9 working assumption apply; no new asset. No inference artifacts can be recovered from text logs alone; saved Output availability was not inspected. Combined repair cell: docs/EXP_081_RECEIPT_FIX_2026-11-10.md. All13 diagnostic tests pass, including real original 28/50/52 execution under a conflicting upstream package. Full GPU rerun remains pending.

# exp_081 v1 — failed visible baseline audit

Author: J · reviewed 2026-11-09

Source: user-supplied fork-of-notebookdade458e72.log and download (12).txt. Code commit 8380b91043ee6d5b9e3b0c0caa7a0b5471e89362, Best tier, 128 molecules / 1,177 spectra, seed 42. Run path printed in the log: /kaggle/working/ckpts/exp_081/v1/20261110-0205 (runtime timestamp; review uses the client date).

Hypothesis: instrument the attributed baseline to expose stages and ranking changes. Verdict: FAILED before evidence completion; hypothesis remains untested. No MRR@25 overall/C1/C2/C3 or LB score was produced. Existing public assets and the recorded v9 assumption were used; no new asset adopted.

Observed: Engine 2 completed 128 lists (~1,916 seconds), PubChem completed 128 lists (~895 seconds), library cache built, main models initialized. Source-neighborhood observation failed on its first molecule around 3,144 seconds (~52.4 minutes) with ModuleNotFoundError: No module named casmi.sprint_data. Cause: a lazy own-module import after the upstream casmi namespace takeover.

Runtime no longer active. Logs are evidence of completed stages but are not their recoverable artifacts. Saved output availability was not inspected. No evidence ZIP or successful archive is claimed. Permanent source fix and fresh-runtime repair cell: docs/EXP_081_NAMESPACE_FIX_2026-11-09.md. The expanded namespace regression and all 13 diagnostic tests pass locally; full real-asset rerun remains pending.
