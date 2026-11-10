# exp_081 v1 — two failed audit attempts

Author: J · reviewed 2026-11-10

First attempt: supplied logs on Nov9, code8380b91, 128 molecules/1177 spectra, run ckpts/exp_081/v1/20261110-0205. Failed ~3144s on a lazy sprint_data import after the upstream casmi namespace takeover. Engine 2 and PubChem had completed. Eager binding fixes that adapter defect.

Second attempt: user-provided traceback on Nov10, after cell48/49/51 success. Cell49 reported changed_molecules1, changed_top1=0, measured_score=None. Cell52 failed because our adapter skipped cell50 and e004_verification.json was absent. Restore original cell50 and its original preflight28 with diagnostic path adaptation. The numerical overlay and its control verification remain active. Runtime ended; code version, duration and second run folder were not supplied.

Hypothesis remains untested; no complete audit/evidence ZIP, MRR@25 overall/C1/C2/C3 or LB score. Existing registered public assets and v9 working assumption apply; no new asset. No inference artifacts can be recovered from text logs alone; saved Output availability was not inspected. Combined repair cell: docs/EXP_081_RECEIPT_FIX_2026-11-10.md. All13 diagnostic tests pass, including real original 28/50/52 execution under a conflicting upstream package. Full GPU rerun remains pending.
