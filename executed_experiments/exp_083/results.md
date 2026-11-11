# exp_083 v2 completed — reviewed 2026-11-10

Author: J

DIAGNOSTIC_COMPARISON, five ordered cells. Codev18/ff8e2be90d3b,RDKit2026.03.3,ColabCPU;run20261111-0412. Physical control128 rows/7.47s,25 changed lists,36 swaps,0 leader changes,no timeout. Final control parity and stage guards pass. All7 removals complete; all8arms MRR.99609375,top1 127/128,recall25 1; calibration/report64 each have delta0/CI[0,0]. C1/C2/C3 unassigned. Existing public assets/v9 working assumption retained.

Verdict: valid diagnostic, no answer-rank gain or harm demonstrated. Exposed all-library-hit cohort cannot justify production removal. No rerun needed; continue086 and evaluate hidden079 result. Earlier failedv1 history follows.

# exp_083 component removals — reviewed 2026-11-10

Author: J

Hypothesis: matched outer-component removals reveal ranking effects after faithful control replay. Five ordered cells, final DIAGNOSTIC_COMPARISON; seven caught missing-e004_candidate_inputs.json errors disable physical scoring in control and six arms. All eight arms MRR.99609375,top1 127/128,recall25 1; paired deltas0 in both64-query splits; C1/C2/C3 unassigned. These are exposed diagnostic metrics, not CV or LB.

Verdict INVALID-SETUP: matching final lists does not establish successful physical-stage replay. Source staging omits required JSON and accepts upstream fallback. No production removal justified. ColabCPU/RDKit2026.03.3/codev17, run20261111-0321; elapsed unavailable. Existing public assets/v9 working assumption retained. Next repair dependency staging and stage-success checks, invalidate stale replay caches, rerun083 from preserved081 evidence. Review only; no repair executed.
