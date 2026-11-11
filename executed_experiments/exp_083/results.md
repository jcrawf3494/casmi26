# exp_083 component removals — reviewed 2026-11-10

Author: J

Hypothesis: matched outer-component removals reveal ranking effects after faithful control replay. Five ordered cells, final DIAGNOSTIC_COMPARISON; seven caught missing-e004_candidate_inputs.json errors disable physical scoring in control and six arms. All eight arms MRR.99609375,top1 127/128,recall25 1; paired deltas0 in both64-query splits; C1/C2/C3 unassigned. These are exposed diagnostic metrics, not CV or LB.

Verdict INVALID-SETUP: matching final lists does not establish successful physical-stage replay. Source staging omits required JSON and accepts upstream fallback. No production removal justified. ColabCPU/RDKit2026.03.3/codev17, run20261111-0321; elapsed unavailable. Existing public assets/v9 working assumption retained. Next repair dependency staging and stage-success checks, invalidate stale replay caches, rerun083 from preserved081 evidence. Review only; no repair executed.
