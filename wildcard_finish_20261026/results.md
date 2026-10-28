# exp_046 v3 finishing pass — executed/reviewed 2026-10-26

Hypothesis: corrected library fusion and saved final checkpoints recover useful performance without training. **SUPPORTED for the calibration-selected development policy versus the v2 database control; no hidden score or 0.7 route established.**

| NP proxy MRR@25 | V3 selected | V2 database |
|---|---:|---:|
| C1 (210) | 0.6107984476 | 0.6190886128 |
| C2 (240) | 0.2949529350 | 0.2623396236 |
| Deleted-C3 (240) | 0.0024425647 | 0 |

Selected on calibration: all four checkpoints, independent library, lead 1, direct generation, offset -1. C2 paired gain +0.0326133114, CI95 [0.0123414664,0.0534067016]; C1 -0.0082901652, CI crosses zero; C3 +0.0024425647. Equal-proxy macro 0.3027313158, not a hidden class mixture.

Ranker-only C2: packaged ensemble 0.3138273615; final ensemble 0.3518549616. This is a descriptive checkpoint comparison; the selected policy remains the calibration-chosen four-model blend. Retained-confidence correction alone changed no NP scores (zero NP false-lead cases, five calibration cases per proxy); independent-library restoration alone slightly worsened NP scores.

C3 proposal reach 16/240, six top-25 hits, zero top-3. Cap replay on 24 calibration queries found one answer in both old/expanded pools and no model-versus-key cap lift; not exhaustive. Networking remains untested: zero calibration edges, 63/240 NP C2/C3 queries connected. All optional 049–051 replays were skipped.

A100-SXM4-80GB, 63.0-minute wall-clock session versus provisional 45–150 minutes. Source 178489afe2ec plus visible empty-array runtime hotfix; helpers match authored source after that one-line change. Exact v2 replay reproduced all prior MRRs; cached-score parity max error 1.90735e-6. No error outputs remain; archive succeeded. Early execution counts are missing, so strict fresh-run order is not independently proven. Existing competition/registered COCONUT/own-weight assets only; no training or external asset adopted.

Input: `C:/Users/Josh/Downloads/exp_046_wildcard_molecular_sudoku_v3.ipynb`; SHA256 `0fbeffc365c89cfad61258de48c74bf68e0a63e53d4d22a1bade635774117cd5`. Drive run `ckpts/exp_046/v3-finishing/b72a8047058cc2f3eaa5`. NP is iterative development.

Next: preserve both packaged and final checkpoints; proceed to 049/050 discrimination experiments and 051 broader reach. Corrected replay remains available when those runs finish. No further 046 rerun is justified by this result alone; current production/wildcard ensembling still needs a shared unseen fold-4 evaluation.

Deep follow-up audit: no additional selected-path score-column, cached-score, metric, canonical deduplication or reference-exclusion bug reproduced. Independent official-SMILES RR checks passed for all nine views. The report omits the selected all-four/independent/lead-1 policy with generation off; that CPU-only saved-score control is needed to isolate generation cost. C1 safety within 0.005 is not established: observed loss -0.008290 and lower CI -0.027189. C2 gain is positive, but its lower CI 0.012341 does not establish a minimum 0.02 gain. The 441-policy calibration has only 96 distinct identities; bootstrap intervals omit policy-selection/adaptive-development uncertainty. Cap audit did not expand switch_products=16, reseed with final weights, or test bridges. These qualify conclusions without invalidating the reported MRRs. The sum-message graph model also has a proven indistinguishable pair of distinct regular cage isomers; prevalence in actual NP candidates is unknown, so it is an architectural limit, not an observed cause of these errors.
