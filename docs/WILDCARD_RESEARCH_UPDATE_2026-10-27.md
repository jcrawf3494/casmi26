# Wildcard research handoff — 2026-10-27

**Update2026-10-28:** PR119 is merged. 050v1/v2 have completed; [v2 results](../forward_finish_20261027/results.md). Current leaderboard champion is0.244 from028v4. Use [new exp052/053](../submission_comparison_20261028/README.md) for deployment; historical047 remains retired. Statements below describe the earlier handoff.

This PR brings the local wildcard research, notebook sources, plans and reviewed results into the current repository. The earlier [72-hour plan](NEXT_72_HOURS_2026-10-25.md) is already on main. No leaderboard submission or new hidden score accompanies this update.

## Current decision

Keep the **frozen final 046 ensemble**, independent 20-ppm spectral-library list, library lead 1 and generation off as the principal wildcard ranking baseline. Its NP development MRR is **C1 0.615088 / C2 0.311452 / deleted-C3 0**. This is a local proxy result, not the production leaderboard score.

Revised hard-negative 049 fixed the weak training contrast but did not produce the required gain. Stop unchanged mining/step sweeps, preserve its checkpoints, and review 050's forward-spectrum evidence and 051's candidate reach next. No experiment here establishes a feasible route to 0.7 yet.

## Notebook index

Local wildcard experiment numbers are a separate namespace from GitHub's existing fingerprint/scorer experiments 046–048. The folders preserve those names and histories without replacing current root notebooks, helpers or configs.

| Local experiment | Notebook | Status and interpretation |
|---|---|---|
| 046 original Molecular Sudoku | [Training](../wildcard_20261025/notebooks/exp_046_wildcard-molecular-sudoku.ipynb) | Original two-seed training completed; retain best exports and final optimizer/model checkpoints. Later recovery/finishing passes supersede its inference conclusions. |
| 047 original offline companion | [Offline draft](../wildcard_20261025/notebooks/exp_047_wildcard-offline-inference.ipynb) | Historical, unrun submission draft. It predates the corrected inference and current run-policy rules; do not submit or treat it as production-ready. |
| 046 recovery v2 | [Recovery](../wildcard_recovery_20261026/notebooks/exp_046_wildcard-molecular-sudoku_v2.ipynb) | Completed and [reviewed](../wildcard_recovery_20261026/results.md); later finishing fixes the remaining library confidence/list mismatch. |
| 046 finishing v3 | [Finishing](../wildcard_finish_20261026/notebooks/exp_046_wildcard-molecular-sudoku_v3.ipynb) | Completed and [reviewed](../wildcard_finish_20261026/results.md); independent library lists, final-checkpoint comparison and saved-score controls. Original executed run used a documented empty-score-array hotfix. |
| 049 hard negatives v1 | [Original 049](../large_gain_20261026/notebooks/exp_049_hard-negative-ranking.ipynb) | Completed; [no large gain](../large_gain_20261026/results.md). At least half the original hard/random slates contained identical negative identities. |
| 049 hard negatives v2 | [Revised 049](../hard_negative_v2_20261027/notebooks/exp_049_hard-negative-ranking_v2.ipynb) | Completed; [no large gain](../hard_negative_v2_20261027/results.md) after creating real subsets, both final warm starts and corrected fusion. Tuning retained frozen weights. |
| 050 forward fragment evidence | [050](../large_gain_20261026/notebooks/exp_050_forward-fragment-evidence.ipynb) | User reported this running when 049 v2 was built. No completed 050 result has been reviewed in this update. Original run remains unchanged; later adoption requires corrected evaluation. |
| 051 scaffold fragment assembly | [051 draft](../large_gain_20261026/notebooks/exp_051_scaffold-fragment-assembly.ipynb) | Built, unrun local draft. Tests new candidates rather than only reordering the database. Bring the draft into current run-policy compliance before a new run. |

Every folder includes its source/configuration and input/run guide. Training assets and executed notebooks with outputs remain on Drive; the checked-in notebooks are the lightweight authored sources. Do not infer execution of 050/051 from their presence in Git.

## Reviewed numbers

All numbers below are iterative NP development proxies, not a fresh hidden-test estimate. Deleted-C3 is an artificial removal experiment, not proof of PubChem novelty. No true answer is inserted into operational candidates.

| Run / arm | C1 MRR | C2 MRR | C3 MRR |
|---|---:|---:|---:|
| 046 recovery v2 selected | 0.616708 | 0.261913 | 0.002334 |
| 046 finishing v3 selected | 0.610798 | 0.294953 | 0.002443 |
| Frozen final ensemble, independent library, generation off | 0.615088 | 0.311452 | 0 |
| 049 v2 random subsets | 0.617396 | 0.304393 | 0 |
| 049 v2 hard subsets | 0.614944 | 0.303431 | 0 |
| 049 v2 wider random slates | 0.618769 | 0.312267 | 0 |

049 v2 hard-minus-random C2 is **-0.000962**, CI95 **[-0.013787, 0.011387]**; hard-minus-frozen is **-0.008021**, CI95 **[-0.026571, 0.009368]**. Neither supports the predeclared +0.02 scaling target. The wider arm's +0.000815 over frozen is also uncertain and was not selected on tuning; do not promote it by looking at NP.

The revised mining contrast was real: 5,118 usable records, median 16 negatives, only 3.3% identical hard/random sets, teacher-score gap +2.85 raw units. Same-formula hard MRR 0.354080 versus frozen 0.368767 gives no demonstrated isomer-ranking lift. The 64 tuning C2 identities contain only 32 reachable answers, compared with 236/240 on NP, so calibration mismatch remains a limitation.

C3 is exactly zero in ranking-only 049 because its answers are absent from neural candidates, library hits, generated rows and padding. The audit passed for all 96 calibration / 240 NP identities. It is a structural reach ceiling, not a training crash. 051 is the branch intended to test legal generation.

## Files and policy boundaries

- Original exports, datasets, learned weights, cached embeddings, fixture binaries and local Python environments are excluded from this PR. Existing Drive paths are documented in each run guide. 049 v2 uses the original final `seed_42/resume.pt` and `seed_1337/resume.pt`; no 050 result or new dataset is needed to reproduce its completed run.
- Completed experiment source/config snapshots are retained without re-stamping, consistent with **rules.md §0.9's executed-notebook exception**. They include historical integrity checks and old run-directory conventions. This is archival publication, not approval to introduce that machinery into another notebook.
- **Current root rules remain authoritative.** Historical unrun 047/051 drafts and any future revisions need the current timestamp/path-based run convention and no data/model/run hashing before another run. The old snapshot-local rule copies or comments do not override current root rules. This PR does not rewrite a running 050 or retrospectively alter completed experiments.
- Historical local `idea_107` means Molecular Sudoku. The repository's existing idea_107 remains the candidate-specific peak–graph pilot; the imported local history is mapped to **idea_116**. Existing evidence for idea_063 and the separate metric-loss proposal idea_093 is preserved.
- All adopted data and weights here are our existing competition derivatives and registered COCONUT assets. No new external learned artifact, competitor checkpoint or NIST asset is introduced. No submission, merge or auto-merge is performed by this PR.

## Validation and next steps

Before publication: bounded source/JSON/notebook-order checks, snapshot-relative notebook prechecks, relative-link checks and a staged credential/binary review. Seven notebooks pass their snapshot precheck. Historical 046 v3 retains the recorded original `178489afe2ec` cell stamp while its source folder includes the documented empty-array hotfix; that known mismatch is reported rather than re-stamping an executed record. Current main's different root package is not the source version for these snapshots. Earlier build reviews already exercised small synthetic CPU update/resume/cache/metric checks; they are not rerun as a full training suite. Actual completed-run evidence and limitations are recorded in each results file.

1. Keep the frozen final wildcard baseline and all selected/final checkpoint files on Drive.
2. Review completed 050 outputs when available; preserve its training even if fused evaluation needs replay.
3. Bring the unrun 051 draft into current run-policy compliance, then measure candidate reach and early ranks separately.
4. Explore input-only calibrated fusion or new representation/evidence, rather than more unchanged hard-negative training. A legitimate library-present/absent confirmation design is required; proxy class labels cannot route test predictions.
