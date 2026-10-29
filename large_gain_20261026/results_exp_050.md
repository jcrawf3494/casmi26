# exp_050 — forward fragment evidence, reviewed 2026-10-27

**Verdict: SUPPORTED as a retrieval-ranking research pilot under its recorded evaluation.** The calibration-selected 25% forward / 75% packaged-inverse mixture improves C2 MRR by **+0.058220**, CI95 **[0.031608, 0.086275]**, and C1 by **+0.022826**, CI95 **[0.007657, 0.041840]**. The C2 lower bound exceeds the configured +0.02 gate. Deployment and incremental gain over the stronger final-weight/corrected-fusion baseline remain unestablished. Preserve the trained model; the next step is inference-only comparison, not repeating training.

## Execution integrity and provenance

- Reviewed user file `C:/Users/Josh/Downloads/exp_050_forward_fragment_evidence.ipynb`; original is unchanged. Embedded 49-file source matches the authored `large_gain_20261026/src/casmi` package exactly, code version `8f6128791aec`. No new file/run checksum was computed for this review.
- All nine code cells have visible outputs; no unhandled error outputs. **WARNING:** all nine execution counts are null, and no execution timestamps survive in cell metadata. Thus a fresh top-to-bottom execution cannot be proven from this export. Printed records reach step 6,000, checkpoint loading, calibrated policy, complete NP report and final logging; no missing-result or partial-training indication was found in those outputs. Do not label this an independently verified fresh-run ordering.
- Cell02 reports Colab A100-SXM4 80GB, CUDA13.0, PyTorch2.11.0+cu130, Python3.13.16, RDKit2026.03.3. BF16 was configured; no fallback message is visible. Evaluation code uses FP32. The persistent training summary contains the selected active precision, but its contents are not separately supplied here.
- Cell08 reports **195.248 minutes (~3h15m)**, below the provisional A1004–12h estimate. The initial50-update projection was6.49h for training alone and overestimated the eventual session; cold fragment/Drive work can make such early estimates pessimistic. Exact stage timings are not available in this export.
- Run: `ckpts/exp_050/v1/af4c7e22cf2a87c59957`. Saved checkpoints are `forward_training/best.pt` and `forward_training/resume.pt`; final ranking calibration selected step6,000. Source writes checkpoints during training, and the notebook prints successful selected-weight loading.
- **Archive warning:** results writing succeeded, but automatic executed-notebook copying returned `TypeError: 'NoneType' object is not subscriptable`. This is a handled archive failure after the experiment report, not a training failure. Keep the downloaded notebook with its outputs. The expected Drive notebook destination is `executed_experiments/exp_050/af4c7e22cf2a87c59957/exp_050_forward-fragment-evidence__20261028-0046.ipynb`; that filename was printed as a manual destination, not confirmed saved. Its runtime-generated date is UTC-side October28; the user-facing review date is October27 America/New_York.

## Hypothesis and matched results (cells06–08)

Hypothesis: a fresh competition-trained candidate-to-fragment-intensity model supplies useful evidence beyond the packaged inverse scorer, while preserving library-present ranking. Checkpoint and mixture selection use the original96 non-NP calibration identities. The zero-forward option is available; NP is reported after the printed policy is frozen.

Selected policy: `fusion=production`, `generation=off`, `forward_weight=0.25`. Both neural scores are standardized within each candidate list before mixing; this is not a raw 25/75 interpolation of physical likelihood and inverse score units. Production fusion then uses the original library ordering/lead settings. NP C1 n210, C2/C3 n240:

| Arm | C1 MRR | C2 MRR | C3 MRR | Equal-proxy mean |
|---|---:|---:|---:|---:|
| Packaged inverse + original library fusion, zero-forward baseline | 0.619088613 | 0.262339624 | 0 | 0.293809412 |
| Forward neural evidence only + the same library fusion | 0.629613774 | 0.293321619 | 0 | 0.307645131 |
| Selected 25% forward mixture + the same library fusion | **0.641914879** | **0.320559358** | 0 | **0.320824746** |

- C2 selected-baseline **+0.058219734**, CI95[0.031608185,0.086274958], approximately **22.2% relative** to0.262340. C1 **+0.022826267**, CI95[0.007656864,0.041840183]. These are conditional per-query bootstrap intervals for this trained setup; they omit model-selection and training-seed uncertainty.
- C2 top1 improves **34→47/240**, top3 **70→82/240**, top25 **184→199/240**. C1 top1 **112→117/210**, top3 **134→138/210**, top25 **183→190/210**. Candidate reach stays C2 **236/240**, C1 **210/210**. The gain comes from ordering existing candidates, not recovered missing structures.
- The field named `forward_standalone` still uses production library fusion. It is not a raw forward-only ranker result. Likewise the printed0.246958 under the unverified16/45/39 scenario is conditional arithmetic, not a hidden leaderboard forecast.

## Setup validity and limitations

- No new result-invalidating model/scoring or held-out answer-insertion defect was identified in the reviewed source. Context authenticates the original wildcard split; training uses graph-supported training identities only and excludes calibration/all NP identities from supervised positive spectra. Forward training samples genuine molecule/spectrum pairs; evaluation candidates come from fixed input-only screening. Candidate lists are keyed by the competition canonical identity, and padding is appended after scoring.
- **Known evaluation limitation remains:** this original050 package uses the clipped10-ppm neural/library candidate list with legacy production fusion confidence, not the later independent20-ppm list. Both selected and zero-forward arms use that same older evaluation; the positive result is internally matched there. However, the limitation can change calibration choices and interact with the neural ordering. Corrected fusion must be replayed before adoption.
- **Stronger inverse comparison remains missing:** the0.262340 control is the packaged-best inverse ensemble, not the final046 ensemble whose corrected lead1/gen-off C2 is0.311452. Comparing050's0.320559 directly with0.311452 gives a descriptive+0.009108 across different fusion configurations, not an isolated forward gain or a paired interval. Test the final ensemble with/without forward evidence under the same candidates, library list and fusion before replacing the baseline.
- **Attribution control remains missing:** the experiment compares learned forward evidence against no forward evidence; it does not compare against uniform fragment probabilities, a simple mass-coverage scorer or untrained forward weights. Some gain may come from the legal fragment grammar itself. A cheap scoring-only control can distinguish that from learned intensity benefits and potentially identify a cheaper inference method.
- **Selection uncertainty:** single forward training seed50, the original96 calibration identities and10 mixture/fusion combinations; the240 NP examples already informed this project. There is no newly reserved confirmation set in050. Null execution counts reduce execution-order assurance. No score here establishes hidden-test transfer or a0.7 route.
- Pandas concat FutureWarnings are nonfatal. Automatic notebook archive failure affects preservation of the executed record; it does not require retraining. Keep both selected and optimizer/RNG checkpoints and the local downloaded notebook.

## Training and secondary findings (cell05)

| Update | Calibration C2, forward ranker | Recent training loss | Recent grammar-explained weight |
|---|---:|---:|---:|
| 1,000 | 0.217287 | 4.9278 | 0.3451 |
| 2,000 | 0.226007 | 4.5391 | 0.3437 |
| 3,000 | 0.227904 | 4.4618 | 0.3457 |
| 4,000 | 0.229284 | 4.4206 | 0.3454 |
| 5,000 | 0.230514 | 4.4214 | 0.3421 |
| 6,000 | **0.234048** | 4.3615 | 0.3460 |

- Calibration ranking continues improving at the last checkpoint; no evidence establishes that6,000 updates is the best possible training horizon. That is a reason to preserve resumable state, not proof that more training will yield a large gain.
- The bounded grammar explains only about **34–35% of retained observed weight on recent training batches**, where the code uses square-root-intensity-normalized weights and its configured two-sigma mass-match criterion. This is not raw intensity coverage, NP coverage, an MRR ceiling or a measure of a correct candidate's rank. The nearly constant coverage is expected from a fixed grammar and is independent of learned probabilities.
- Grammar limitations include single non-ring cleavages, capped two-cut ring openings, hydrogen-transfer/adduct hypotheses and a96-fragment cap. Multiple cleavages, rearrangements and some ion pathways are omitted. Broader grammar and truncation diagnostics are reasonable follow-ups if the learned branch survives matched final-weight replay; simply increasing neural width does not add absent mass hypotheses.
- All arms have C3 reach0 and MRR0. This is a ranking-only experiment with own/neighbor/wide generation seed counts0. It creates no new candidate identities;051 remains the separate reach branch. Applying the forward scorer to generated molecules is promising but **untested** here.

## Next actions

1. **Preserve** `forward_training/best.pt`, `resume.pt`, `training_summary.json`, the `forward_fragments/` bank and saved `forward_scores/`. Keep the downloaded executed notebook; manually retain it in the printed Drive archive folder when convenient. Do not rerun three hours merely to fix an archive copy.
2. **Scoring-only finishing pass:** final046 inverse weights with/without this learned050 evidence, corrected independent-library/confidence handling, identical candidate lists, ranker-only and matched fusion controls, zero-forward selectable on calibration, then fixed confirmation/NP reporting. No retraining or new external dataset is needed. A new replay must follow current timestamp/path-based no-file-hashing rules; do not rerun old integrity machinery solely for this review.
3. Include a uniform-fragment/simple mass-support control to test whether learned intensity weighting adds value beyond grammar. Only after that comparison choose a training extension versus a broader legal fragmentation vocabulary.
4. Continue051 candidate generation; test whether this evidence can rank its new candidates early. Do not turn deletion-C3 answer access back on to manufacture a nonzero result. Keep049 unchanged sweeps stopped.

Eligibility: original competition-derived spectra/structures, own randomly initialized forward model and original own inverse weights; existing registered COCONUT CC0/CC BY4.0. No external learned artifact, competitor weight, NIST source or inference service introduced. Local review/ledger updates only; no new notebook, training, Git commit, push, merge, upload or submission.
