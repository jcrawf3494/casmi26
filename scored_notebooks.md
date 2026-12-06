# scored_notebooks.md — Kaggle Submission Scoreboard
> One row per Kaggle submission, created AT SUBMIT TIME (LB columns blank until the score
> returns). The Label column is your human name for the run — what you'd call it out loud.
> Predicted LB is written BEFORE submitting (rules.md §7); the gap between predicted and
> actual is how we learn whether local CV can be trusted. Private LB stays empty until the
> competition-end reveal. 5 submissions/day — every row here should have earned its slot.

| Sub tag | Date | Label | exp_id | Executed notebook | Kaggle datasets (pinned) | CV C1/C2/C3/all | Predicted LB | Public LB | Private LB | Final pick? | Notes |
|---------|------|-------|--------|-------------------|--------------------------|-----------------|--------------|-----------|------------|-------------|-------|
| sub-0000-0 | — | (template row) | exp_000 | exp_000_slug__YYYYMMDD-HHMM.ipynb | casmi26-weights-v1; casmi26-candidates-v1 | –/–/–/– | 0.00 | | | | |
| sub-1011-1 | 10-11 | Layer A library match (binned cosine) | exp_002 | exp_002_layerA_submission_v3__20261011-0358.ipynb | casmi26-wheels; casmi26-exp004-keys (versions not recorded) | 0.898/0/0/– | 0.25 (0.10–0.40) | 0.127 | | | idea_002 probe: implies ~14–16% of hidden molecules are in-library |
| sub-1013-1 | 10-13 | Layer A library match (entropy, ppm 20) | exp_002 | exp_002_layerA_submission_v4__20261013-0207.ipynb | casmi26-wheels; casmi26-exp004-keys (versions not recorded) | 0.9306/0/0/– | — (not written before submitting) | 0.149 | | | exp_010's winner adopted; tier=Good so candidates were capped at 3,000/spectrum |
| sub-1013-2 | 10-13 | Layer A library match (entropy, ppm 20) — uncapped rerun | exp_002 | exp_002_layerA_submission_v5__20261013-0304.ipynb | casmi26-wheels; casmi26-exp004-keys (versions not recorded) | 0.9306/0/0/– | 0.149 (identical predictions expected) | 0.149 | | | `cand_cap` off. Same score as sub-1013-1, confirming the 3,000-candidate cap never bound |
| sub-1013-3 | 10-13 | Layer A library match (entropy, **ppm 30**) | exp_002 | exp_002_layerA_submission_v6__20261013-0420.ipynb | casmi26-wheels; casmi26-exp004-keys (versions not recorded) | 0.9306/0/0/– | 0.149 (C1 proxy unchanged, so no lift expected) | 0.149 | | | idea_054 probe. Window widened for real (cell 06 1065s vs 780s at ppm 20) and converted nothing. tier=`Better` |
| sub-1013-4 | 10-13 | Same file as sub-1013-3 (tier=`Best`) | exp_002 | exp_002_layerA_submission_v6__20261013-0423.ipynb | casmi26-wheels; casmi26-exp004-keys (versions not recorded) | 0.9306/0/0/– | 0.149 (identical predictions) | 0.149 | | | **Slot wasted.** `tier` only sets `cand_cap` and both Better and Best set it to None, so this was byte-identical to sub-1013-3. tier collapsed in v7 |
| sub-1014-1 | 10-14 | Layer A library match (entropy, ppm 20, **no `train_ppm_quality` filter**) | exp_002 | *(no executed copy — the uploaded v7 has no outputs)* | casmi26-wheels; casmi26-exp004-keys (versions not recorded) | 0.9306/0/0/– (unverified for this run) | 0.149 (idea_055; no lift expected after v6) | 0.149 | | | **Third 0.149. Layer A is at its arithmetic ceiling (0.9306 x 16.01% share); even C1=1.000 scores 0.1601.** No further Layer A submissions |

## Calibration log (update after each score returns)
Track the CV↔LB relationship so final picks can be made on CV with confidence:
- sub-1011-1 (exp_002, library match only): predicted 0.25, got 0.127. The C1-proxy CV (0.898) is not the problem; the hidden test is only ~14–16% in-library, so ~85% of the score must come from C2/C3.
- sub-1013-1 (exp_002 v4, entropy similarity at ppm 20): **0.149**, up +0.022 from sub-1011-1's 0.127.
  No predicted LB was written before submitting — a rules §7 miss on my side, and the one number that would
  have told us whether the C1 proxy is trustworthy at this scale. What we can still say: the C1 proxy rose
  +3.7% relative (0.8976 → 0.9306) while the LB rose +17.3%, so the proxy UNDER-predicts a change that adds
  retrieval (the ppm 10 → 20 widening) and would have been roughly right about the reordering part alone.
  Implied hidden in-library share 16.0% (0.149/0.9306), consistent with the 14–16% from sub-1011-1.
  Noise floor still unmeasured (idea_049): a repeated identical submission is the only way to size it.
- sub-1013-2 (exp_002 v5, the same config with the candidate cap removed): **0.149**, exactly sub-1013-1's score. Two things follow. The cap was never binding — no ±20 ppm same-adduct window holds more than 3,000 library spectra — so `cand_cap` is a dead knob at this window and the 0.149
  carries no cap artefact. And **the public LB is deterministic for identical predictions**, which retires idea_049's noise-floor submission: we do not need to spend a slot measuring a noise floor that is zero, and any LB delta we see from here is signal, not scoring variance.
- sub-1013-3 / sub-1013-4 (exp_002 v6, entropy at **ppm 30**, submitted twice): **0.149** and **0.149**.
  Against ppm 20's 0.149, widening the window bought nothing, and the C1 proxy is unchanged to four
  decimals (0.9306). The widening itself was real — cell 06 took 1065 s and 1201 s against 780 s at ppm 20,
  so more candidates were scored — so this is a genuine negative, not a config that failed to apply.
  **The Layer A window curve has flattened: settle at 20, do not probe 40** (closes idea_054). The two
  runs agreeing tells us nothing about ppm 30: `tier` only sets `cand_cap`, both `Better` and `Best` set it
  to `None`, so the two runs were byte-identical and one of the five daily slots was spent twice on the same
  file. `tier` is collapsed in v7 so that cannot recur. What the flattening promotes is idea_055: cell 04
  drops 119,514 library spectra (4.7%) by `train_ppm_quality=20`, the ones with the sloppiest precursor
  annotations — exactly the population a wider match window was meant to reach. A wider window cannot
  retrieve a spectrum that was never loaded, so the library filter, not the window, is the live constraint.
- sub-1014-1 (exp_002 v7, `train_ppm_quality=None` at ppm 20): **0.149** — the third submission at that
  score, and the one that settles what the number is. **0.149 is Layer A's ceiling, computed not guessed:**
  the C1 proxy is 0.9306, the implied hidden in-library share is 0.149 / 0.9306 = 16.01%, and a perfect
  Layer A (C1 = 1.000) at that share would score **0.1601**. So every Layer A knob left on the table is worth
  about +0.011 in total, against a public LB top of 0.484. Three identical scores is the ceiling being hit
  three different ways — removing the candidate cap, widening the window, and restoring the filtered library
  spectra — not a bug, a bad upload, or a scoring artefact. **Stop spending slots on Layer A.**
  Caveat on this row: the uploaded notebook carries no outputs, so the run's own cell numbers are unverified;
  the verdict rests on the LB score and on arithmetic that does not need them. The CV→LB rule this gives us
  is the useful one for every later layer: **LB contribution = (per-class CV) x (that class's hidden share)**,
  and the C1 share is pinned at ~16%, so C2/C3 carry ~84% of anything we can still win.
- (more after ~5 scored submissions) — note the average gap and direction
  (e.g., "LB runs ~0.03 below CV-all, stable" or "gap grows when C1 share is high").

## Final-two selection (decide in week 10, by CV robustness — NOT public LB)
- Candidate A: …
- Candidate B: …
- Rationale: …
| sub-1019-1 | 10-19 | Layer A + ranker, path A (fusion τ 0.7) | exp_028 | exp_028_fused-submission_pathA__20261019-0435.ipynb | casmi26-wheels; casmi26-exp004-keys; casmi26-ranker-a (versions not recorded) | –/–/–/– (ranker in-pool C2 0.533) | — (not written before submitting) | 0.148 | | | Fusion routed 400/400 to Layer A; ranker only filled slots 4+. No gain possible on the train pool |
| sub-1020-1 | 10-20 | Layer A + ranker, path B (fusion τ 0.7, leads 3/3) | exp_028 | exp_028_fused-submission_pathB__20261020-0219.ipynb | casmi26-wheels; casmi26-exp004-keys; casmi26-ranker-b (versions not recorded) | –/–/–/– (ranker report C2 0.526) | — (not written before submitting) | 0.237 | | | Fusion routed 400/400 to Layer A; ranker only filled slots 4, 6, 8… Same notebook as sub-1019-1 except external_data=True |
| sub-1020-2 | 10-20 | Layer A + ranker, path B, ranker first (τ 1.01, lead_ranker 1) | exp_028 | exp_028_fused-submission_pathB-rankerfirst__20261020.ipynb | casmi26-wheels; casmi26-exp004-keys; casmi26-ranker-b (versions not recorded) | –/–/–/– | — | 0.215 | | | Routed 400/400 to the ranker; −0.022 vs sub-1020-1 |
| sub-1020-3 | 10-20 | Layer A + ranker, path B, alternating from Layer A #1 (τ 0.0, leads 1/1) | exp_028 | (not archived) | casmi26-wheels; casmi26-exp004-keys; casmi26-ranker-b (versions not recorded) | –/–/–/– | — | 0.218 | | | −0.019 vs sub-1020-1; +0.003 vs ranker first |
| sub-1021-1 | 10-21 | Layer A + ranker + analog tail, path B (τ 0.7, leads 3/3, analog_mode='tail', analog_slots=5) | exp_028 | exp_028_fused-submission__20261021-0439.ipynb | casmi26-wheels; casmi26-matchms-wheels; casmi26-exp004-keys; casmi26-ranker-b | –/–/–/– (exp_032 honest analog 0.1028 vs ranker-b 0.1115) | ~+0.0005, at most +0.002 (tail-only change) | 0.236 | | | −0.001 vs sub-1020-1, the identical notebook with analog_mode='off'. Change confined to slots 21–25, placed for ~all 400 molecules. Magnitude as forecast; the sign says the analog list is worse in those slots than fuse's own tail, ≈4–13 molecules net. Analog channel retired from the tail; runtime 35.8 min → 0.74 h projected, never the risk |

| sub-1104-1 | 11-04 | Champion + exp_060 ranker_v2 learned order (LightGBM LambdaRank over ranker top 100 ∪ Layer A top 50 ∪ champion 25) | exp_061 | exp_061_evidence-ranker-submission_v2__20261104-1700.ipynb | casmi26-code (256726a); casmi26-wheels; casmi26-exp004-keys; casmi26-ranker-b; casmi26-evidence-ranker (versions: latest 2026-11-04) | exp_060 report +0.0026; NP not-in-library +0.0572 | 0.247 | 0.247 | | | +0.003 vs 0.244, < one molecule; 0/400 fallbacks, 22 min |

## Champion correction — 2026-10-28

J reports **0.244** from the executed exp028v4 source-prior notebook run2026-10-25. [Review](next72_20261025/results.md). This supersedes0.237 as the current best. The appended final cell publishes the prior arm; exact submission ID and dataset slug/version mapping remain unrecorded. Metadata version IDs20444841/20652793/20987674 do not establish the mapping by themselves. No per-class CV was run in that notebook.

exp053 is built but **not submitted**, so it has no submission tag or score. Its .27 subjective forecast is a planning hypothesis, not evidence of a gain over0.244.

## November 8 workflow — unscored

exp_072 v2 is the repaired CPU source/wheel preparation notebook. Its local/live metadata
checks are not a competition run or score. `PREPARED_NOT_READY_FOR_073` must not be
reported as a cleared or scored baseline; see the runbook and asset-review notes.

exp_073 reproduces the supplied public baseline; exp_079 tests the selected challenger combination. Both are built and unsubmitted. The source author reports 0.481; it is not our score. Record actual kernel/version, integer dataset pins, prediction and receipt at submission review. See docs/REPRODUCTION_TRANSFORMER_RUNBOOK.md.


## November 9 supplied baseline reproduction score

J reports **public LB 0.481** for exp_073 (`notebookdade458e72.ipynb`), now the reported best. The supplied executed notebook confirms code commit 4a46f5a and the v80 model attachment, but its outputs are SETUP_ONLY; the score comes from J's report of the separate Kaggle submission. Exact kernel version, submission receipt and full hidden-run diagnostics remain unrecorded. This is a reproduction of the attributed community baseline, not a new-model training result. Private score unknown.


## Baseline diagnostics exp_081–086 — built, unscored

The six diagnostics analyze visible competition-training cohorts with explicit upstream exposure. They create no competition submission and no new leaderboard score. exp_073's user-reported 0.481 remains the reproduced control; diagnostic MRR or source-retrieval bounds must not replace that score. See docs/BASELINE_DIAGNOSTICS_RUNBOOK.md.


## November 10 exp_079 v2 — built, unsubmitted

Offline two-T4 production inference is built with official identity reconciliation and separate visible smoke. Predicted LB **0.481** is a planning estimate; no score for079 exists. The earlier four-model report MRR0.811771 is C2-proxy development evidence, not validation of the production baseline/challenger blend. Retain073 reported0.481 as control; record actual package/code versions and receipt after submission.


## November11 exp_079 v2 — user-reported publicLB0.481

J reports0.481, matching073 at supplied precision; prediction0.481. Supplied exp-079-winning-offline-inference.ipynb shows visible SETUP_ONLY with successful four-model/two-T4 smoke, not scoring-rerun logs. Codev17/7575d1bb93a1; package704174structures; .75baseline/.25challenger, internal.25each. Exact kernel version, submission receipt and full hidden diagnostics pending. No demonstrated lift or proof of identical predictions. Retain073 control; no new submission tag invented.

079 follow-up: user supplied notebook version368243857 and49-file Output archive. Archive/logs confirmed visible SETUP_ONLY, not scoring rerun. RootCSV equals setup placeholder; hidden artifacts absent. Version-to-score submission receipt still unverified; reported0.481 unchanged.


## Post079 suite087–098 — built, unscored

Twelve new notebooks implement benchmark, baseline replay, union rescoring, evidence controls, attention/multispectrum training, compact and actual pretrained-Qwen ranking, frozen selection, refit and verified offline inference. No new leaderboard score;0.481 remains the reproduced control. Qwen weight provenance is pending; metadata registration is not clearance. See docs/POST079_EXPERIMENT_RUNBOOK.md.

## November13 edit pilot prepared, not submitted

Exp112 packages the evaluated exp101 judge/edit assets; exp113 adds an order-preserving leader-protected tail insertion to the reproduced baseline. Predicted LB0.481 is a planning reference. Integrated C1/C2/C3/all CV unavailable. No Kaggle run, submission receipt, tag, dataset-version claim or new LB exists. Create the actual submission row only after the successful version is submitted. See docs/EDIT_SUBMISSION_RUNBOOK.md.


## Full-repository submission-history check — 2026-11-13

Checked8workspace scoreboards,876notebook source copies (including archived/worktree copies),23historical scoreboard revisions across locally available Git refs, experiment/results records and current073runner. No recorded scored submission preserves the current baseline core43 main/PubChem ordering while bypassing Engine2 fusion/forward rescoring and subsequent overlays. This is a repository-evidence finding, not a claim of inspecting the live Kaggle account.

Closest earlier experiments:002library-only LB.127/.149;028ranker-first LB.215 versus its different library-leading blend.237 (still alternated candidates);073fullbaseline user-reported.481;079fullbaseline/challenger blend user-reported.481. Neither current.481 run tests core43-only. Earlier list is already model-ranked and PubChem-merged, not raw database order.088 is diagnostic, not scored.

Historical score recovered from commit46f6b55:053's.248 result was omitted from later scoreboard text; the earlier statement that053was never submitted is superseded by the recorded November4submission below. Restored as history, not a new submission or independently verified receipt.

| sub-1104-2 | 11-04 | Own 046-final + 050 forward evidence replacing ranker-b | exp_053 | exp_053_forward-comparison-submission_v3__20261104-1531.ipynb | casmi26-forward-comparison-v1 v1; casmi26-wheels v1 | NP C1/C2/C3 .685/.366/0 (dev proxy) | 0.27 | 0.248 | | | = exp_061 within noise from a different scorer; 0.58 h T4 |


## exp114 pre-fusion comparison prepared — 2026-11-13

Built exp_114_prefusion-submission.ipynb; not executed/submitted, no submission tag or score. It preserves core43 main/PubChem ranking before Engine2 fusion/later overlays, with official-key dedupe and append-only full25 completion. Fresh inference on actual current inputs in both visible/hidden modes. PredictedLB.481 is the control reference, not extrapolated from exposed088.947064. Code publication and full Kaggle run pending. Exact versions/receipt to be recorded on submission.


## exp114 pre-fusion scored result — reported 2026-11-14

| Sub tag | Date | Label | exp_id | Executed notebook | Kaggle datasets (pinned) | CV C1/C2/C3/all | Predicted LB | Public LB | Private LB | Final pick? | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| not supplied | reported11-14 | Preserve core43 order before fusion and later overlays | exp_114 v1 | exp114-hard-baseline-replay.ipynb | Declared original baseline set; codefc74ad95, integer version/slug-to-version mapping unconfirmed | unavailable/unavailable/unavailable/unavailable | 0.481 (control reference) | **0.376** | | No | J-reported score; -.105 vs073/079.481. Saved run400molecules, full25, prefixes preserved,2h29m03s. Hidden receipt/version and paired dataset parity unverified. See executed_experiments/exp_114/results.md. |

Calibration: the0.481 reference exceeded the observed0.376 by0.105; exposed088 core43 MRR0.947064 does not predict this scored performance. Keep0.481 as the control. This combined removal does not identify which later stage helps. No submission tag or exact receipt invented.


## exp115 selective leader analysis built — 2026-11-14

CPU cached-evidence experiment, not a submitted notebook. No new LB or forecast. Compares full baseline, always earlier leader and calibration-selected leader promotion on fixed final tails. Previously inspected088C2 cohort is development evidence; even a passing report stays undeployable pending fresh confirmation. See docs/LEADER_GATE_RUNBOOK.md.


## exp135 PUBLIC ARM reranker board read — reported 2026-11-21

| Sub tag | Date | Label | exp_id | Executed notebook | Kaggle datasets (pinned) | CV C1/C2/C3/all | Predicted LB | Public LB | Private LB | Final pick? | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| not supplied | reported 11-21 | PUBLIC ARM: exp_126 reranker (refit, tau 0.5) over baseline 25 ∪ pool 10 ppm window | exp_135 v1 | exp_135_public-reranker-submission (2-minute snapshot only; completed copy pending) | casmi26-code (21560f7); casmi26-union-reranker-public-v1; exp_113 v3 baseline set (datasetVersion ids 20444841, 21021253, 21057797, 21146315, 21147023, 21320784, 21343139, 21543924, 21884303, 21891944, 22517976, 22518756; slug mapping unconfirmed) | unavailable/unavailable/unavailable/unavailable | 0.470 (0.44–0.50) | **0.399** | | No | J-reported. PUBLIC ARM under J's 2026-11-20 waiver, board read only. −0.082 vs 0.481. Pre-registered read: public arm closed. See executed_experiments/exp_135/results.md. |

Calibration: predicted 0.470, got 0.399 (−0.071 vs prediction). exp_126's +0.0437 on exposed C2 reversed to −0.082 on the board, the second such reversal after exp_114. A gain measured on the exp_088 cohort with the pipeline's own neural features is not evidence for the hidden set.


## exp129 mined edits, leader open — reported 2026-11-21

| Sub tag | Date | Label | exp_id | Executed notebook | Kaggle datasets (pinned) | CV C1/C2/C3/all | Predicted LB | Public LB | Private LB | Final pick? | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| not supplied | reported 11-21 | exp_121 mined edits inserted into the reproduced 0.481 lists, exp_128 open rule (δ 2.0, λ 0) | exp_129 v1 | exp_129_mined-edits-submission (80-second snapshot only) | casmi26-code (21560f7); casmi26-edit-pilot-v1; casmi26-mined-edits-v1; exp_113 v3 baseline set (datasetVersion ids 20444841, 21021253, 21057797, 21146315, 21147023, 21320784, 21343139, 21543924, 21884303, 21891944, 22123236, 22479661, 22517976; slug mapping unconfirmed) | unavailable/unavailable/unavailable/unavailable | 0.487 (0.476–0.500) | **0.463** | | No | J-reported. −0.018 vs 0.481, below the predicted range. Leader open; canary passed. See executed_experiments/exp_129/results.md. |

Calibration: predicted 0.487, got 0.463 (−0.024 vs prediction). The slot-1 margin was chosen on the judge's own lists and did not carry over to the 0.481 lists. A saved version's Output tab is the visible run, so neither this nor exp_135's report can say what changed in the scored rerun.

## Exp_147 v2 Enveda taxonomy board read, reported November 29

| Sub tag | Date | Label | exp_id | Executed notebook | Kaggle datasets (pinned) | CV C1/C2/C3/all | Predicted LB | Public LB | Private LB | Final pick? | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Unrecorded | Reported 11-29 | Enveda taxonomy top-five rerank at lambda 0.02 | exp_147 v2 | exp-147.ipynb | casmi26-code f255b3f. DatasetVersion IDs 20444841, 21021253, 21057797, 21146315, 21147023, 21320784, 21343139, 21543924, 21884303, 21891944, 22123236, 22479661, 22632983, 22636442, 22852791, 23000402. Per-slug mapping unverified. | Unavailable | 0.485 (0.476-0.497) | **0.463** | | No | J-reported. Lost 0.018 versus 0.481. Visible run changed 18/400 lists and two leaders. Scored rerun changes and receipt unavailable. [Results](executed_experiments/exp_147/exp147_results.md) |

## Exp_163 and Exp_164, reported December 3

Both previews loaded casmi26-code at 4852f4c from datasetVersion 23386617. The inputs are competition 143318 and dataset versions 19518628, 19749666, 19915656, 20273470, 21021253, 21057797, 21146315, 21147023, 21177404, 21320784, 21343139, 21575357, 21853724, 21911692, 21936015, 21936246, 21948928, 22070820, 22161749, 22123236, 22479661 and 23386617.

| Sub tag | Date | Label | exp_id | Executed notebook | Kaggle datasets (pinned) | CV C1/C2/C3/all | Predicted LB | Public LB | Private LB | Final pick? | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Unrecorded | Reported 12-03 | Measured, catalogue and rank-two challengers on Apex | exp_163 v1 | exp-163-target-missing-structures-and-rank-two-c.ipynb | Versions above | Unavailable | 0.525 | **0.509** | | | J-reported. +0.007 against reported Apex 0.502. Preview 239.1 s. Scored decisions unavailable. |
| Unrecorded | Reported 12-03 | Family assignment plus top-five and mass-tie comparison | exp_164 v1 | exp-164.ipynb | Versions above | Unavailable | 0.535 | **0.509** | | | J-reported. Flat versus Exp_161. Preview 236.3 s. Scored decisions unavailable. |

## Exp_165 and Exp_166, reported December 4

| Sub tag | Date | Label | exp_id | Executed notebook | Kaggle datasets (pinned) | CV C1/C2/C3/all | Predicted LB | Public LB | Private LB | Final pick? | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Unrecorded | Reported 12-04 | Recover an existing leader from ranks 6–25 | exp_165 v1 | exp-165-recover-leaders-from-ranks-6-25.ipynb | Exp_164 inputs above with code version 23412992 | Unavailable | Unrecorded | **0.509** | | | Tied Exp_164 at displayed precision. Hidden rank changes unknown. |
| Unrecorded | Reported 12-04 | Catalogue before family assignment | exp_166 v1 | exp-166-run-the-catalogue-before-family-assignme.ipynb | Same as Exp_165 | Unavailable | Unrecorded | **0.509** | | | Tied Exp_164 at displayed precision. Hidden rank changes unknown. |

Both previews loaded fa82a48a and selected the intended variant. The final overlay ran only under the scoring-rerun flag. Both downloads report fast_commit_preflight and changed=None. The paired scorer permits the exact control to be written if all final metric keys agree. The previews and rounded scores do not identify the scored decisions.

## Exp_188 score report under the original Exp_178 Kaggle label

The downloaded notebook is named `exp-178-one-shot-spectrum-and-structure-search.ipynb`. Josh reported .278 and later referred to .269. The downloaded output archive records a successful 51.84-minute visible run with 400 molecules and seven checkpoints. It carries no submission ID or score. Leave the official score blank until a Kaggle submission version can be matched to the report.
