# exp_071 — scratch Qwen3 MS/MS-to-MACCS substructure ranking

**Author:** J · **Executed:** 2026-11-06 UTC · **Run:** `ckpts/exp_071/v1/20261106-0501` · **Archived notebook:** `exp_071_qwen3-ms2-substructure__20261106-0512.ipynb` · **Code:** `casmi26-code` v9 commit `22be9a59a5a12ba649fea79f7b378978a879d619`. **Environment:** Colab GPU, RDKit 2026.03.3, Transformers 4.57.3; all code cells 00–08 executed successfully. **Runtime:** 11.65 min end-to-end (5.7 min training), no Kaggle submission.

## Hypothesis and actual model

Train our own small `Qwen3ForSequenceClassification` architecture **from random initialization**, using quantized numerical MS/MS tokens and supervised RDKit MACCS-167 target bits, on CASMI26 competition spectra + eligible/deduplicated MassSpecGym observations + GLACIER-synthetic COCONUT spectra. Compare the same heldout candidate universe to exp_070 fingerprint models. This is **not pretrained Qwen**, neither downloaded official Qwen weights nor model tokenizer; no NIST or FRIGID used. Code implementation comes from pinned Transformers 4.57.3.

**Observed model:** 6,269,952 parameters, 3,000 steps × batch 32, weighted source mixture 60% base / 20% MassSpecGym / 20% GLACIER (approximate source draws **57,600 / 19,200 / 19,200**). Best fold-3 calibration MRR progressed 0.1317 (step 500), 0.1558 (1,000), 0.1735 (1,500), 0.1703 (2,000), 0.1740 (2,500), **0.17749** (3,000). Tokenizer uses **0.25 Da bins**, max 48 peaks, 16 intensity bins, separate adduct token and neutral-loss tokens. No generated structures or candidate pool expansion.

## Critical setup defect: declared Best experiment implicitly loaded Good upstream

**`CONFIG['tier']='Best'` did NOT guarantee Better/Best upstream data.** Cell 02 had `upstream_070_run=None` and automatically selected the latest **complete** exp_070 run. Cell 02 printed:

`/content/drive/MyDrive/casmi26/ckpts/exp_070/v1/20261106-0441`

That is the **exp_070 Good** run (60 steps/model, **100** GLACIER structures, **50** report molecules), not the exp_070 Better run `20261106-0455` (1,200 steps/model, **9,991** GLACIER, report **900**). The exp_071 run started around 05:01, before the exp_070 Better notebook's final archive at 05:06, consistent with the complete-run selector legitimately falling back to Good. This is a **comparative design/selection error**, not an execution exception.

Cell 04 confirmed `synthetic=100`, `train_base=164512` identities, `maccs_targets=164607`, `calibration=250`, `report=50`, `report_np=48`. With ~19,200 synthetic draws from 100 synthetic structure rows, the average is ~192 draws/structure under uniform sampling. Synthetic overexposure and domain mismatch likely limit transfer, but overfitting was **not independently measured**. The Best tier changed behavior while notebook `revision='v1'` was unchanged: separate v2/Changelog required to reproduce the modified experiment.

## Report: same-pool MRR@25 for the Good upstream cohort only

| Comparison arm | N (NP) | NP MRR@25 | Qwen minus control NP | Paired CI95 |
|---|---:|---:|---:|---|
| exp_070 Good CASMI26-only fingerprint | 48 | 0.100579 | +0.020732 | [−0.024427, +0.069630] |
| exp_070 Good both fingerprint | 48 | 0.108496 | +0.012815 | [−0.025222, +0.056489] |
| exp_071 Qwen scratch Best | 48 | **0.121311** | — | — |

All-report MRR: Qwen **0.116458** versus Good base **0.096556** (Δ+0.019902 CI [−0.022531,+0.067049]) and Good both **0.104156** (Δ+0.012302 CI [−0.024195,+0.054483]). All confidence intervals overlap zero. **+0.03 positive-CI gate FALSE**, printed status `INCONCLUSIVE_OR_NEGATIVE`.

The report includes exp_004 novelty **proxies**, not hidden competition classes: C1 40, C2 **6**, C3 **4**. NP reach 47/48 (97.92%), but cohort too small for a C2/C3 claim. Existing exp_070 Better **real-extra** arm—strongest measured augmentation in its 48-NP comparison—was **not even included** in Qwen's compared references. Even if Better had been selected, a fair assessment would compare it to that arm and to unchanged champion at the same candidate slate and population. Qwen trained for 3,000 steps while Good fingerprint controls trained for only 60; a direct superiority claim is invalid.

## Verdict / next decision

**SUPPORTED for architecture, data loading and GPU training; INVALID SETUP for any claimed Best-tier comparative result; statistically INCONCLUSIVE for accuracy.** No leaderboard improvement demonstrated, no commercial/pretrained Qwen approval implied.

Do **not** scale the present 0.25 Da / MACCS-167, 100-synthetic configuration. Any future exp_071 v2 must **pin** a completed upstream run explicitly, assert `synthetic>=9000` and `report>=900` for Better/Best, compare `report_real_extra.parquet` as well as base/both, and ideally use more precise m/z representations, richer target or pairwise candidate-ranking supervision, instrument/energy metadata, realistic hard negatives, multiple seeds and a robust NP holdout. Consider re-evaluating this existing checkpoint on the larger exp_070 Better report as a cheap diagnostic (still not a fair matched training comparison). Prioritize integrating existing exp_046/050 evidence into the shipped ranker before a Qwen scale-up.

**Provenance note:** Asset policy gate passed for COCONUT and MassSpecGym; official GLACIER upstream checkpoint's historical exact training exposure has not been fully audited. Drive archive paths above are printed by the executed notebook, not independently opened here.

---

# exp_071 v2 — corrected Better-tier source and matched exp_070 comparison

**Author:** J · **Executed:** 2026-11-06 UTC · **Code:** casmi26-code **v9** commit `22be9a59a5a12ba649fea79f7b378978a879d619` · **Notebook:** `exp_071_qwen3-ms2-substructure__20261106-0624.ipynb`, executed/uploaded with outputs. **Run:** `ckpts/exp_071/v2/20261106-0615`. **Duration:** 10.2 min end-to-end; GPU training 2.3 min. All code cells 00–08 ran successfully, numbered executions 1–9, no traceback; executed notebook and results archive reported successful.

## Fixed experimental setup: VERIFIED

`CONFIG['tier']='Better'`, `revision='v2'`, `upstream_070_run='20261106-0455'`; cell 02 checked upstream **Better**, **1,200** fingerprint-control training steps, **9,991** nonempty GLACIER-derived spectra, **900** heldout report molecules. Cell 04 independently counted all 9,991 selected synthetic training identities and 900 matching report identities; 13,366 eligible deduped MassSpecGym additional measured rows and 2,505,977 base spectra loaded. The three control parquets `report_base`, `report_real_extra`, `report_both` had identical report identities. Source hard-exclusions for exp_004 fold 4 heldout and fold 3 calibration were checked in the notebook.

**Model:** Own 6,269,952-parameter random-init Qwen3 MS/MS-token→MACCS167 multilabel classifier, **1,000 steps × batch 32**, 60% base, 20% MassSpecGym, 20% GLACIER sampling, 0.25 Da numerical bins, up to 48 peaks per spectrum. Best fold3 calibration MRR@25 **0.125067** at step 1000, up from **0.1050** (step250), **0.1094** (step500), **0.1155** (step750). That calibration trend suggests training may not have converged, but the heldout benefit is not established. Not official Qwen pretrained weights/tokenizer; no NIST/FRIGID.

## Local heldout metrics, same 900 identities and candidate pool

| Arm | MRR@25 all (n=900) | NP MRR@25 (n=48) |
|---|---:|---:|
| exp_070 Better base-only Morgan fingerprint | **0.015294** | **0.092150** |
| exp_070 Better +MassSpecGym fingerprint (best NP control) | **0.017364** | **0.113989** |
| exp_070 Better +real+GLACIER fingerprint | **0.016280** | **0.096962** |
| exp_071 v2 Qwen3 Better | **0.018933** | **0.101672** |

**Qwen minus best NP control (+MassSpecGym):** all queries **+0.001570**, paired CI95 **[−0.004261,+0.007675]**; NP **−0.012317**, CI95 **[−0.064845,+0.038719]**; reachable n119 **+0.011870**, CI95 [−0.033243,+0.058371]. All intervals include zero and the predefined **+0.03 NP winner gate is FALSE**. Qwen vs base NP **+0.009522** [−0.033027,+0.061608]; vs combined NP **+0.004709** [−0.040224,+0.056512]. No reliable gain.

**Evaluation limitations:** only **119/900 (13.22%)** correct structures reachable in this broad local pool; among NP **47/48** reachable. exp_004 novelty class **proxies** C1 n667, C2 n147, C3 n86 (not actual CASMI26 hidden labels); Qwen proxy MRR C1 **.021675**, C2 **.006706**, C3 **.018572**. Relative to MassSpecGym-only: C1 gain +.003316 [−.004271,+.011332], C2 **−.004274** [−.010649,+.000275], C3 **−.001984** [−.008633,+.003489]; these are not significant. FP control trained 1,200 steps while Qwen trained 1,000 steps and their chemical targets differ (Morgan2048 vs MACCS167), so "matched Better" means matched sources, cohorts and pool, not identical training duration/architecture.

## Verdict and next step

**SUPPORTED** for data selection, training, comparison and archiving; **INCONCLUSIVE_OR_NEGATIVE** for improved accuracy. The invalid upstream-Good defect of the earlier v1 run is **resolved in v2**. Do not ship Qwen on the basis of these results, do not extrapolate to the public 0.247 leaderboard, and do not repeat Good/Better under this v2 without a new version. Highest priority remains integrating the existing exp_046 and exp_050 candidate-level evidence into the validated Kaggle ranker. Any fresh Qwen v3 should preregister a direct same-formula ranking target, finer mass encoding, metadata conditioning, matched training budget and multiple seeds and justify against a real-only strong control. Upstream GLACIER checkpoint training-exposure caveat still applies.
