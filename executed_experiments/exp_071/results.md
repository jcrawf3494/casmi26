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
