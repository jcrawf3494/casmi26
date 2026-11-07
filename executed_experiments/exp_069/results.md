# exp_069 — GLACIER synthetic COCONUT corpus

**Author:** J · **Executed:** 2026-11-06 UTC (2026-11-05 US Eastern) · **Tier:** Better · **Code:** `casmi26-code` v9, commit `22be9a59a5a12ba649fea79f7b378978a879d619`.

**Hypothesis:** The approved official MassSpecGym-trained GLACIER can export a complete, provenance-labelled, holdout-excluded COCONUT synthetic-MS/MS corpus with ≥95% nonempty rows for combined-data training. No ranking/MRR claim is tested.

**Measured:** 10,000 selected/query-blind structures; 100 × 100-structure chunks; 9,991 nonempty synthetic spectra; 9 empty/missing after full-chunk and isolated retries; nonempty fraction **0.9991** vs 0.95 gate; manifest verdict `CORPUS_READY`. Notebook total **83.08 min**, generation cell **52.7 min**, accumulated chunk-time **2,880s**. The last notebook cell confirms archive into `executed_experiments/exp_069/20261106-0247/`.

**Artifacts:** `ckpts/exp_069/v1/20261106-0247/metrics.json` and `synthetic_chunks/chunk_0000..0099/synthetic.parquet` (Drive paths reported by executed notebook; not independently opened in this review).

**Eligibility:** CASMI26 competition train/exp_004 holdout keys + registered COCONUT (CC0/CC-BY-4.0, host 743234) + host-approved official MassSpecGym-trained GLACIER checkpoint (744556). No FRIGID/NIST sources are invoked in the executed notebook. External GLACIER checkpoint's exact original training-identity exposure was not independently audited.

**Verdict: SUPPORTED for synthetic-corpus generation**, NOT a positive C2/C3 ranking result. Nine structures remain without generated peaks, explicitly retained as empty rows; exp_070 filters them. The original GitHub exp_069 cell 06 still has the strict 100/100 assertion and needs a separately versioned v2 notebook commit carrying the executed partial-recovery cell before an unattended rerun is reproducible.

**Next:** start exp_070 Good on this completed corpus and check the four-arm source/validation audit; progress to matched Better training and exp_071 only on validated exp_070 outputs.
