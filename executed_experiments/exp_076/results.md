# exp_076 v2 — completed paired training

Author: J · Run: 2026-11-10 02:35 (folder timestamp; timezone not printed).

Notebook supplied: `C:/Users/Josh/Downloads/exp_076_qwen_compact_training_v2.ipynb` (preserved unchanged). Code: casmi26-code v16, commit `8380b91043ee6d5b9e3b0c0caa7a0b5471e89362`. All five code cells executed in order, without error; final verdict `TRAINED_EVALUATED`.

Hypothesis: A full-budget Qwen3 candidate ranker contributes useful ranking evidence compared with a matched bidirectional compact transformer.

Best tier: compact/Qwen, seeds 42/1337, 40,000 steps each, batch 96, float32, 96 peaks, full 10-ppm candidate windows and all query spectra. Preflight: 2,440,569 spectra, 273,833 identities, 704,174 pool structures; 1,000 calibration and 1,000 report queries. Each model encountered 219,066 distinct training identities.

| Model | Seed | Best calibration MRR@25 | Best step | Completed training-loop time |
|---|---:|---:|---:|---:|
| compact | 42 | 0.770140 | 23,000 | 27:44 |
| compact | 1337 | 0.770990 | 30,000 | 27:40 |
| Qwen | 42 | 0.785555 | 37,000 | 40:46 |
| Qwen | 1337 | 0.788995 | 38,000 | 41:15 |

Source: workflow cell 03 validation lines and completed progress widgets. Mean best-calibration advantage: Qwen +0.016710. These are checkpoint-selection scores, not report-set estimates. Report overall/C1/C2/C3 MRR were not printed; C1/C3 are unrepresented by this in-pool ranking proxy, and no class metric or hidden LB score is invented. The pool deliberately includes held-out development structures; their spectra/identities are excluded from optimizer positives and negatives. This evaluates closed-universe ranking, not independent database reach or hidden-class performance. Qwen uses randomly initialized architecture, not pretrained LLM weights.

Colab A100 High-RAM is recorded in notebook metadata; CUDA true, RDKit 2026.03.3. Four loop bars total 2:17:25; initial cache/pool copies add 25:05. Full session wall time is unavailable; the header's provisional estimate was 4–12 hours. Qwen validation averages about 12.7 seconds versus compact 5.8 seconds per 1,000-query pass. RAM cache: unchanged float32, 3.56 GiB.

Permanent output: `/content/drive/MyDrive/casmi26/ckpts/exp_076/v2/20261110-0235`. Code writes `pair_results.json`, `metrics.json`, `queries.parquet`, and each model's best/resume checkpoints, scores, history and scope. Final logging completed; Drive files were not independently opened. Inputs: existing `workflow/cache_v1`, `workflow/pool_v1`, `workflow/queries_v1.parquet` from completed 074. Eligibility: competition data plus registered COCONUT (CC0/CC BY 4.0; host-cleared, register verified 2026-10-17); no new external weights or data introduced. Attribution remains in the notebook and `docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md`.

Verdict: **SUPPORTED execution; INCONCLUSIVE useful additional ranking evidence.** Qwen leads both calibration comparisons, but report metrics/complementarity are not visible. Keep the user-reported 0.481 baseline unchanged.

Next: run exp_075 on Colab CPU High-RAM with `pair_run='ckpts/exp_076/v2/20261110-0235'`; inspect report-role failures and `pair_results.json`, then exp_077 calibration-only selection/report bootstrap. Do not rerun 074/076 or refit before selection.
