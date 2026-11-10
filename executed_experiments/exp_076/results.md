# exp_076 v2 — completed paired training

Author: J · Run: 2026-11-10 02:35 (folder timestamp; timezone not printed).

Notebook supplied: `C:/Users/Josh/Downloads/exp_076_qwen_compact_training_v2.ipynb` (preserved unchanged). Code: casmi26-code v16, commit `8380b91043ee6d5b9e3b0c0caa7a0b5471e89362`. All five code cells executed in order, without error; final verdict `TRAINED_EVALUATED`.

Hypothesis: A full-budget Qwen3 candidate ranker contributes useful ranking evidence compared with a matched bidirectional compact transformer.

Best tier: compact/Qwen, seeds 42/1337, 40,000 steps each, batch 96, float32, 96 peaks, full 10-ppm candidate windows and all query spectra. Preflight: 2,440,569 spectra, 273,833 identities, 704,174 pool structures; 1,000 calibration and 1,000 report queries. Each model encountered 219,066 distinct training identities.

| Model | Seed | Best calibration MRR@25 | Report MRR@25 | Report top-1 | Report recall@25 | Best step | Loop time |
|---|---:|---:|---:|---:|---:|---:|---:|
| compact | 42 | 0.770140 | 0.766871 | 66.3% | 95.7% | 23,000 | 27:44 |
| compact | 1337 | 0.770990 | 0.770542 | 66.3% | 96.0% | 30,000 | 27:40 |
| Qwen | 42 | 0.785555 | 0.798467 | 70.7% | 96.4% | 37,000 | 40:46 |
| Qwen | 1337 | 0.788995 | 0.793308 | 69.9% | 96.7% | 38,000 | 41:15 |

Sources: workflow cell 03 validation/progress outputs, plus J's subsequently supplied `C:/Users/Josh/Downloads/pair_results.json`. Every model has 1,000 report queries, all labeled C2 by the explicit in-pool proxy; overall equals proxy C2, while C1/C3 have n=0 and null metrics. Checkpoints were selected by calibration, not report. Mean calibration advantage: +0.016710. Mean report MRR compact 0.768707 versus Qwen 0.795888: +0.027181 (mean of two individual models, not an ensemble). Seed-matched report gains +0.031596/+0.022766 and net +44/+36 correct leaders. Aggregate JSON cannot establish paired confidence intervals, overlap or ensemble benefit.

All models miss the same count of 23 mass-window answers; there are no database-missing failures in this closed pool. Qwen42 has 707 correct leaders, 257 answers at ranks2–25, 13 below25, and 23 outside the window. Its loss relative to MRR1 decomposes into 0.023 window loss and 0.178533 ranking loss (0.165533 within ranks2–25, 0.013 below25); this describes only the development pool. Qwen1337 has 699/268/10/23 in those categories. Ranking is the largest measured remaining loss.

The pool deliberately includes held-out development structures; their spectra/identities are excluded from optimizer positives and negatives. This evaluates closed-universe ranking, not independent database reach or hidden-class performance. Qwen uses randomly initialized architecture, not pretrained LLM weights, and has 3,671,232 parameters versus compact 3,087,872 (~19% more); the result does not isolate architecture from capacity. The calibration-selected best single remains Qwen1337, although Qwen42 has the higher report MRR; do not switch seeds using report performance.

Colab A100 High-RAM is recorded in notebook metadata; CUDA true, RDKit 2026.03.3. Four loop bars total 2:17:25; initial cache/pool copies add 25:05. Full session wall time is unavailable; the header's provisional estimate was 4–12 hours. Qwen validation averages about 12.7 seconds versus compact 5.8 seconds per 1,000-query pass. RAM cache: unchanged float32, 3.56 GiB.

Permanent output: `/content/drive/MyDrive/casmi26/ckpts/exp_076/v2/20261110-0235`. Code writes `pair_results.json`, `metrics.json`, `queries.parquet`, and each model's best/resume checkpoints, scores, history and scope. Final logging completed; the supplied JSON matches all four best-step/training-count records, but remote Drive files and per-molecule scores were not independently opened. Inputs: existing `workflow/cache_v1`, `workflow/pool_v1`, `workflow/queries_v1.parquet` from completed 074. Eligibility: competition data plus registered COCONUT (CC0/CC BY 4.0; host-cleared, register verified 2026-10-17); no new external weights or data introduced. Attribution remains in the notebook and `docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md`.

Verdict: **SUPPORTED Qwen configuration advantage over compact on the report proxy; integration gain remains INCONCLUSIVE.** Both seeds improve report MRR and top-1. No improvement over the user-reported 0.481 baseline or blending benefit has been measured; preserve that control.

Next: run exp_075 on Colab CPU High-RAM with `pair_run='ckpts/exp_076/v2/20261110-0235'` for report-role failures/disagreements, then exp_077 calibration-only selection/report bootstrap. Retain the declared selection grid rather than tuning to these report scores. Do not rerun 074/076 or refit before selection.
