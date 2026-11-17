# exp_094 v1 — pretrained Qwen3-0.6B candidate ranking

Author: J. Reviewed 2026-11-17.

**Hypothesis:** pretrained Qwen with numerical spectral prefix tokens and LoRA may resolve candidate ambiguities better than a frozen pretrained control and the compact cross encoder.

**Run:** `ckpts/exp_094/v1/20261117-0526`, Colab G4 GPU, casmi code v29 / `72c3dff`, RDKit 2026.03.3. Best tier as configured: frozen and LoRA arms × seeds 42/1337, 2,000 steps, hard negatives, all spectra, 64-candidate shortlist from the 089 union run, assets from exp_093 run `20261117-0402`. The workflow cell finished `TRAINED_EVALUATED` and wrote the completion pointer that exp_095 reads. Cell 04 (LOG & PERSIST) shows no output and a trailing `runtime.unassign()` cell was added, so the run folder's `metrics.json` / `results.md` may be missing; nothing downstream needs them. Execution counts were not saved. Wall time about 3 h (13:36 preload, four training loops of 35–39 min, about 11 min scoring), against the header's 6–24 h A100 estimate. The executed notebook (7 MB) stays on Drive.

**Numbers** (best calibration MRR@25 over 20 checks, 128 calibration molecules, all C2 proxy; C1/C3 n=0; seed 42 / 1337):

| Arm | at step 500 | best |
|---|---|---|
| pretrained frozen | 0.1181 / 0.1534 | 0.1394 / 0.1614 |
| pretrained LoRA | 0.1383 / 0.1885 | 0.1475 / 0.1892 |
| exp_091 compact multi-spectrum hard (same negatives/aggregation) | 0.1373 / 0.1223 | 0.1570 / 0.1435 |
| exp_091 scratch Qwen causal | 0.1454 / 0.1308 | 0.1454 / 0.1403 |
| exp_092 compact cross | — | 0.1377 / 0.1351 |

Same 128 molecules and shortlist: random order 0.084, 076 models 0.601–0.684, public baseline 0.787. Report-set metrics are in `models.json` / `report_failures.parquet` on Drive and were not opened.

**Verdict: INCONCLUSIVE on the hypothesis; the line is rejected for production.** LoRA beats the frozen control in both seeds (+0.008, +0.028) and beats 092's compact cross in both. But seed 1337 drives the gap, and seed 42 LoRA is below 091's best compact arm. All four models sit 0.45+ below the 076 models on the same shortlist. Pretraining did not produce fast learning at this budget.

**Eligibility:** competition data, registered COCONUT, public-baseline candidates under J's v9 working assumption, Qwen3-0.6B (Apache-2.0) cleared by J 2026-11-16 (PROJECT_STATE §7).

**Next:** stop the post079 training line (091/092/094 style runs). Run exp_090 and exp_095 on CPU to close it formally. If 095 falls back to the baseline, skip 096/097, which would only rebuild the 0.481 submission.
