# exp_091 v1 — attention / multispectrum / negative controls

Author: J. Reviewed 2026-11-17.

**Hypothesis:** matched causal/bidirectional encoders and separate aggregation/negative ablations identify which training changes matter.

**Run:** `ckpts/exp_091/v1/20261117-0328`, Colab G4 GPU (header recommends A100), casmi code v29 / `72c3dff`, RDKit 2026.03.3. Best tier as configured: 6 arms × seeds 42/1337, 2,000 steps each, 64-candidate shortlist from union run `ckpts/exp_089/v1/20261115-2121`. Five cells executed in order (1–5), no errors, `TRAINED_EVALUATED`. Wall time about 1h40m (twelve training loops 3:47–12:24 each, 12:42 spectrum preload), against the header's 8–36 h A100 estimate. The executed notebook (10 MB) stays on Drive.

**Numbers** (best calibration MRR@25 over 20 checks, 128 calibration molecules, all C2 proxy; C1/C3 n=0; seed 42 / 1337):

| Arm | Best calibration MRR |
|---|---|
| qwen_causal_single_random | 0.1454 / 0.1403 |
| qwen_bidir_single_random | 0.1387 / 0.1381 |
| compact_single_random | 0.1340 / 0.1364 |
| compact_multi_random | 0.1364 / 0.1537 |
| compact_single_hard | 0.1358 / 0.1418 |
| compact_multi_hard | 0.1570 / 0.1435 |

Same 128 molecules and shortlist, from the 089 feature table: random order 0.084, four 076 models 0.601–0.684, public baseline 0.787. Report-set metrics are in `models.json` / `report_failures.parquet` on Drive and were not opened.

**Verdict: INCONCLUSIVE.** Every arm sits near random and far below 076. The contrasts are causal − bidirectional +0.004, multi − single spectrum +0.011 (4/4 matched pairs) and hard − random negatives +0.004 (3/4). Each is no larger than the 0.005–0.017 seed spread within an arm. The budget (2,000 steps × 4 molecules) is about 1/480 of 076's 40,000 × 96, so the run cannot say which change matters at a useful scale. Do not scale this suite as built. Only the multi-spectrum direction has a weak hint, and 076 already uses all spectra.

Side findings: the pandas `invalid value encountered in cast` warning appears only in the four hard-negative runs (about 7,500 each), from the hard-negative sampler, and is benign. Loss falls 0.50→0.30 while calibration MRR moves only about 0.11→0.14 (unverified reading: 8 sampled negatives are much easier than the real shortlist).

**Eligibility:** competition data, registered COCONUT, public-baseline candidates/ranks under J's v9 working assumption. The Qwen arms are random-init architecture; no pretrained weights were loaded.

**Next:** compare 094's pretrained arms at step 500 against these scratch-Qwen step-500 values (0.1454 / 0.1308). If 094 also lands near 0.15, stop the post079 training line and let 095 fall back to the baseline.
