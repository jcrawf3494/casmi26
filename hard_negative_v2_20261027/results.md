# exp_049 v2 — completed hard-negative subset review, 2026-10-27

**Verdict: REJECTED for the predeclared large-gain scaling decision.** Real hard subsets did not improve C2 by >=0.02 over matched random subsets or the frozen final ensemble. Tuning selected the frozen arm; the confirmation status is `NO_TUNING_GAIN`, not a failed fresh confirmation trial of a selected trained arm. No further unchanged 049 run is recommended. This does not establish that every possible hard-mining objective or representation must fail.

## Run and integrity

- User executed file: `C:/Users/Josh/Downloads/exp_049_hard_negative_ranking_v2.ipynb`, SHA256 `6a8ff007cf1918e47d0c1be67d42c20e1fef3b7e87222047c215d743985ba9a6`. User file is unchanged.
- All 11 code cells have counts 1–11, every cell has output, no error outputs. Embedded 54-file source matches the authored revision exactly, stamp `a66e040c8e34`. All six seed/arm progress bars reached 2,000/2,000.
- Cell 02: A100-SXM4 80GB, CUDA13.0, PyTorch2.11.0+cu130, Python3.13.16, RDKit2026.03.3. BF16 training, FP32 evaluation, configured high matmul precision. Cell 10: 56.330 minutes, below provisional A1001.5–4h, successful results/notebook archive. Original 049 took41.9min; this revision took56.3min. No Kaggle submission-runtime claim.
- Run directory: `ckpts/exp_049/v2-subset-finals/bf7105993425ab7bcf95`. Archive: `executed_experiments/exp_049/bf7105993425ab7bcf95/exp_049_hard-negative-ranking-v2__20261027-2103.ipynb`. Archive filename uses notebook runtime time; user-facing review date is2026-10-27 America/New_York.

## Hypothesis and deciding results (cells 07–10)

Hypothesis: actual difficult subsets improve early C2 ranking over matched random subsets and no further training from the same completed final 046 weights, with common corrected independent-library fusion. Wide up-to63-negative training is a separately labelled slate-width control. Scaling target: paired C2 gain >=0.02.

Common policy frozen on tuning: independent20-ppm library, lead1, generation off. Tuning-selected arm: **frozen**. NP C1 n210, C2/C3 n240:

| Arm | C1 MRR | C2 MRR | C3 MRR | Equal-proxy mean |
|---|---:|---:|---:|---:|
| Frozen final ensemble, selected | 0.615088205 | 0.311451785 | 0 | 0.308846663 |
| Random subset fine-tune | 0.617396337 | 0.304392574 | 0 | 0.307262970 |
| Hard subset fine-tune | 0.614944036 | 0.303430869 | 0 | 0.306124968 |
| Wide random slate fine-tune | 0.618769016 | 0.312266617 | 0 | 0.310345211 |

- Hard-random C2 **-0.000961705**, CI95[-0.013787404,0.011387254]. Hard-frozen C2 **-0.008020916**, CI95[-0.026570893,0.009368144]. Both upper bounds are below+0.02; intervals crossing0 do not establish a negative effect. The required large gain is unsupported under this setup.
- Wide-frozen C2 +0.000814832, CI95[-0.017148909,0.018553317]; C1 +0.003680810, CI95[-0.008363984,0.017337512]. Descriptively highest NP mean, but not the tuning-selected model and no supported improvement. Do not switch to wide by report-set selection.
- All arms have C2 reach236/240=0.983333. Frozen C2 top1=43/240, hard41/240, random42/240, wide42/240. Reach is ample; none of the new training methods delivers the needed early ranking jump.
- Tuning C2: frozen0.173521205, random0.158253292, hard0.155158730, wide0.161209077. Confirmation C2: frozen0.196323, random0.196441, hard0.197658, wide0.219071 (printed rounded). Wide's confirmation point estimate is post-selection descriptive; it was not selected on tuning. No alternative is reselected on confirmation or NP.

## The intended intervention genuinely happened (cell 04)

- 6,000 requested training identities; **5,118 usable**, mining285.32s (~4.76min).
- Median subset size16. Hard/random identical-set frequency **0.0328253** (~3.3%), mean overlap fraction0.3370172, mean Jaccard0.2309722. Thus the original same-negatives dilution was substantially removed.
- Hard minus random teacher-score mean **+2.8496521 raw score units**. These are teacher units, not MRR or a standard-deviation effect; the comparison demonstrates teacher-defined difficulty, not necessarily better spectral supervision.
- Both final warm seeds used matched random/hard queries and cardinalities; wide deliberately has more competitors. Zero virtual negatives. Frozen warm-start controls are present.

## Secondary findings and limits

- **Isomer discrimination did not improve** (cell10, oracle-formula diagnostic n230, non-singletons already reached): frozen0.368767162, random-trained0.358743004, hard0.354079751, wide0.369076054, uniform order0.159816697. Hard-frozen -0.014687410 CI95[-0.036580711,0.005458651]; hard-random -0.004663252 CI95[-0.017090616,0.006206793]. This diagnostic is neither a deployed formula oracle nor proof that spectra, rather than spectrum-blind priors, explain all ranking skill.
- **Fusion remains an opportunity** (cell10): frozen ranker-only C2 0.351688295 versus fused0.311451785, while C1 rises from ranker-only0.330853799 to fused0.615088205. Wide raw C2 0.356143285 is only a small descriptive increase over frozen raw0.351688295, with no paired raw-ranker interval printed. Input-only calibrated fusion could help; selecting by true proxy class would be an oracle and is not permitted inference.
- **Transfer varies across seeds** (cell10): seed42 C2 frozen/random/hard/wide0.275162/0.298136/0.286894/0.287197; seed1337 0.285986/0.270675/0.270519/0.283564. The two-seed ensemble remains the operational comparison. Per-query interval metadata `seeds:1` describes one ensemble prediction row; it does not mean only one warm seed trained and does not capture training-seed uncertainty.
- Cell06 selects seed42 random/hard/wide step2000; seed1337 random/hard step500 and wide step1000. Later seed1337 updates lose tuning performance even while training loss tends to fall. This supports avoiding blindly longer training; it does not prove a unique overfitting mechanism or that seed42 could never benefit from any other schedule.
- **Calibration limitation:** the64 tuning C2 molecules have only32 reached answers (0.5 reach), compared with236/240 NP reach. Checkpoint/arm selection therefore still sees a different candidate-membership distribution from NP. The32 confirmation identities were reserved only within this revision; all96 calibration identities were used in earlier work. NP is already iterative development, not a fresh performance estimate.
- **Minor hygiene:** independent-library audits print twice because shared `lg.cases` already enriches and the revision wrapper enriches again. The second pass reads cached hits, and fusion is applied once. Pandas concat FutureWarnings are nonfatal. Neither warrants retraining or invalidates the measured comparisons.
- No new result-invalidating source, checkpoint-column, metric, held-out answer-insertion or training-control defect found in this review. This is bounded review evidence, not an exhaustive correctness proof. Original embedding pairs stay paired; final weights rerank fixed screened candidates. No new external asset was adopted.

## C3 audit (cells 05 and 09)

All96 calibration and240 NP deletion-C3 queries had **zero answer access in neural candidates, independent library, generated rows and padding**. Generation is disabled; all held-out answer identities are excluded from pool/reference access. `STRUCTURAL_ZERO_RANKING_ONLY` is correct: C3=0 is an expected reach ceiling, not a ranker-training failure. Keep this honest control; use051 to test candidate generation.

## Next actions / eligibility

1. Keep the frozen final046 ensemble with independent-library lead1 and generation off as the principal ranking baseline. Preserve all049 selected/final weights and scores for later complementary fusion checks, without promoting a model selected on NP.
2. Finish/review050 for new forward-spectrum evidence and051 for new candidate reach. Stop unchanged049 mining/step/learning-rate sweeps; there is no demonstrated large gain to scale and no established path to0.7.
3. Revisit training only with new evidence/representation or a better matched calibration design. Better calibrated fusion is separate input-only work requiring legitimate library-present/absent controls; the present tables do not establish its prospective gain.

Eligibility: original competition-derived pairs and own trained checkpoints; registered COCONUT CC0/CC BY4.0 (project register2026-10-17); RDKitBSD-3/PyTorchBSD-3. No NIST or new data/model/service. Local ledger updates only; no code retraining, new notebook, commit, push, upload, merge or submission.
