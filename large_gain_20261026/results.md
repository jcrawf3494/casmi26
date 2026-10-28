# exp_049 — completed hard-negative ranking review, 2026-10-27

Verdict: REJECTED for scaling this implementation to a >=0.02 paired C2 gain under the recorded evaluation; hard-vs-random C2 +0.002951, CI95 [-0.010950, 0.016831]. General hard-negative mining remains unresolved because many training slates contain identical negative identities in both arms. Corrected fusion evaluation remains required before deployment decisions.

## Execution and provenance
- Reviewed `C:/Users/Josh/Downloads/exp_049_hard_negative_ranking.ipynb` without modifying it. SHA256 `cdb9239fe38421119b2995a5e9a4e4d04ddd364b22964ff5c6a35a5827cdcbc0`.
- All nine code cells have increasing execution counts 1–9 and outputs; no error outputs. Embedded 49-file source matches the authored bundle exactly, stamp `8f6128791aec`. Cell 02 reports A100-SXM4 80GB, PyTorch 2.11.0+cu130, RDKit 2026.03.3, Python 3.13.16. Both arms used BF16 training and FP32 evaluation. The pandas concat FutureWarning is nonfatal.
- Cell 08 reports 41.857 minutes, below the provisional 3–10 h estimate; successful Drive results/notebook archival. Original output `ckpts/exp_049/v1/1079b2d57e211131ed56`. This is local wildcard 049, not a Kaggle submission; no hidden score.

## Deciding numbers (cells 07–08)

| Evaluation arm | C1 MRR | C2 MRR | C3 MRR | Equal-proxy mean |
|---|---:|---:|---:|---:|
| Frozen packaged ensemble | 0.619088613 | 0.262339624 | 0 | 0.293809412 |
| Random-negative fine-tune | 0.629391560 | 0.247795491 | 0 | 0.292395684 |
| Hard-negative fine-tune | 0.623002926 | 0.250746313 | 0 | 0.291249746 |

- C1 n=210, C2/C3 n=240. Hard-vs-frozen C2 -0.011593310, CI95 [-0.039293331, 0.014890534], or -4.42% relative point estimate; regression is not established by the interval. Hard-vs-random C2 +0.002950822, CI95 [-0.010949526, 0.016831226]; below the predeclared +0.02 scaling target. Hard-vs-random C1 -0.006388634, CI95 [-0.015931227, 0.001601967].
- C2 top-1: frozen 34/240, random 30/240, hard 30/240. C2 candidate reach 236/240 (0.983333); hard top-25 181/240 vs frozen 184/240. Ranking, rather than missing candidates, remains the main observed bottleneck. C3 had zero candidate reach intentionally; this experiment does not test generation.
- Same-formula non-singleton diagnostic n=230: hard MRR@25 0.305969851, random-trained 0.310889901, uniform-random order 0.159816697. Hard minus random-trained -0.004920050, CI95 [-0.019794487, 0.011041251]. Hard minus uniform random +0.146153154, CI95 [0.111012828, 0.182810245]. This is oracle-formula conditioning within already reached answers, not a deployable score, spectrum-blind prior control, or evidence that fine-tuning improved over the parent.

## Setup validity and secondary findings
- Cell 04: 6,000 requested training identities, 5,274 usable; median unique negatives 35, 113,504 same-formula negatives and 2,725 virtual negatives. Source checks exclude non-training labelled identities from supervised positives and negative mining; held-out inference never inserts the answer. Cell 03 authenticates the original parent and frozen split. No additional result-invalidating training or metric defect found in this review.
- WARNING — diluted intervention: the mining code retains `min(63, eligible negatives)` in each arm and shares virtual negatives. For windows with <=63 eligible negatives, the hard/random identity sets are identical, differing only in order. The median total-negative count of 35 implies at least half the 5,274 training slates have this property. Exact overlap and which subset drove the effect require saved mined records; no measured overlap fraction is claimed beyond that bound. Reject scaling this configuration, not hard-negative mining generally.
- WARNING — inherited evaluation: both reported policies use the old clipped-library/legacy-confidence production fusion, not the independent 20-ppm list. Training weights remain usable. Identical fusion on both arms does not remove its interaction with neural ordering; do not infer corrected-fusion effect sizes without rescoring. Frozen baseline is the two-seed ensemble; each fine-tune starts from packaged seed 42, so the hard/random comparison is better matched than either single-model-vs-ensemble comparison.
- Cell 06: random selected step 2,000 (calibration ranker C2 0.2078), hard selected step 1,000 (0.2102); both completed 4,000 updates. Hard step 4,000 falls to 0.1815. This does not support blindly adding steps; it does not prove overfitting as the unique cause. Fresh scorer caches are created after parameter updates. Final trained checkpoints remain in `finetune_random/resume.pt` and `finetune_hard/resume.pt`; selected weights are also saved.
- Single training seed, 96 calibration identities; NP examples have already informed development. No fresh confirmation set, no training-seed uncertainty captured by query-bootstrap intervals. C1 guards apply on calibration, not a guarantee about report or hidden performance.
- Eligibility: own weights, competition-derived data and already registered COCONUT; no new external asset or NIST use. No submission, upload, commit or push performed by this review.

## Next actions
1. Continue exp_050; keep exp_051 as the distinct candidate-reach branch. Preserve all 049 weights, histories, mined records and caches.
2. If checking for remaining value in 049, rescore saved checkpoints with corrected independent-library fusion and ranker-only controls; no retraining required. Do not rerun the full 046 finishing job merely to do this.
3. Revisit hard-negative training only with an actual subset-selection contrast in small windows, measured hard/random overlap and teacher-score separation, a matched full-slate control, and a final-weight warm-start comparison. Record the changed experiment identity; do not overwrite this run. More identical-negative training is not a supported route to 0.7.
