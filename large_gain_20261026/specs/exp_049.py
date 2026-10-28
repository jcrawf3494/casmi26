EXTRA_CONFIG = dict(
    exp_id='exp_049',slug='hard-negative-ranking',revision='v1',
    hn_mining_molecules=6000,hn_np_libraries=['riken','mona','msdial','gnps','massbank','masaryk','spectraverse'],
    hn_np_share=.8,hn_teacher_screen=128,hn_negatives=63,hn_same_formula_quota=16,
    hn_virtual_share=.25,hn_virtual_attempts=200,hn_virtual_products=2,
    hn_parent_seed_index=0,hn_batch_queries=2,hn_steps=4000,hn_lr=.00002,
    hn_weight_decay=.01,hn_dual_weight=.1,hn_grad_clip=1.,hn_bf16=True,
    hn_validate_every=1000,hn_checkpoint_minutes=10.,hn_timing_steps=50,hn_max_c1_regret=.005,
    hn_score_cache_queries=1024,hn_minimum_gain=.02)

HEADER = '''# exp_049 — Train on the candidates the models actually confuse

- **Author:** J · **Date:** 2026-10-26 · **Idea:** existing hard-negative/metric-aligned ranking ideas 063/093; extends local wildcard recovery rather than GitHub's separately numbered fingerprint experiment.
- **Hypothesis:** continuing from the same exp_046 best checkpoint with unique, teacher-mined wrong mass-window candidates and a same-formula quota improves early ranking more than matched random-negative continued training. The decision is whether difficult supervised slates justify scaling this scorer.
- **Inputs:** authenticated own wildcard v1 export, its original competition train/exp_004/COCONUT assets and immutable split. No new dataset or external checkpoint. NP identities and every non-training labelled identity are excluded from supervised positives AND candidate negatives.
- **Outputs:** resumable per-training-molecule mined records, paired random/hard fine-tunes, selected weights, calibration-frozen fusion, per-proxy MRR, paired controls and archive.
- **Runs on:** Colab A100 High-RAM recommended. Provisional full run: **A100 ~3–10 h · L4 ~8–24 h · T4 ~16–48 h · CPU infeasible for full training**. Mining/Drive and repeated inference validation can dominate; measured 50-update timing excludes them. These are unmeasured ranges, not promises.
- **Good:** 1,000 mined molecules and 500 steps/arm, a feasibility pilot only; cannot establish the full-data gain. **Better:** full default workload, L4 with `hn_batch_queries=1`. **Best/default:** 6,000 mined training molecules, 4,000 updates per arm, A100 batch 2, BF16 where supported. Profiles require explicit CONFIG edits and new output identity; hardware does not silently reduce data.
- **Eligibility:** competition-derived spectra/structures and own weights; registered COCONUT CC0/CC BY 4.0; RDKit BSD-3/PyTorch BSD-3. No NIST or unverified model assets.
- **Verdict:** _(fill after execution)_

## Why this is a larger move, and why 0.7 remains a stretch

The matched NP population contains 236/240 database answers, but wildcard v1's database-only C2 MRR was about 0.221. More nearby candidates cannot solve that ranking gap. This run changes the training examples to the model's actual hard mistakes. Same-formula isomers cannot be rejected just by mass or formula, and shared virtual negatives expose plausible generated decoys.

Both arms begin at exactly the same selected parent seed weights, see the same query sampling and number of unique candidates, and receive the same small virtual-negative quota. The intervention is **which database negatives** enter the slate. There is no repeated padding to pretend a three-decoy window contains 63 independent competitors. Variable-length cross-entropy counts each molecule equally. Cross-entropy already depends on the competing scores; this notebook does not claim it treats rank 2 and rank 25 identically.

Mining ranks a union of per-seed and ensemble embedding shortlists, then reserves up to 16 high-scoring same-formula negatives. It is deliberately bounded, so it is not a proof that the globally hardest negatives were found. Every mined record stores the natural window, scored count and retained count. The hard and random arms share cardinality; the hardest candidates may still differ across collision-energy views.

Calibration uses the actual fixed inference candidate lists for the original non-NP calibration molecules. Truth is never inserted or rescued into evaluation lists. The complete screened list is scored, rather than taking the first 256 mass-sorted rows. The starting checkpoint is selectable, so a harmful fine-tune can lose to zero additional training. New graph embeddings are not built here: fixed screening makes the comparison controlled but caps recovery at the inherited shortlist recall.

This is a ranking experiment, so deleted-C3 remains a zero-reach control except any permitted final padding. It cannot create a new scaffold and cannot establish 0.7 by itself. A useful result must improve paired retrieval MRR without buying it through C1 damage; a high training loss improvement alone is insufficient. Both arms share parent checkpoint bias, and the NP report has already informed this design: it is iterative development, not a fresh benchmark.

## A100 execution and interruption behavior

The parent remains frozen for mining. Fine-tuning uses BF16 autocast on a BF16-capable CUDA GPU, with FP32 losses and FP32 evaluation. `hn_bf16=False` gives a separate FP32 run if the runtime lacks operation support. No cuML estimator is present and no RAPIDS installation is needed. Optimizer, NumPy/PyTorch RNG and step state are saved every validation or ten minutes. Rerun the same notebook/config to reuse mined molecule JSONs and resume both arms; an interrupted update is replayed from its last checkpoint.
'''

SECTIONS = [
('code', '''# [cell 04] MINE — training identities only, unique wrong candidates, paired cardinalities
from casmi import hard_negative as hn
MINED = hn.mine(CTX, CONFIG, PROGRESS)
print('[cell 04 done]', len(MINED), 'usable training molecules; mined records persist on Drive')
'''),
('code', '''# [cell 05] CALIBRATION CANDIDATES — frozen input-only screening, no true-answer insertion
CALIBRATION = lg.cases(CTX, 'calibration', PROGRESS)
print('[cell 05 done]', {k:len(v['answers']) for k,v in CALIBRATION.items()})
'''),
('code', '''# [cell 06] MATCHED FINE-TUNES — random vs actual hard negatives, identical parent seed
TRAINED = hn.train(CTX, MINED, CALIBRATION, CONFIG, PROGRESS)
print('[cell 06 done] selected per-arm checkpoints loaded:', list(TRAINED))
'''),
('markdown', '''## Report after freezing training and calibration choices

The report compares each selected arm with the frozen parent baseline and reports hard-minus-random paired intervals. Inspect candidate-screen recall as well as MRR: a reranker cannot score the missing true structure. The retained-answer C1 control measures the cost of moving early slots. Do not select another checkpoint using the NP report. If both arms lose, retain the parent and revisit structure discrimination rather than extending the same training run.

A separately labelled oracle-formula diagnostic restricts already reached C2 answers to same-formula competitors, excludes singletons, and compares both trained arms with the capped harmonic random-order expectation. It reports per-group-size results; it never changes deployable predictions or inserts the answer into a slate.
'''),
('code', '''# [cell 07] REPORT — calibrated arm/fusion choices, matched candidate universe
REPORT_CASES = lg.cases(CTX, 'report', PROGRESS)
METRICS = hn.final_report(CTX, TRAINED, CALIBRATION, REPORT_CASES, CONFIG)
print('[cell 07 done]', METRICS['verdict'])
print('Calibration-selected arm:', METRICS['calibration_selected_arm'])
print('Hard minus random:', METRICS['hard_minus_random'])
''')]
