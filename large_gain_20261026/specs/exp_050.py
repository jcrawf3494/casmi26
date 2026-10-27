EXTRA_CONFIG = dict(
    exp_id='exp_050',slug='forward-fragment-evidence',revision='v1',
    forward_seed=50,forward_steps=6000,forward_batch_size=32,forward_batch_retries=5,
    forward_width=128,forward_layers=3,forward_lr=.0003,forward_weight_decay=.01,
    forward_grad_clip=1.,forward_bf16=True,forward_validate_every=1000,
    forward_checkpoint_minutes=10,forward_timing_steps=50,forward_score_batch=64,
    forward_max_fragments=96,forward_ring_pair_cap=32,forward_hydrogen_transfers=[-2,-1,0,1,2],
    forward_hydrogen_mass=1.00782503223,forward_proton_mass=1.007276466621,
    forward_mass_scale=1200.,forward_count_scale=30.,forward_mass_decimals=5,
    forward_memory_cache=4096,forward_fragment_ppm=10.,forward_fragment_da=.005,
    forward_density_floor=1e-12,forward_match_sigma=2.,forward_observed_peaks=96,
    forward_background_min_range=100.,forward_background_margin=10.,
    forward_ce_clip=150.,forward_ce_scale=100.,forward_np_share=.8,
    forward_np_libraries=['riken','mona','msdial','gnps','massbank','masaryk','spectraverse'],
    forward_adducts=['[M+H]+','[M-H]-','[M+Na]+','[M+K]+','[M+NH4]+','[M+Cl]-',
                    '[M+CH2O2-H]-','[M+C2H4O2-H]-','[M-H2O+H]+','[M-H2O-H]-','[M-2H2O+H]+','[M+2H]2+'],
    forward_mix_grid=[0.,.25,.5,.75,1.],forward_max_c1_regret=.005)

HEADER = '''# exp_050 — Forward fragmentation evidence: make a candidate explain the spectrum

- **Hypothesis:** a fresh candidate-graph → spectrum-intensity model supplies evidence that the existing inverse scorer misses, particularly when several same-formula structures remain plausible. A calibrated mixture should improve MRR on the same fixed candidate lists while preserving library-present performance.
- **Idea:** existing idea_062 / idea_095; independent forward-spectrum branch. **Author:** J. **Date:** 2026-10-26.
- **Runs on:** Colab, A100 + High-RAM recommended. All NP-example identities and calibration identities remain excluded from supervised spectra and candidates. The parent wildcard supplies frozen baselines and aligned graphs, not trained forward weights.
- **Inputs:** same competition train, exp_004 canonical keys/folds, registered COCONUT pool and completed exp_046 wildcard export used by the common setup. No new dataset or model is required. **Eligibility:** competition data and own derivatives; existing registered COCONUT; own randomly initialized graph model, RDKit BSD-3/PyTorch BSD-3. No NIST, third-party pretrained weight, synthetic external spectrum or external inference API.
- **Outputs:** resumable own forward weights, optimizer/RNG checkpoints, fragment caches, actual candidate-ranking calibration curves, frozen blend, per-proxy MRR/paired controls and report diagnostics. This notebook evaluates; it does not create a Kaggle submission.
- **Runtime estimate, unmeasured and CPU-sensitive:** A100 ~4–12 h; L4 ~8–24 h; T4 ~16–48 h; CPU-only unsuitable for full training. Fragment enumeration and repeated full-slate validation may dominate. Fifty updates print a training-only projection; checkpointing protects longer sessions.
- **Good:** T4, same full data/model/steps with batch 8 and FP32; slower. **Better:** L4, batch 16; same scientific fidelity. **Best/default:** A100, batch 32, automatic BF16 training when supported; inference stays FP32. Change CONFIG explicitly; the tier label does not silently shrink the experiment.
- **Verdict:** _(fill from execution; no gain has been measured yet)_

## Why this is worth a separate attempt

COCONUT contained 236/240 NP-example answers, yet wildcard database-only C2 MRR was about 0.221. The opportunity is to order reachable structures better. The existing attention scorer can correlate a graph with peaks; here the candidate must allocate probability to the masses actually observed under each spectrum's collision energy/adduct. This is another source of evidence, not merely another random seed of the same network.

The model is an own small GNN trained **from scratch on competition pairs**. It enumerates full molecules, non-ring single-bond cleavage fragments and a bounded sample of two-bond ring-opening cuts. Neutral fragment masses are expanded with a small hydrogen-transfer family and observed-adduct/proton hypotheses. A graph-, fragment-composition-, collision-energy- and adduct-conditioned head predicts an intensity distribution. It is a deliberately limited pilot, not a reproduction of ICEBERG or GLACIER.

Every retained observed peak contributes an intensity-weighted Gaussian mass likelihood. A learned background component spreads probability uniformly over the query's mass range, so unexplained observed peaks are penalized rather than discarded. Background-heavy predictions can still rank poorly; the actual ranking evaluation will reveal that. The 96 most intense peaks are retained explicitly, so weak diagnostic peaks may be lost. Bond-cleavage fragments are **weak candidate-derived hypotheses**; there are no supplied experimental atom/peak fragment labels.

## A demanding decision tied to 0.7

The target remains 0.7 MRR@25. This notebook can improve class-2 ranking but creates no new identities: it cannot solve class 3 alone. Under the unverified 16/45/39 scenario, even perfect retrieval cannot exceed 0.61 with C3 zero. A useful forward scorer would also give the generator a better search objective later; this run does not implement that later search.

Checkpoint selection uses actual C2 candidate ranking on the frozen non-NP calibration molecules, including answers lost during screening as zero. It does not select on training NLL or attractive spectrum reconstructions. Final calibration mixes forward and frozen inverse evidence with an explicit **zero-forward** option, compares ranker/production-style library fusion, and rejects C1 loss beyond the configured tolerance. Report the standalone forward arm even if calibration turns the mixture off.

The 240 NP examples have already informed development. The final report is iterative development, not a newly untouched holdout. A positive paired result supports a larger forward-model effort; it does not forecast a leaderboard jump. If grammar coverage is low, broaden the physical vocabulary before increasing the neural width. If coverage is reasonable but MRR is flat, the intensity model is not adding useful discrimination. If a mixture weight of zero wins, keep that result rather than forcing deployment.

## Research context and restrictions

[GLACIER](https://arxiv.org/abs/2606.29161) and [ICEBERG](https://pmc.ncbi.nlm.nih.gov/articles/PMC12154671/) motivate learning candidate-specific fragmentation evidence. They do not provide this implementation or its weights. The [ms-pred repository](https://github.com/coleygroup/ms-pred) currently advertises NIST-trained checkpoints; those are excluded. No code, weights, predicted-spectra atlas or training data are downloaded from those projects.
'''

SECTIONS = [
('code', '''# [cell 04] FIXED CALIBRATION SLATES — no answer injection, real cost-side controls
from casmi import forward_spectrum as fs
CAL_CASES = lg.cases(CTX, 'calibration', PROGRESS)
print('[cell 04 done]', {name:len(case['answers']) for name,case in CAL_CASES.items()})
print('Every model checkpoint is selected through the actual C2 candidate-ranking path.')
'''),
('code', '''# [cell 05] TRAIN FORWARD MODEL — fresh weights; resumable optimizer and RNG state
FORWARD_MODEL = fs.train(CTX, CAL_CASES, PROGRESS)
print('[cell 05 done] loaded best own forward checkpoint; all training used permitted identities only.')
'''),
('code', '''# [cell 06] FREEZE MIXTURE — zero forward weight remains a valid choice
FORWARD_POLICY, FORWARD_GRID = fs.select(CTX, FORWARD_MODEL, CAL_CASES, PROGRESS)
print('[cell 06 done] frozen forward/inverse policy', FORWARD_POLICY)
print('Selected on calibration ranking, not on NP results or reconstruction loss.')
'''),
('markdown', '''## Report after the policy is frozen

Read C1 cost, C2 paired gain, and the standalone forward result together. C3 retrieval remains zero by design except a separately reported padding artifact; no generated answer is inserted. When this model is later used to score generated candidates, its behavior on those structures needs separate measurement. Candidate reach is fixed in this experiment; better ranking cannot recover an answer outside the screened slate.
'''),
('code', '''# [cell 07] NP DEVELOPMENT REPORT — standalone forward, selected blend, matched frozen controls
NP_CASES = lg.cases(CTX, 'report', PROGRESS)
METRICS = fs.run_report(CTX, FORWARD_MODEL, NP_CASES, FORWARD_POLICY)
print('[cell 07 done] selected forward weight', FORWARD_POLICY['forward_weight'])
print('Standalone forward metrics:', METRICS['forward_standalone'])
print('Review paired MRR and candidate reach before any larger training or offline deployment.')
''')]
