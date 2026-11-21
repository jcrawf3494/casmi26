"""Author exp_136–144, the 2026-11-21 aggressive ideas J asked to have built in one PR.

Class 3 to slot 1: exp_136 (decision checks, Colab CPU) and exp_137 (router board read, Kaggle).
Leader margin: exp_138 (margin ladder, Kaggle). List post-processing: exp_139 (audit, Colab CPU)
and exp_140 (hedge / distinct / variant bagging arms, Kaggle). FRIGID as its authors run it:
exp_141 (Colab A100) with exp_142's own delta fingerprint (Colab GPU). Class 2 order: exp_143
(duel model, Colab CPU) and exp_144 (duel board read, Kaggle).
Notebooks stay thin: each calls one function in src/casmi.
Run: python tools/build_aggressive_notebooks.py
"""
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from build_qwen_check_notebooks import build, colab_setup, TORCH_SETUP, BASELINE_ATTACH  # noqa: E402
from build_frigid_fast_notebooks import FRIGID, EXP104_RUN  # noqa: E402

DATE = '2026-11-21'
COMMON = dict(revision='v1', seed=42, tier='Best', resume_run=None, external_data=True, cpu_threads=2)
CPU_PINS = ['rdkit==2026.03.3', 'tqdm==4.67.1', 'nbformat==5.10.4']
GPU_PINS = ['rdkit==2026.03.3', 'tqdm==4.67.1', 'psutil']
EXP121_RUN = 'ckpts/exp_121/v1/20261118-2121'
JUDGE_DEFAULTS = dict(candidate_ppm=10.0, baseline_keep=200, relative_band_da=150.0)
# Assumed share of non-class-3 hidden molecules with the truth at each 0.481 rank (implied non-C3 MRR
# about 0.79 = 0.481 / 0.61). exp_125's cut probes replace this assumption with measured shares.
NON_C3_SHARES = {1: 0.74, 2: 0.06, 3: 0.03, 4: 0.02, 5: 0.015, 7: 0.02, 15: 0.02}
KAGGLE = dict(external_assets=['public_baseline', 'coconut'], package_dataset='casmi26-edit-pilot-v1', device='cuda:0',
              pool_batch=16384, workers=4, maximum_seconds=28800, reserve_seconds=1800, baseline_mode='reproduce',
              force_full_visible=True)
CREDIT_BASELINE = ('all original baseline notices and docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md are preserved. '
                   'The judge, the mined library and this wiring are J\'s work.')

CFG_136 = dict(exp_id='exp_136', runs_on='colab', **COMMON, external_assets=['coconut'], benchmark_run=None, judge_run=None,
               mined_edits_run=EXP121_RUN, frigid_run=None, frigid_adapted_run=EXP104_RUN, hidden_molecules=400, hidden_c3_rate=0.39,
               flag_counts=[20, 50, 100], non_c3_rank_shares=NON_C3_SHARES, l2_grid=[0.01, 0.1, 1.0, 10.0], folds=5,
               bootstrap_draws=2000, relative_depth=10, relative_tanimoto_bar=0.5, judge_defaults=JUDGE_DEFAULTS,
               publish=True, package_dataset='casmi26-router-gate-v1')
ATTACH_137 = ['casmi26-code', 'casmi26-edit-pilot-v1', 'casmi26-mined-edits-v1', 'casmi26-router-gate-v1'] + BASELINE_ATTACH
CFG_137 = dict(exp_id='exp_137', runs_on='kaggle', **COMMON, **KAGGLE, mined_dataset='casmi26-mined-edits-v1',
               gate_dataset='casmi26-router-gate-v1', flags=50, slot=2, min_promoted_fraction=0.8, predicted_lb=0.483)
ATTACH_138 = ['casmi26-code', 'casmi26-edit-pilot-v1', 'casmi26-mined-edits-v1'] + BASELINE_ATTACH
CFG_138 = dict(exp_id='exp_138', runs_on='kaggle', **COMMON, **KAGGLE, mined_dataset='casmi26-mined-edits-v1',
               protect_leader=False, delta_override=4.0, lambda_override=None, min_proposed_fraction=0.5,
               min_changed_fraction=0.05, predicted_lb=0.474)
CFG_139 = dict(exp_id='exp_139', runs_on='colab', **COMMON, external_assets=['coconut'], benchmark_run=None, judge_run=None,
               train_path=None, label_sample=0, idempotence_sample=20000, workers=8, hedge_depth=5, hedge_per_candidate=2,
               submission_files=[], hidden_molecules=400, hedge_min_molecules=2)
ATTACH_140 = ['casmi26-code', 'casmi26-edit-pilot-v1'] + BASELINE_ATTACH
CFG_140 = dict(exp_id='exp_140', runs_on='kaggle', **COMMON, **KAGGLE, arm='hedge', host_ruling=None, hedge_depth=5,
               hedge_per_candidate=2, variants=['V1', 'V2', 'CUSTOM'], min_variants=2, rrf_offset=60, final_weight=2.0,
               predicted_lb=0.482)
ARMS_141 = {
    'base': dict(),
    'token': dict(token_model=True),
    'per_spectrum': dict(token_model=True, fp_mode='per_spectrum'),
    'fp_max': dict(token_model=True, fp_mode='max'),
    'blend25': dict(token_model=True, fp_blend=0.25),
    'blend50': dict(token_model=True, fp_blend=0.5),
    'delta_fp': dict(token_model=True, fp_override=True),
    'canopus': dict(token_model=True, encoder='canopus'),
    'refine': dict(token_model=True, refine=True),
    'refine_seeded': dict(token_model=True, refine=True, seeds='relatives_mined'),
    'refine_seeded_blend': dict(token_model=True, refine=True, seeds='relatives_mined', fp_blend=0.25),
}
TIERS_141 = {'Good': ['base', 'token', 'blend25', 'per_spectrum'],
             'Better': ['base', 'token', 'blend25', 'blend50', 'per_spectrum', 'fp_max', 'delta_fp'],
             'Best': list(ARMS_141)}
CFG_141 = dict(exp_id='exp_141', runs_on='colab', **{**COMMON, 'tier': 'Good'}, external_assets=['coconut', 'frigid', 'mist_encoders'],
               benchmark_run=None, judge_run=None, frigid_adapted_run=EXP104_RUN, mined_edits_run=EXP121_RUN, delta_fp_run=None,
               **{**FRIGID, 'hypotheses': 1}, arms=ARMS_141, tier_arms=TIERS_141, reference_arm='base', gate_share=0.5,
               molecules_limit=None, l2_grid=[0.01, 0.1, 1.0, 10.0], folds=5, thresholds=[0.5, 0.6, 0.7, 0.8, 0.9], slots=[1, 2],
               bootstrap_draws=2000, hidden_molecules=400, t4_slowdown=2.5, budget_seconds=14400,
               token_pool_sample=200000, token_validation_fraction=0.1, token_tree_depth=4, token_estimators=600,
               token_learning_rate=0.03, token_early_stopping=50, sigma_lambda=3.0,
               canopus_cleared=False, canopus_checkpoint_url='https://zenodo.org/records/23303289/files/mist_canopus_aug.ckpt',
               iceberg_cleared=False, ms_pred_commit='e446eebb0f83e53ede016c62522ac2dd371801de',
               ms_pred_archive_url='https://github.com/coleygroup/ms-pred/archive/e446eebb0f83e53ede016c62522ac2dd371801de.tar.gz',
               ms_pred_patch='ms-pred-e446eeb-instrument-profile.patch', instrument_profile='msg',
               iceberg_gen_name='iceberg_msg_model1.ckpt', iceberg_inten_name='iceberg_msg_model2.ckpt',
               ice_torch=['torch==2.4.1', 'torchvision==0.19.1', 'torchaudio==2.4.1'], ice_torch_index='https://download.pytorch.org/whl/cu121',
               ice_pyg=['torch-scatter', 'torch-sparse', 'torch-cluster'], ice_pyg_index='https://data.pyg.org/whl/torch-2.4.0+cu121.html',
               ice_dgl='dgl==2.4.0', ice_dgl_index='https://data.dgl.ai/wheels/torch-2.4/cu121/repo.html',
               ice_frigid_pins=['lightning==2.5.1', 'transformers==4.56.2', 'hydra-core==1.3.2', 'omegaconf==2.3.0', 'pandas==2.1.0',
                                'numpy==1.26.4', 'datasets==2.18.0', 'wandb==0.13.5', 'safe-mol==0.1.14', 'pytdc==0.4.1', 'easydict',
                                'openbabel-wheel==3.1.1.22', 'bionemo-moco==0.0.2.1', 'einops==0.7.0', 'jaxtyping>=0.2.34',
                                'ngboost', 'rdkit', 'setuptools<81'],
               scaling=dict(B=32, K=4, M=6, R=5, collision_energies=[10, 20, 30, 40, 50, 60, 70, 80, 90]),
               iceberg_batch=8, iceberg_ppm=20, cpu_workers=8, refine_chunk=16, seed_relatives=5, seed_mined=5)
CFG_142 = dict(exp_id='exp_142', runs_on='colab', **COMMON, external_assets=['coconut', 'frigid', 'mist_encoders'],
               benchmark_run=None, judge_run=None, frigid_adapted_run=EXP104_RUN, hidden=1024, dropout=0.2, prior_logit=2.0,
               lr=1e-3, weight_decay=1e-4, epochs=40, batch=128, pos_weight=1.0,
               thresholds=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5], bootstrap_draws=2000)
CFG_143 = dict(exp_id='exp_143', runs_on='colab', **COMMON, external_assets=['coconut'], benchmark_run=None, judge_run=None,
               window_depth=10, n_negatives=3, candidate_ppm=10.0, max_pairs=300, h_shifts=2, ppm=20.0, min_da=0.005,
               l2_grid=[0.01, 0.1, 1.0, 10.0], swap_counts=[10, 25, 50], min_p=0.5, bootstrap_draws=2000,
               judge_defaults=JUDGE_DEFAULTS, publish=True, package_dataset='casmi26-duel-v1')
ATTACH_144 = ['casmi26-code', 'casmi26-edit-pilot-v1', 'casmi26-duel-v1'] + BASELINE_ATTACH
CFG_144 = dict(exp_id='exp_144', runs_on='kaggle', **COMMON, **KAGGLE, duel_dataset='casmi26-duel-v1', swaps=25, min_p=0.5,
               min_swapped_fraction=0.6, predicted_lb=0.483)

KAGGLE_RUNTIME = ('Kaggle GPU T4 x2, internet OFF, 4 CPU cores. Baseline about 2.7 h (157–162 min in exp_113 v2/v3, '
                  'exp_129 v1 completed and scored), judge load and pool embeddings about 5–10 min')

HEADER_136 = f'''# exp_136 — Can class 3 take slot 1? Router precision and relative fingerprints
- **exp_id:** exp_136 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** (1) A "nothing fits" router built only from features a Kaggle run can recompute (the judge's window scores, its best band relative, the exp_121 mined proposals' judge scores) reaches the precision where replacing slot 1 pays: π·g > (1 − π)·L1, with g the mined-edit hit rate on flagged class 3 molecules and L1 the expected loss of moving a non-class-3 0.481 list down one slot. At slot 2 the bar is π·g/2 > (1 − π)·L2, far lower. (2) The judge's top allowed pool relative is closer to the truth (Morgan-4096 Tanimoto) than exp_103/104's MIST fingerprint on absent molecules, so relative-conditioned FRIGID (exp_141) is worth GPU hours.
- **Idea link:** idea_200 (router precision), idea_201 (relative fingerprints); exp_119 (detector AUC 0.818 with edit020), exp_121 (mined recall 0.236), exp_129 v1 (open leader 0.463)
- **Inputs / Upstream:** exp_099 benchmark and exp_100 judge (workflow pointers, with `relatives.parquet`); the exp_121 run `{EXP121_RUN}` (`proposals.parquet`, judge-scored `mined_edit` rows); exp_103 (`frigid_run`, workflow pointer, optional) and exp_104 `{EXP104_RUN}` (`generated.jsonl`, L2 Tanimoto per molecule).
- **Outputs:** `ckpts/exp_136/v1/<stamp>/`: `exp136_router_features.parquet`, `exp136_router_tables.json` (per K and slot: π, g with CIs, break-even, expected board delta, PAYS/MAYBE/NO), `exp136_relative_fingerprints.parquet`, `exp136_publication.json`, `exp136_metrics.json`, `exp136_results.md`; `package/exp136_router_gate.json` published as the private Dataset `casmi26-router-gate-v1` for exp_137. Fixed-name exception (rules.md §1c): `dataset-metadata.json`, which the Kaggle API requires.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU High-RAM, internet ON for the upload. Window and relative features for ~600 benchmark molecules, small logistic fits with 2,000 bootstrap draws, Morgan-4096 for up to 10 relatives per absent molecule: about 5–15 min, unmeasured. No GPU. Good/Better/Best identical.
- **Dataset eligibility:** competition data, registered COCONUT through exp_099/100, J's own exp_100 judge and exp_121 library; exp_104's rows under J's 2026-11-12 FRIGID/MIST working assumption (read only). No new asset, no NIST.
- **Prediction:** router report AUC 0.75–0.85; at K = 20 the restated hidden precision π is 0.55–0.75 and g on flagged class 3 is 0.15–0.30, so slot 1 is MAYBE at best (break-even near 0.6 with L1 ≈ 0.38–0.40 from the assumed shares) while slot 2 PAYS at every K. Relative top-1 Tanimoto mean 0.35–0.55 vs MIST L2 about 0.41: a coin flip whether it clears the 0.5 bar.
- **Declared read (pre-registered):** ROUTER_WORTH_BOARD_READS if any K has slot 1 or slot 2 PAYS on report (π lower CI above break-even): run exp_137 at that slot, K = 50 first. ROUTER_CLOSED: exp_137 is not run. RELATIVE_CONDITIONING_WORTH_GPU (mean top-1 relative Tanimoto ≥ 0.5): run exp_141 Better tier with the blend arms; WEAK: exp_141 Good tier only (token model and per-spectrum arms).
- **Verdict:** _(fill after execution)_

## The arithmetic it fills in
MRR = 0.16 m1 + 0.45 m2 + 0.39 m3 at 0.481 implies m3 ≈ 0. Slot 1 on a flagged molecule gains g when it is class 3 and loses L1 = Σ p_k (1/k − 1/(k+1)) when it is not; with the assumed shares in CONFIG (`non_c3_rank_shares`) L1 ≈ 0.38, so break-even π = L1 / (g + L1) ≈ 0.62 at g = 0.24. Slot 2 gains g/2 and loses L2 (ranks ≥ 2 only) ≈ 0.015. The shares are an assumption; exp_125's cut probes measure them.

## Limits
Benchmark class 3 is a deleted-answer proxy at a 50% base rate; precision is restated at 0.39. The report role was read by exp_101–130. A PAYS here is the reason to buy a board read, not a score.

## Run instructions
Run after the PR merges and `casmi26-code` republishes. Colab CPU High-RAM, Run All. Cell 03 prints the router table (report and calibration), the relative fingerprint table, both verdicts and the publication record. Wait for Kaggle to process `casmi26-router-gate-v1` before exp_137.

Credits: J's exp_099–104, exp_119 and exp_121 work.
'''

HEADER_137 = f'''# exp_137 — Router board read: mined edits into slot 1 or 2 on the K most likely class 3 molecules (Kaggle)
- **exp_id:** exp_137 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** on the K = {CFG_137['flags']} hidden molecules the exp_136 gate scores most likely to have no fitting database candidate, putting the best-judged fresh mined-edit proposal into slot {CFG_137['slot']} of the reproduced 0.481 list raises hidden MRR@25. Every other list, and every rank below the promoted slot, is the 0.481 list moved down one place, so the score difference is the promotion alone.
- **Idea link:** idea_200; exp_136 (gate, π and g), exp_129 v1 (open leader everywhere: 0.463), exp_119
- **Inputs / Upstream:** the SAME baseline attachments and versions as the scored exp_113 v3 / exp_129 v1 runs; the processed exp_112 `casmi26-edit-pilot-v1` (judge, pool, wheels); the processed exp_128 `casmi26-mined-edits-v1` (library, proposer settings); the processed exp_136 `casmi26-router-gate-v1` (gate coefficients, scaler, judge window settings).
- **Outputs:** `submission.csv` (Kaggle's required name), `exp137_baseline_submission.csv`, `exp137_router_execution.parquet` (status, gate features, p, promoted per molecule), `exp137_router_participation.json`, `exp137_submission_manifest.json`, `exp137_metrics.json`, `exp137_results.md`; `exp137_baseline_stage/` holds the supplied pipeline's own file names.
- **Runs on:** kaggle
- **Attach on Kaggle:** {', '.join(ATTACH_137)}
- **Runtime plan:** {KAGGLE_RUNTIME}, window scores and relatives for 400 molecules 3–8 min, mined proposals 18–35 min on 4 cores (exp_129 v1), judge scoring 3–10 min: about 3.3–4 h of 9 h. Good/Better/Best identical.
- **Dataset eligibility:** the exp_113 v3 baseline inputs under J's recorded v9 working assumption, registered COCONUT, J's own judge, library and gate. No new asset, no NIST.
- **Predicted LB:** {CFG_137['predicted_lb']} (range 0.476–0.492) at K 50, slot 2. If exp_136's π ≈ 0.6 and g ≈ 0.2 held on the hidden set, slot 2 adds 50 · 0.6 · 0.2 · 0.5 / 400 ≈ +0.0075 and costs 50 · 0.4 · 0.015 / 400 ≈ 0.0008. Centred lower because exp_129 v1 showed judge-calibrated quantities transfer badly to the 0.481 lists. Hidden C1/C2/C3 CV unavailable.
- **Read (set before the run):** with g and L from exp_136, each read solves for hidden precision at K. ≥ 0.486: the router finds class 3 on the hidden set; next read K = 20 at slot 1. 0.479–0.485: precision near benchmark, slot 1 stays below break-even; stop at slot 2. ≤ 0.478: hidden precision is far below the benchmark's; the router is closed.
- **Verdict:** _(fill after execution)_

## What this run does
The supplied pipeline reproduces the 0.481 lists. Then on GPU the exp_100 judge scores each molecule's ppm window and its ±150 Da band (exp_100's arithmetic, `router_board.live_rows`), the mined library proposes from the 20 best band relatives (CPU workers), fresh proposals are judge-scored and the exp_136 gate gives p per molecule. The K highest-p molecules that have a fresh proposal get it at `slot` (CONFIG: 1 moves the whole list down; 2 keeps the leader). No tail insertions.

## Before submission.csv is written
Cell 03 prints how many of the K were promoted, the p range, fallbacks and the runtime per phase. The run raises and writes no submission.csv if fewer than `min_promoted_fraction` (80%) of K were promoted, on the visible run and on Kaggle's hidden rerun, so a returned score is a real read.

## Run instructions
Run exp_136 first and only on ROUTER_WORTH_BOARD_READS. Set `flags` and `slot` in cell 01 (K 50 slot 2 first). Internet OFF, GPU T4 x2, attach the listed inputs, Run All / Save Version; submit `submission.csv` only after a successful Save Version.

Credits: {CREDIT_BASELINE}
'''

HEADER_138 = f'''# exp_138 — Margin ladder: the leader-open mined-edit rule at larger δ, calibrated on the board (Kaggle)
- **exp_id:** exp_138 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** exp_129 v1 (leader open, δ 2.0, chosen on the judge's own lists) scored 0.463 because the slot-1 bar on the 0.481 lists is lower than on the judge's lists. Raising δ until only proposals the judge prefers by a wide margin can take slot 1 finds the δ, if any, at which opening the leader stops losing; δ = {CFG_138['delta_override']} is the first rung, δ = 3.0 the second if this one lands between 0.463 and 0.481.
- **Idea link:** idea_202 (margin ladder); exp_129 v1 (δ 2.0: 0.463) and v2 (protected, built); PROJECT_STATE 2026-11-21: "a slot-1 margin counts only if calibrated on the 0.481 lists themselves"
- **Inputs / Upstream:** identical to exp_129 v1 (same baseline attachments and versions, `casmi26-edit-pilot-v1`, `casmi26-mined-edits-v1`). The only change is CONFIG: `protect_leader` False and `delta_override` (new in `mined_pilot.apply_to_baseline`, which uses the packaged rule when the key is absent).
- **Outputs:** `submission.csv` (Kaggle's required name), `exp138_baseline_submission.csv`, `exp138_mined_execution.parquet`, `exp138_mined_proposals.parquet`, `exp138_mined_participation.json`, `exp138_submission_manifest.json`, `exp138_metrics.json`, `exp138_results.md`; `exp138_baseline_stage/` keeps the supplied pipeline's file names.
- **Runs on:** kaggle
- **Attach on Kaggle:** {', '.join(ATTACH_138)}
- **Runtime plan:** as exp_129 v1, which completed: {KAGGLE_RUNTIME}, proposals 18–35 min, insertion 3–10 min; about 3.3–4 h of 9 h. Good/Better/Best identical.
- **Dataset eligibility:** as exp_129: the exp_113 v3 baseline inputs under J's v9 working assumption, registered COCONUT, J's own judge and library. No new asset, no NIST.
- **Predicted LB:** {CFG_138['predicted_lb']} (range 0.465–0.483). δ 2.0 lost about 7 reciprocal-rank units; δ 4.0 lets far fewer proposals past the leader (exp_128's open replay changed 42 of 296 leaders at δ 2.0), so the loss should shrink by half or more; a net gain needs the remaining slot-1 promotions to be right more than half the time. Hidden C1/C2/C3 CV unavailable.
- **Read (set before the run):** ≥ 0.482: opening the leader pays at δ 4; try δ 5–6 for the peak. 0.475–0.481: the loss shrinks with δ but never turns positive; run δ 3.0 only to fit the curve, otherwise keep the leader protected. ≤ 0.474: large margins still displace correct leaders; leader-open mined edits are closed.
- **Verdict:** _(fill after execution)_

## Changelog
- v1 (2026-11-21): exp_129 v1's notebook with `delta_override` 4.0.

## Before submission.csv is written
Exactly exp_129's canary: it prints changed lists and leaders and raises, writing no submission.csv, if fewer than 5% of lists changed or the proposer ran for fewer than 50% of molecules. At large δ the changed-list count falls; if the run raises for that reason, the rung is not worth a slot.

## Run instructions
Set `delta_override` in cell 01. Internet OFF, GPU T4 x2, attach the exp_129 v1 inputs, Run All / Save Version; submit only after a successful Save Version.

Credits: {CREDIT_BASELINE}
'''

HEADER_139 = f'''# exp_139 — Metric-key hedging, distinct answers: how many points are on the table?
- **exp_id:** exp_139 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** (1) The metric's tautomer canonicalisation depends on how a structure is written, so some correct candidates score 0: training labels whose label SMILES and pool SMILES share a standard InChIKey14 but not the metric key, and pool SMILES that are not idempotent under the metric. If that rate times the hedge's recovery rate times 400 is at least `hedge_min_molecules`, exp_140's hedge arm is worth a slot. (2) On the benchmark's judge lists, the distinct-answers rule (keep a shared leader only where its judge margin is largest) gains report MRR.
- **Idea link:** idea_187 (key hedging), idea_184 (distinct answers)
- **Inputs / Upstream:** exp_099 benchmark (pool) and exp_100 judge (workflow pointers); competition `train.parquet` (`paths.TRAIN_PARQUET`, or `train_path`); optionally downloaded 0.481 submissions listed in `submission_files` (paths under the Drive root) for a hedge count on real lists.
- **Outputs:** `ckpts/exp_139/v1/<stamp>/`: `exp139_metrics.json`, `exp139_results.md` (label mismatch counts and examples, idempotence, hedge recovery, distinct-answers benchmark delta, per-file hedge counts).
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU High-RAM, 8 workers. Tautomer enumeration (≤ 64 per structure) on every training label in the pool plus a 20,000-SMILES idempotence sample: about 10–30 min; benchmark distinct-answers check under 1 min. Unmeasured. No GPU.
- **Dataset eligibility:** competition data and registered COCONUT. No new asset, no NIST.
- **Prediction:** mismatch rate 0.2–1.5% of labels in the pool; hedge recovers most of those, so 0.5–4 hidden molecules, about +0.000 to +0.005 if they sit near the top. Distinct answers: a few dozen benchmark molecules share a leader; report delta within ±0.005.
- **Declared read:** HEDGE_WORTH_A_READ: run exp_140 with `arm` hedge. HEDGE_TOO_SMALL: no slot. The distinct-answers arm needs the host's ruling on joint use of the hidden spectra before any slot, whatever this shows.
- **Verdict:** _(fill after execution)_

## Run instructions
Run after the PR merges and `casmi26-code` republishes. Colab CPU High-RAM, Run All. Optionally download a 0.481 `submission.csv` (for example exp_113 v3's) to Drive and list its path in `submission_files` first.

Credits: J's exp_099/100 work; RDKit tautomer enumeration.
'''

HEADER_140 = f'''# exp_140 — List arms on the 0.481 baseline: key hedge, distinct answers, variant bagging (Kaggle)
- **exp_id:** exp_140 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** each arm changes only list order or adds alternative spellings, never the leader except where stated: `hedge` adds an alternative-metric-key spelling right after unstable candidates in ranks 1–{CFG_140['hedge_depth']}; `distinct` swaps ranks 1 and 2 where two hidden lists share a leader and this list has the smaller judge margin; `variant_bag` keeps the leader and orders ranks 2–25 by reciprocal-rank fusion of the final list with the pipeline's own variant files (V1, V2, CUSTOM). Each is +0.000 to +0.005 if right.
- **Idea link:** idea_187, idea_184, idea_203 (variant bagging); exp_139 (sizes the hedge)
- **Inputs / Upstream:** the SAME baseline attachments and versions as the scored exp_113 v3 / exp_129 v1 runs; `casmi26-edit-pilot-v1` (judge, for the distinct arm's margins only).
- **Outputs:** `submission.csv` (Kaggle's required name), `exp140_baseline_submission.csv`, `exp140_submission_manifest.json`, `exp140_metrics.json`, `exp140_results.md`; `exp140_baseline_stage/` keeps the supplied pipeline's file names (`variants/submission_V1.csv` and the like are read from there).
- **Runs on:** kaggle
- **Attach on Kaggle:** {', '.join(ATTACH_140)}
- **Runtime plan:** {KAGGLE_RUNTIME} (distinct arm only); the arms themselves take under 5 min. About 2.8–3 h of 9 h. Good/Better/Best identical.
- **Dataset eligibility:** the exp_113 v3 baseline inputs under J's v9 working assumption; J's own judge. No new asset, no NIST.
- **Predicted LB:** hedge {CFG_140['predicted_lb']} (0.481–0.485); variant_bag 0.481 (0.477–0.485); distinct 0.481 (0.478–0.486). Set `predicted_lb` to the arm's value before each run. Hidden C1/C2/C3 CV unavailable.
- **Read (set before the run):** hedge ≥ 0.482: keep it in every later submission (it is free); otherwise drop it. variant_bag ≥ 0.483: fusion helps the tail; ≤ 0.479: the final list's order is already the best. distinct: only after a host ruling recorded in `host_ruling`; ≥ 0.483 keep, otherwise drop.
- **Verdict:** _(fill after execution)_

## Guards
`distinct` raises without CONFIG `host_ruling` (it uses the hidden spectra jointly), printing the collision count first. `variant_bag` raises if fewer than `min_variants` variant files exist and asserts no leader changed. `hedge` raises if it changed no list. A raised run writes no submission.csv.

## Run instructions
Set `arm` and `predicted_lb` in cell 01. Internet OFF, GPU T4 x2, attach the listed inputs, Run All / Save Version; submit only after a successful Save Version.

Credits: all original baseline notices and docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md are preserved; the arms are J's work.
'''

HEADER_141 = f'''# exp_141 — FRIGID run the way its authors run it: token-length model, fingerprint levers, ICEBERG refinement
- **exp_id:** exp_141 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** our FRIGID runs (exp_103/104/130) used FRIGID's own decoding settings but skipped two parts of the method: the NGBoost token-length model ("FRIGID-base requires an NGBoost model", README) and ICEBERG-guided refinement. With our own token-length model, a better conditioning fingerprint (per-spectrum decoding, a blend with the judge's top relative, exp_142's delta fingerprint), and refinement seeded with relatives and mined edits, gated absent recall rises clearly above the `base` arm (exp_104 settings, one hypothesis) at a time a Kaggle run can afford.
- **Idea link:** idea_204 (token model), idea_201 / idea_197 (conditioning fingerprint), idea_205 (seeded ICEBERG refinement); exp_130 (h1 23 s/mol, recall 0.090, promotion +0.003), exp_136 (relative Tanimoto), exp_142
- **Inputs / Upstream:** exp_099 benchmark, exp_100 judge (workflow pointers); exp_104 run `{EXP104_RUN}` (`mist_adapted.pt`); exp_121 run `{EXP121_RUN}` (seeds for refine_seeded arms); exp_142 run (`delta_fp_run`, only for the delta_fp arm). FRIGID source at 5adba44, the DLM checkpoint, the MIST msg encoder and (refine arms) ms-pred at e446eeb with FRIGID's patch are downloaded as in exp_103/104.
- **Outputs:** `ckpts/exp_141/v1/<stamp>/`: `exp141_gate.json`, `exp141_token_structures.jsonl`, `exp141_token_model.joblib` (+ `_features.json`, the name FRIGID's loader requires), `exp141_token_model_log.json`, per arm `exp141_arm_<arm>/` (`exp141_<arm>_jobs.jsonl`, `exp141_<arm>_generated.jsonl`, `exp141_<arm>_proposals.parquet`, settings), `exp141_arms.json`, `exp141_metrics.json`, `exp141_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab A100 High-RAM, internet ON. FRIGID venv as exp_104 (cached on Drive). Token model: tokenizing ~250k structures and fitting NGBoost, about 15–30 min. Each non-refine arm on ~276 gated molecules at one hypothesis is about 1.5–2 h (exp_130 h1: 23 s/mol); per_spectrum decodes up to 4 fingerprints, so up to ~1.5× that. Refine arms: a second venv (frigid-ice, torch 2.4.1 + dgl 2.4.0) about 15–25 min to build, then ICEBERG at B 32, K 4, M 6, R 5 per molecule, unmeasured, guess 60–120 s/mol. Good (4 arms) about 6–8 h, Better (7) about 11–14 h, Best (11) 20 h+: use `resume_run` across sessions (every driver skips finished jobs). GPU required.
- **Dataset eligibility:** competition data, registered COCONUT, frigid and mist_encoders (PROJECT_STATE §7) under J's 2026-11-12 working assumption. The token model is fitted on our own structures (train-role labels and an allowed pool sample, benchmark molecules excluded), not FRIGID's released token models. **Gated:** the canopus MIST encoder (`canopus_cleared`) and FRIGID's MassSpecGym-trained ICEBERG checkpoints (`iceberg_cleared`) are not registered; their arms are skipped with the reason printed until J reviews them and adds register rows. ms-pred keeps its own prediction cache inside the library (its own key function); no project code adds any.
- **Prediction:** token: same recall ±0.01, fewer wasted attempts (formula-matched share up). per_spectrum and fp_max within ±0.01. blend25: +0.01 to +0.04 if exp_136's relative Tanimoto beats MIST, otherwise lower. delta_fp: best fingerprint arm if exp_142 beats MIST. refine (ungated only after clearance): +0.02 to +0.06 (FRIGID reports large gains from refinement), refine_seeded higher still if seeds survive into the top K.
- **Declared read (pre-registered):** the arm with the best calibration promotion MRR within the 4 h hidden budget is chosen (exp_130's rule). IMPROVES_FRIGID if it is not `base`, its report gated-absent recall beats `base` (paired 95% CI above zero) and no rank-1 answer is lost: package that arm for a Kaggle read beside the mined edits. NO_ARM_BEATS_REFERENCE: FRIGID stays off the submission path.
- **Verdict:** _(fill after execution)_

## Arms
| arm | change from `base` (exp_104 settings, 1 hypothesis) | lever |
|---|---|---|
| `base` | none | reference |
| `token` | our NGBoost token-length model | FRIGID-base as published |
| `per_spectrum` | + one decode per spectrum (n_required split) | fingerprint |
| `fp_max` | + bitwise max over spectra | fingerprint |
| `blend25` / `blend50` | + MIST probabilities blended with the top relative's bits (w 0.25 / 0.5) | fingerprint |
| `delta_fp` | + exp_142's delta fingerprint instead of MIST | fingerprint |
| `canopus` | + canopus MIST encoder (needs `canopus_cleared`) | encoder |
| `refine` | + ICEBERG refinement, B/K/M/R in `scaling` (needs `iceberg_cleared`) | method |
| `refine_seeded` | + relatives and mined edits placed before round 0 | method + seeds |
| `refine_seeded_blend` | + blend25 | all |

## Limits
The baseline is the judge's list; the report role was read by exp_101–130. ICEBERG's spectrum comparison gets our peaks as a SIRIUS .ms file; spectra without a recorded collision energy get placeholder energies. The frigid-ice venv is built from pip, not conda as in FRIGID's merge_env.sh, and was not tested before this notebook was written: its probe cell stops the run with the import error if it fails.

## Run instructions
Run after the PR merges and `casmi26-code` republishes, and after exp_136 (its relative-fingerprint verdict picks the tier). Set `tier` in cell 01 (Good first). For delta_fp, run exp_142 first and set `delta_fp_run`. Run All on an A100; if the session ends, set `resume_run` to the printed folder and Run All again.

Credits: FRIGID and ICEBERG by the Coley group (coleygroup/FRIGID Apache-2.0, coleygroup/ms-pred, Zenodo 23543494), MIST (coleygroup/MIST, MIT, Zenodo 23303289); J's exp_099–104, exp_121 and exp_130 work.
'''

HEADER_142 = f'''# exp_142 — Our own delta-fingerprint model: the judge's top relative, corrected toward the truth
- **exp_id:** exp_142 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** FRIGID's bottleneck is the conditioning fingerprint (exp_103: 86% absent recall from the true fingerprint, 10% from MIST's). Starting from the Morgan-4096 bits of the judge's top allowed relative and learning only the correction from the judge's fingerprint head and spectrum embeddings gives a higher Tanimoto to the truth on absent molecules than exp_104's adapted MIST (paired 95% CI above zero on report).
- **Idea link:** idea_201; exp_136 (relative Tanimoto), exp_104 (MIST L2), exp_141 (`delta_fp` arm)
- **Inputs / Upstream:** exp_099 benchmark and exp_100 judge (workflow pointers; `z.npy`, `fingerprints.npy`, `relatives.parquet`, `adaptation.parquet`); exp_104 run `{EXP104_RUN}` (`generated.jsonl`, MIST L2 Tanimoto per molecule, read only).
- **Outputs:** `ckpts/exp_142/v1/<stamp>/`: `exp142_delta_fp.npy` (float16 probabilities per benchmark molecule), `exp142_delta_fp_index.parquet`, `exp142_delta_fp.json` (chosen threshold and epoch), `exp142_delta_model.pt`, `exp142_training_log.parquet`, `exp142_metrics.json`, `exp142_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab with any GPU (T4/L4/A100). Morgan-4096 for ~4,600 molecules and their relatives 1–3 min; a 2-layer MLP over ~4,000 training molecules, 40 epochs, 2–5 min on GPU (10–20 on CPU). Unmeasured. Good/Better/Best identical.
- **Dataset eligibility:** competition data, registered COCONUT through exp_099/100, J's own judge; exp_104's L2 Tanimoto is read for comparison only (frigid/mist_encoders working assumption). The model is trained on our own outputs; no competitor weights. No NIST.
- **Prediction:** report absent Tanimoto: relative top-1 0.35–0.55, model 0.40–0.60, MIST L2 about 0.41. Model − MIST CI above zero is likely if exp_136's relatives beat MIST; model − relative +0.02 to +0.08.
- **Declared read:** DELTA_FP_BEATS_MIST: run exp_141's `delta_fp` arm with this run as `delta_fp_run`. Otherwise the arm is skipped.
- **Verdict:** _(fill after execution)_

## Method
Training molecules are exp_100's adaptation set (074 calibration/report molecules outside the benchmark, whose judge outputs are out-of-sample); their own structure is removed from their relatives so training looks like the absent cohort. Inputs: judge 2048-bit fingerprint probabilities, the flattened per-model z vectors, the top relative's Morgan-4096 bits, its judge score and mass offset. Output logit = α · (2 · relative bit − 1) + MLP, so training starts at "copy the relative". Epoch and binarization threshold are chosen on benchmark calibration absent molecules; report is read once.

## Run instructions
Run after the PR merges and `casmi26-code` republishes. Colab GPU, Run All. Cell 03 prints the Tanimoto table (calibration and report absent: model, relative, MIST) with paired CIs and the verdict.

Credits: J's exp_099–104 work; RDKit Morgan fingerprints.
'''

HEADER_143 = f'''# exp_143 — Class 2 top-two duel model: is rank 2 the answer?
- **exp_id:** exp_143 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** for a list whose truth is one of its first two answers, a duel model on the judge scores and window ranks of both and our own fragment explanation (the intensity share each candidate's single and double bond cleavage fragments explain) tells which is right better than the judge's order alone, so swapping ranks 1 and 2 where p(rank 2 is right) > 0.5 gains report MRR on judge top-two lists.
- **Idea link:** idea_206 (top-two duel); board arithmetic: 0.45 · m2 with m2 ≈ 0.74 is where class 2 loses points
- **Inputs / Upstream:** exp_099 benchmark (spectra cache, answers) and exp_100 judge (`baseline.parquet`, `relatives.parquet`, `adaptation.parquet`) through workflow pointers.
- **Outputs:** `ckpts/exp_143/v1/<stamp>/`: `exp143_train_pairs.parquet`, `exp143_calibration_pairs.parquet`, `exp143_report_pairs.parquet`, `exp143_publication.json`, `exp143_metrics.json`, `exp143_results.md`; `package/exp143_duel.json` (features, coefficients, scaler, fragment settings, judge window settings) published as the private Dataset `casmi26-duel-v1`. Fixed-name exception (rules.md §1c): `dataset-metadata.json`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU High-RAM. Fragment enumeration (single cuts plus up to 300 two-bond cuts) for about 4,000 × 4 training candidates and ~600 × 6 benchmark candidates: about 10–40 min, unmeasured; fits are seconds. No GPU. Good/Better/Best identical.
- **Dataset eligibility:** competition data, registered COCONUT through exp_099/100, J's own judge. Fragments are our own RDKit code; no ICEBERG, no competitor model. No NIST.
- **Prediction:** report pair AUC 0.80–0.90; accuracy 2–6 points above judge-only order. Swaps on judge top-two lists at K 25: +0.000 to +0.010 report MRR, precision 0.55–0.70.
- **Declared read:** DUEL_WORTH_BOARD_READS if report pair accuracy beats judge-only and some K gains report MRR: run exp_144 at K 25. DUEL_NOT_BETTER_THAN_JUDGE: no slot.
- **Verdict:** _(fill after execution)_

## Limits
The 0.481 lists are ordered by another ranker, so the judge's top two stand in for them here; window ranks enter as features so the model does not assume the pair is the judge's own 1 and 2. The formula prior is left out because a Kaggle run of the judge package does not have it. Benchmark C2 is a present-in-pool proxy.

## Run instructions
Run after the PR merges and `casmi26-code` republishes. Colab CPU High-RAM, Run All. Wait for `casmi26-duel-v1` to process before exp_144.

Credits: J's exp_099/100 work; RDKit.
'''

HEADER_144 = f'''# exp_144 — Duel board read: swap ranks 1 and 2 on the K most confident 0.481 lists (Kaggle)
- **exp_id:** exp_144 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** swapping the first two answers of the K = {CFG_144['swaps']} reproduced 0.481 lists where exp_143's duel model is most confident (p > {CFG_144['min_p']}) that rank 2 is right raises hidden MRR@25. A swap gains 0.5 when the truth was rank 2, loses 0.5 when it was rank 1 and changes nothing otherwise.
- **Idea link:** idea_206; exp_143
- **Inputs / Upstream:** the SAME baseline attachments and versions as the scored exp_113 v3 / exp_129 v1 runs; `casmi26-edit-pilot-v1` (judge, pool); the processed exp_143 `casmi26-duel-v1`.
- **Outputs:** `submission.csv` (Kaggle's required name), `exp144_baseline_submission.csv`, `exp144_duel_execution.parquet` (features, p, swapped per molecule), `exp144_duel_participation.json`, `exp144_submission_manifest.json`, `exp144_metrics.json`, `exp144_results.md`; `exp144_baseline_stage/` keeps the supplied pipeline's file names.
- **Runs on:** kaggle
- **Attach on Kaggle:** {', '.join(ATTACH_144)}
- **Runtime plan:** {KAGGLE_RUNTIME}, window scores and fragments for 800 candidates 5–15 min: about 3 h of 9 h. Good/Better/Best identical.
- **Dataset eligibility:** the exp_113 v3 baseline inputs under J's v9 working assumption, registered COCONUT, J's own judge and duel model. No new asset, no NIST.
- **Predicted LB:** {CFG_144['predicted_lb']} (0.477–0.489). If p is calibrated, 25 swaps at mean p 0.65 with the truth in the top two about 70% of the time add 25 · 0.3 · 0.5 · 0.7 / 400 ≈ +0.007; centred lower because the model trained on judge lists. Hidden C1/C2/C3 CV unavailable.
- **Read (set before the run):** ≥ 0.484: the duel finds C2 order errors; read K 50 next. 0.479–0.483: within noise of no effect; stop. ≤ 0.478: the judge's view of the 0.481 top two is wrong more often than right; the duel is closed.
- **Verdict:** _(fill after execution)_

## Before submission.csv is written
Cell 03 prints how many lists were swapped, the p range and the fallbacks. The run raises and writes no submission.csv if fewer than `min_swapped_fraction` (60%) of K were swapped, on the visible run and on Kaggle's hidden rerun.

## Run instructions
Run exp_143 first and only on DUEL_WORTH_BOARD_READS. Set `swaps` in cell 01. Internet OFF, GPU T4 x2, attach the listed inputs, Run All / Save Version; submit only after a successful Save Version.

Credits: {CREDIT_BASELINE}
'''


def kaggle_setup(guard, modules, unpacks, revisions):
    """unpacks: (VARIABLE, CONFIG key, unpack call with {src} and {work}) per package."""
    lines = ['# [cell 02] Setup and runtime contract\n', guard, 'from pathlib import Path\nimport subprocess, json\n',
             f'from casmi import edit_pilot, {", ".join(modules)}\n',
             "INPUT = Path(paths.WORK).parent / 'input'\n"
             'def attached(slug):\n    roots = [p for p in INPUT.rglob(slug) if p.is_dir()]\n'
             "    assert len(roots) == 1, f'Attach exactly one processed {slug} Dataset'\n    return roots[0]\n"]
    for var, key, call in unpacks:
        lines.append(f"{var} = {call.format(src=f'attached(CONFIG[{key!r}])', work=f'Path(paths.WORK) / {var.lower()!r}')}\n")
    lines.append('''PYTHON = f'{sys.version_info.major}.{sys.version_info.minor}'
assert json.loads((EDITS / 'offline_target.json').read_text())['target_python'] == PYTHON, f'Rebuild exp112 for Kaggle Python {PYTHON}'
WHEEL_DIRS = sorted({str(p.parent) for root in (INPUT, EDITS) for p in root.rglob('*.whl')})
assert WHEEL_DIRS, 'Attach offline wheels'
COMMAND = [sys.executable, '-m', 'pip', 'install', '--no-index']
for directory in WHEEL_DIRS:
    COMMAND += ['--find-links', directory]
subprocess.run(COMMAND + ['rdkit==2026.03.3', 'transformers==4.57.3', 'tqdm==4.67.1', 'nbformat==5.10.4'], check=True)
from casmi import external_pool as xp
POLICY = xp.check_external_policy(CONFIG, attached=xp.kaggle_attached())
''' + TORCH_SETUP + 'from casmi import sprint_io as sio\n')
    checks = ' and '.join(f'{m}.REVISION == {r}' for m, r in revisions.items())
    lines.append(f"assert {checks}, 'Attach the casmi26-code version from this PR'\n")
    lines.append("OUT = sio.start(CONFIG, paths, CASMI_CODE_INFO)\n"
                 "print('[cell 02 done]', sys.version, torch.__version__, rdBase.rdkitVersion, 'CUDA:', torch.cuda.is_available(), 'output:', OUT)\n"
                 "edit_pilot.validate_package(EDITS)\nassert torch.cuda.device_count() >= 2, 'Select GPU T4 x2'\n")
    return ''.join(lines)


def gpu(setup):
    return setup.replace("OUT = sio.start(", "assert torch.cuda.is_available(), 'Select a GPU runtime'\nOUT = sio.start(", 1)


def finish(module, note):
    return ("# [cell 04] LOG & PERSIST\nMETRICS['elapsed_seconds'] = time.monotonic() - STARTED\n"
            f"{module}.finish(OUT, CONFIG, METRICS, CASMI_CODE_INFO)\n"
            "print('[cell 04 done] elapsed minutes:', round(METRICS['elapsed_seconds'] / 60, 1), '| verdict:', METRICS['verdict'])\n"
            f"print({note!r})\n")


def sio_finish(prefix, note):
    return ("# [cell 04] LOG & PERSIST\nMETRICS['elapsed_seconds'] = time.monotonic() - STARTED\n"
            f"sio.finish(OUT, CONFIG, METRICS, CASMI_CODE_INFO, prefix={prefix!r})\n"
            "print('[cell 04 done] elapsed minutes:', round(METRICS['elapsed_seconds'] / 60, 1), '| verdict:', METRICS['verdict'])\n"
            f"print({note!r})\n")


EDITS_UNPACK = ('EDITS', 'package_dataset', 'edit_pilot.unpack_pilot({src}, {work})')
KAGGLE_NOTE = 'Download this executed notebook; submit submission.csv only after a successful Save Version.'


def main():
    tree = ast.parse((ROOT / 'tools/build_reproduction_workflow.py').read_text(encoding='utf-8'))
    guard = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'GUARD' for t in n.targets))
    build('exp_136_class3-decision-checks.ipynb', HEADER_136, CFG_136, colab_setup(guard, CPU_PINS, 'slot1_checks', 1),
          "# [cell 03] Router precision vs break-even per K and slot; relative fingerprints vs MIST; gate package\n"
          "METRICS = slot1_checks.run(CONFIG, paths, OUT, CASMI_CODE_INFO)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| publication:', METRICS['publication'])\n",
          finish('slot1_checks', 'Download this executed notebook. On ROUTER_WORTH_BOARD_READS, wait for casmi26-router-gate-v1, then exp_137.'))
    build('exp_137_router-board-read.ipynb', HEADER_137, CFG_137,
          kaggle_setup(guard, ['mined_pilot', 'slot1_checks', 'router_board'],
                       [EDITS_UNPACK, ('MINED', 'mined_dataset', 'mined_pilot.unpack({src}, {work})'),
                        ('GATE', 'gate_dataset', 'router_board.unpack({src}, {work})')],
                       {'edit_pilot': 2, 'mined_pilot': 1, 'slot1_checks': 1, 'router_board': 1})
          + "mined_pilot.validate_package(MINED); GATE_MANIFEST = slot1_checks.validate_package(GATE)\n"
            "print('[cell 02 preflight done] flags:', CONFIG['flags'], '| slot:', CONFIG['slot'], '| gate router verdict:', GATE_MANIFEST['router_verdict'])\n",
          "# [cell 03] Workflow: reproduce the baseline, then the router promotion (prints promoted count; raises if too few)\n"
          "METRICS = router_board.infer(CONFIG, paths, OUT, EDITS, MINED, GATE)\n"
          "print('[cell 03 done]', METRICS['verdict'], json.dumps(METRICS['router'], indent=2, default=str))\n",
          finish('router_board', KAGGLE_NOTE).replace("METRICS['elapsed_seconds']", "METRICS['total_elapsed_seconds']"),
          attach=ATTACH_137)
    build('exp_138_margin-ladder.ipynb', HEADER_138, CFG_138,
          kaggle_setup(guard, ['mined_pilot'], [EDITS_UNPACK, ('MINED', 'mined_dataset', 'mined_pilot.unpack({src}, {work})')],
                       {'edit_pilot': 2, 'mined_pilot': 1})
          + "MANIFEST = mined_pilot.validate_package(MINED)\nassert CONFIG['protect_leader'] is False and CONFIG['delta_override'] is not None\n"
            "print('[cell 02 preflight done] packaged open rule:', MANIFEST['policy']['protect_leader_False'], '| delta override:', CONFIG['delta_override'])\n",
          "# [cell 03] Workflow: reproduce the baseline, then mined edits with the leader open at delta_override (raises if near zero changed)\n"
          "METRICS = mined_pilot.infer(CONFIG, paths, OUT, EDITS, MINED)\n"
          "print('[cell 03 done]', METRICS['verdict'], json.dumps(METRICS['mined'], indent=2, default=str))\n",
          finish('mined_pilot', KAGGLE_NOTE).replace("METRICS['elapsed_seconds']", "METRICS['total_elapsed_seconds']"),
          attach=ATTACH_138)
    build('exp_139_list-arms-audit.ipynb', HEADER_139, CFG_139, colab_setup(guard, CPU_PINS, 'list_arms', 1),
          "# [cell 03] Metric-key mismatch on real labels, hedge recovery, distinct answers on the benchmark\n"
          "METRICS = list_arms.audit(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'])\n",
          finish('list_arms', 'Download this executed notebook. On HEDGE_WORTH_A_READ, run exp_140 with arm hedge.'))
    build('exp_140_list-arms-submission.ipynb', HEADER_140, CFG_140,
          kaggle_setup(guard, ['list_arms'], [EDITS_UNPACK], {'edit_pilot': 2, 'list_arms': 1})
          + "assert CONFIG['arm'] in list_arms.ARMS, sorted(list_arms.ARMS)\n"
            "print('[cell 02 preflight done] arm:', CONFIG['arm'], '-', list_arms.ARMS[CONFIG['arm']], '| predicted LB:', CONFIG['predicted_lb'])\n",
          "# [cell 03] Workflow: reproduce the baseline, then the chosen list arm (raises if it changes nothing)\n"
          "METRICS = list_arms.infer(CONFIG, paths, OUT, EDITS)\n"
          "print('[cell 03 done]', METRICS['verdict'], json.dumps(METRICS['detail'], indent=2, default=str))\n",
          finish('list_arms', KAGGLE_NOTE), attach=ATTACH_140)
    build('exp_141_frigid-done-properly.ipynb', HEADER_141, CFG_141, gpu(colab_setup(guard, GPU_PINS, 'frigid_plus', 1)),
          "# [cell 03] Gate, token-length model, arms (generate or refine), recall vs base, promotion, pre-registered choice\n"
          "METRICS = frigid_plus.run(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| chosen arm:', METRICS['chosen_arm'], '| skipped:', METRICS['skipped'])\n",
          sio_finish('exp141', 'Download this executed notebook for review; benchmark MRR is not a leaderboard score.'))
    build('exp_142_delta-fingerprint.ipynb', HEADER_142, CFG_142, gpu(colab_setup(guard, GPU_PINS, 'delta_fp', 1)),
          "# [cell 03] Train the delta-fingerprint model, choose epoch and threshold on calibration, read report once\n"
          "METRICS = delta_fp.run(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| threshold:', METRICS['threshold'])\n",
          sio_finish('exp142', 'Download this executed notebook. On DELTA_FP_BEATS_MIST, set delta_fp_run in exp_141 to this run folder.'))
    build('exp_143_top-two-duel.ipynb', HEADER_143, CFG_143, colab_setup(guard, CPU_PINS, 'duel', 1),
          "# [cell 03] Duel pairs, fit, report pairs and judge top-two swap tables; package and publish\n"
          "METRICS = duel.train(CONFIG, paths, OUT, CASMI_CODE_INFO)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| publication:', METRICS['publication'])\n",
          finish('duel', 'Download this executed notebook. On DUEL_WORTH_BOARD_READS, wait for casmi26-duel-v1, then exp_144.'))
    build('exp_144_duel-board-read.ipynb', HEADER_144, CFG_144,
          kaggle_setup(guard, ['duel'], [EDITS_UNPACK, ('DUEL', 'duel_dataset', 'duel.unpack({src}, {work})')],
                       {'edit_pilot': 2, 'duel': 1})
          + "DUEL_MANIFEST = duel.validate_package(DUEL)\n"
            "print('[cell 02 preflight done] swaps:', CONFIG['swaps'], '| min p:', CONFIG['min_p'], '| exp143 verdict:', DUEL_MANIFEST['verdict'])\n",
          "# [cell 03] Workflow: reproduce the baseline, then the duel swaps (raises if too few)\n"
          "METRICS = duel.infer(CONFIG, paths, OUT, EDITS, DUEL)\n"
          "print('[cell 03 done]', METRICS['verdict'], json.dumps(METRICS['duel'], indent=2, default=str))\n",
          finish('duel', KAGGLE_NOTE).replace("METRICS['elapsed_seconds']", "METRICS['total_elapsed_seconds']"),
          attach=ATTACH_144)


if __name__ == '__main__':
    main()
