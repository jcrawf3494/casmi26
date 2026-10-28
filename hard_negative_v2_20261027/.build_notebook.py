"""Local notebook authoring. Experiment execution remains inside the notebook."""
import copy
import json
from pathlib import Path
from pprint import pformat
import runpy
from casmi import stamp

ROOT = Path(__file__).parent
CONFIG = json.loads((ROOT.parent / 'large_gain_20261026/configs/exp_049.yaml').read_text())
CONFIG.update(
    slug='hard-negative-ranking-v2', revision='v2-subset-finals',
    hn_warm_seeds=[42, 1337], hn_final_inputs={}, hn_training_arms=['random', 'hard', 'wide'],
    hn_negatives=16, hn_negative_fraction=.5, hn_same_formula_quota=4,
    hn_wide_negatives=63, hn_mine_all_limit=512, hn_teacher_screen=128,
    hn_virtual_share=0., hn_virtual_products=0,
    hn_steps=2000, hn_validate_every=500, hn_lr=.00001,
    hn_min_mined_records=100, hn_max_identical_fraction=.75,
    hn_split_seed=42, hn_confirmation_keys=32, hn_min_split_queries=20,
    hn_library_leads=[0, 1, 3], hn_anchor_library_lead=1,
    finish_library_ppm=20., finish_library_candidates=25,
    own_seeds=0, wide_seeds=0, neighbor_seeds=0,
    float32_matmul_precision='high',
    hn_hypothesis='Actual hard subsets improve C2 early ranking over matched random subsets and no further training from completed final 046 weights, under identical independent-library fusion.',
    hn_prior_049_relative='exp_049/v1/1079b2d57e211131ed56',
)

HEADER = '''# exp_049 v2 — Real hard-negative subsets from final checkpoints

- **Author:** J · **Date:** 2026-10-27 · **Idea:** idea_063 / local hard-negative ranking revision. This revises local wildcard 049; it does not change the running 050.
- **Hypothesis:** smaller, genuinely selected hard-negative subsets improve early C2 ranking over matched random subsets and no further training from the same completed final 046 weights. A wider-slate training arm checks whether reducing the slate itself costs accuracy. All arms receive identical corrected fusion at evaluation.
- **Inputs:** original authenticated 046 v1 export and original competition/exp_004/COCONUT assets, plus **existing final** `seed_42/resume.pt` and `seed_1337/resume.pt`. Original 049 results motivate the revision but are not required as inputs. No 050 result, v2/v3 run, new dataset, model download, or external service is required.
- **Outputs:** separate `ckpts/exp_049/v2-subset-finals/<digest>/`; final-checkpoint hashes, mined subsets/overlap/hardness, two-seed random/hard/wide training, per-arm selected and final checkpoints, tuning/confirmation split, independent-library caches, resumable per-query score matrices, matched controls, C3 reach audit and archive.
- **Eligibility:** existing competition data and own weights; registered COCONUT CC0/CC BY 4.0 (project register, 2026-10-17); RDKit BSD-3/PyTorch BSD-3. No NIST or new external asset. RDKit **2026.03.3**; no internet-dependent inference path.
- **Run on:** Colab **A100 + High-RAM**, fresh runtime, Run all. Estimated **A100 1.5–4 h · L4 4–10 h · T4 8–20 h · CPU infeasible for full training**. Original 049 took 41.9 min on A10080GB; this revision has six shorter fine-tunes, full subset diagnostics and corrected library matching. Drive and validation can dominate; estimates are provisional. A 50-update timing print excludes mining/validation/Drive.
- **Good:** 1,000 mining identities, one warm seed `[42]`, 500 steps, 250-step validation: A100 ~30–90 min / L4 ~1.5–4 h / T4 ~3–8 h; feasibility only, not a full two-seed decision. **Better:** full default data/two seeds on L4, candidate batch 128, training batch 1, ~4–10 h. **Best/default:** A100, full 6,000 mining requests, both final seeds, batch 2, 2,000 updates per arm and 500-step validation. Hardware never silently reduces data; explicit profile changes create a different run identity. Use one training notebook per GPU; 050 may continue in its existing separate runtime.
- **Verdict:** _(fill after execution)_

## Why v1 failed to test the intended contrast strongly enough

Completed 049 hard-negative C2 MRR was **0.250746**, random-negative **0.247795**, frozen two-seed baseline **0.262340**. Hard minus random was +0.002951, CI95 [-0.010950, 0.016831], below the +0.02 scaling threshold. Median training negatives were 35 while both arms could take 63; at least half the slates therefore contained the same negative identities, merely reordered. Its old fused evaluation also clipped library hits before using an unfiltered confidence.

This revision uses `min(16, floor(0.5 * available_negatives))`, with a minimum of one and strictly fewer than all available negatives. Windows with fewer than two negatives cannot test selection and are logged/skipped. Up to half the hard slate, at most four candidates, can reserve difficult same-formula competitors. Random negatives remain uniform and have the identical count: **do not force random/hard sets disjoint**, which would bias the control. Accidental overlap, Jaccard similarity, identical-set frequency, same-formula counts and teacher-score differences are saved and printed. A very weak aggregate identity contrast stops before training.

Both hard and random arms receive the same sampled queries, steps, initial weights and slate cardinality for each seed. No virtual negatives are added, so the mining intervention stays clear. A `wide` arm uses up to 63 uniformly sampled eligible negatives: its larger cardinality is deliberate and separately labelled. It asks whether the old broad slate is better than either small subset, rather than attributing a slate-width effect to hard mining.

## Final weights, efficient A100 use, and controls

Each of seeds 42 and 1337 starts from its **completed step-30,000** 046 checkpoint, with a fresh matched AdamW optimizer. Both frozen final seeds remain no-training controls. BF16 autocast is used where supported, with FP32 losses/evaluation, TF32-capable FP32 matmul, batched graphs and cached spectrum encoding. A failed optional BF16 operation falls back to FP32; no RAPIDS installation is necessary for this neural workload.

Original packaged spectrum/graph vectors remain paired for retrieval screening. **Final spectrum vectors are never multiplied by old packaged graph vectors.** Final models rerank the existing screened universe, and score mining candidates: all eligible negatives when <=512, otherwise a bounded union of original per-seed/ensemble embedding shortlists. This is not global exhaustive hard mining or re-embedding the database. Held-out truths never rescue an inference slate.

Each seed/arm selects on full input-only candidate lists for 64 tuning identities, with a C1 regret guard and step zero selectable. The remaining 32 original calibration identities are reserved for confirmation in this revision. **Those original calibration molecules were inspected in earlier work; this is not a new untouched benchmark.** The confirmation subset is not used for checkpoint, arm or fusion selection, and no alternative is reselected on it. NP examples remain iterative development, excluded from supervised positives and labelled negatives.

Corrected independent 20-ppm library lists keep their own confidence, including legitimate hits outside the graph-supported 10-ppm window. Fusion is chosen on tuning **frozen** weights only and then held identical for frozen/random/hard/wide comparisons. The small choice set is ranker-only or independent-library leads 0/1/3. Lead zero still includes interleaved library evidence; ranker-only is separate. The training arm is selected on tuning, followed by confirmation accept/reject and fixed NP reporting. Ranker-only and per-seed controls remain visible.

## Why C3 was zero — and why this revision does not pretend to fix it

The original report measured **zero C3 candidate reach**, not merely poor ordering. C3 explicitly removes all held-out answer identities from database/seed access; their labelled spectra are also excluded from library references. All three generation seed counts were zero. The printed `generation='all'` policy did not create proposals: its candidate sources were still empty for the true answers. No amount of reranking can return a missing identity.

This is a **ranking-only** experiment. Generation stays off in every operational arm. A dedicated audit checks true-answer presence independently in neural candidates, independent library hits, generated rows and padding, and labels the expected zero **STRUCTURAL_ZERO_RANKING_ONLY**. Unexpected answer access stops the run as an isolation failure. It never inserts the answer. C3 generation is tested separately by 051; turning database answers back on would invalidate the deletion control.

The project target is **0.7 MRR@25**, but 049 alone cannot demonstrate that route. A genuine ranking gain can contribute to class 2 and later rank generated structures; substantial class-3 recovery still requires a candidate generator. Report C1/C2/C3 and the equal-proxy mean, not a fabricated leaderboard forecast. Bootstrap intervals are conditional on this trained setup and do not include policy-selection or full training-seed uncertainty.

## Restart behavior

All durable outputs are written to the revision's own Drive directory. Mining records, independent-library hits and content-identified per-query score matrices resume. Training saves optimizer/model/NumPy/PyTorch RNG state every 500 updates or ten minutes; `best.pt` and `resume.pt` are both preserved. An interrupted update is replayed from the latest checkpoint. Original 046, original 049 and running 050 files are never overwritten. Download the executed notebook with outputs after archival.
'''

INPUTS = '''## Existing Drive files — no new datasets to attach

Keep the usual files under `MyDrive/casmi26/`:

```
data/competition/train.parquet
ckpts/exp_004/canonical_keys.parquet
ckpts/exp_004/canonical_keys.meta.json
ckpts/exp_004/fold_assignments.parquet
candidates/casmi26-coconut-pool/coconut_pool.parquet
ckpts/exp_046/v1/3ba983f5e4cfe47c2996/
  run_identity.json
  split_manifest.json
  seed_42/resume.pt
  seed_1337/resume.pt
  casmi26-wildcard-sudoku/
    wildcard_meta.json
    wildcard_pool.parquet
    wildcard_pool_fps.npy
    weights_42.pt
    weights_1337.pt
    vectors_42.npy
    vectors_1337.npy
    graphs/atoms.bin
    graphs/edges.bin
    graphs/offsets.npz
    graphs/meta.json
```

The final `resume.pt` files already exist from original 046 training. They are different from packaged best `weights_*.pt`. They must be complete; setup stops before training if missing/incomplete. Nothing depends on 050 finishing. Source is embedded in generated cell 00, so no GitHub pull or source upload is required. Dependency installation and Drive mounting happen in Colab setup; this notebook is not a competition submission.
'''

original = runpy.run_path(str(ROOT.parent / 'large_gain_20261026/.build_notebooks.py'))
SETUP = original['SETUP'].replace(
    'from casmi import paths, external_pool as xp, large_gain_common as lg',
    'from casmi import paths, external_pool as xp, large_gain_common as lg, hard_negative_v2 as hn2')
SECTIONS = [
    ('code', '''# [cell 03] CONTEXT — authenticated original export and existing final checkpoints
CTX = hn2.open_context(paths, CONFIG, CASMI_STAMP, DEV, PROGRESS)
print('[cell 03 done]', CTX['out'], 'warm seeds', list(CTX['final_models']))
'''),
    ('code', '''# [cell 04] MINE — real subsets, uniform random controls, recorded overlap/hardness
MINED = hn2.mine(CTX, CONFIG, PROGRESS)
print('[cell 04 done]', len(MINED), 'usable training contrasts; original files untouched')
'''),
    ('code', '''# [cell 05] CALIBRATION — corrected library, explicit C3 audit, tuning/confirmation split
CALIBRATION = hn2.prepare_cases(CTX, 'calibration', PROGRESS)
TUNING, CONFIRMATION = hn2.split_calibration(CTX, CALIBRATION)
print('[cell 05 done]', 'tuning', {p:len(c['nodes']) for p,c in TUNING.items()},
      'confirmation', {p:len(c['nodes']) for p,c in CONFIRMATION.items()})
'''),
    ('code', '''# [cell 06] TRAIN — two final warm starts, matched random/hard plus wide-slate control
MODELS, TRAINING_HISTORY = hn2.train(CTX, MINED, TUNING, CONFIG, PROGRESS)
INVENTORY = hn2.model_inventory(CTX, MODELS)
print('[cell 06 done]', list(MODELS), 'selected best and final resume checkpoints preserved')
'''),
    ('code', '''# [cell 07] FREEZE — saved scores, common frozen-only fusion, tuning-selected arm
VIEWS = hn2.cache_scores(CTX, CALIBRATION, MODELS, INVENTORY, 'calibration', PROGRESS)
SELECTED = hn2.select_policy(CTX, TUNING, VIEWS, PROGRESS)
print('[cell 07 done]', SELECTED['selected_arm'], SELECTED['common_policy'])
'''),
    ('code', '''# [cell 08] CONFIRM — reserved identities; accept/reject only, no policy reselection
CONFIRMATION_RESULTS = hn2.report_cohort(CTX, CONFIRMATION, VIEWS, SELECTED, 'confirmation')
CONFIRMATION_GATE = hn2.confirmation_gate(CTX, CONFIRMATION_RESULTS, SELECTED)
n72.atomic_json(CONFIRMATION_GATE, CTX['out'] / 'confirmation_gate.json')
print('[cell 08 done]', CONFIRMATION_GATE)
'''),
    ('code', '''# [cell 09] NP REPORT — frozen choices, same fusion, per-seed/ranker controls, C3 audit
REPORT_CASES = hn2.prepare_cases(CTX, 'report', PROGRESS)
REPORT_VIEWS = hn2.cache_scores(CTX, REPORT_CASES, MODELS, INVENTORY, 'np_report', PROGRESS)
assert REPORT_VIEWS == VIEWS, 'Checkpoint columns changed between cohorts'
METRICS = hn2.final_report(CTX, REPORT_CASES, VIEWS, SELECTED, CONFIRMATION_GATE, TRAINING_HISTORY)
print('[cell 09 done]', METRICS['verdict'], 'confirmation', CONFIRMATION_GATE['status'])
print('C3:', METRICS['c3_audit']['interpretation'])
'''),
    ('code', '''# [cell 10] LOG / ARCHIVE — permanent results and executed notebook, no publishing
lg.finish(CTX, METRICS, T_START, HARDWARE)
print('[cell 10 done] Download the executed notebook WITH OUTPUTS.')
print('No original 046/049/050 files, GitHub content, or submission were changed.')
'''),
]


def cell(text, kind):
    item = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
    if kind == 'code':
        item.update(execution_count=None, outputs=[])
    return item


def main():
    template = json.loads((ROOT / 'notebooks/templates/exp_template.ipynb').read_text(encoding='utf-8'))
    config = '# [cell 01] CONFIG — all tunables; explicit profiles create a new run identity\nCONFIG = ' + pformat(CONFIG, sort_dicts=False, width=110)
    config += '''
import os, random, numpy as np, torch
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
random.seed(CONFIG['seed']); np.random.seed(CONFIG['seed'])
torch.manual_seed(CONFIG['seed']); torch.cuda.manual_seed_all(CONFIG['seed'])
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(CONFIG['deterministic'])
torch.set_float32_matmul_precision(CONFIG['float32_matmul_precision'])
print('[cell 01 done]', CONFIG)
'''
    setup = SETUP.replace('from tqdm.auto import tqdm', 'from tqdm.auto import tqdm\nfrom casmi import next72 as n72')
    notebook = copy.deepcopy(template)
    notebook['cells'] = [cell(HEADER, 'markdown'), cell(config, 'code'), cell(setup, 'code'), cell(INPUTS, 'markdown')]
    notebook['cells'] += [cell(text, kind) for kind, text in SECTIONS]
    for i, item in enumerate(notebook['cells']):
        item['id'] = f'exp049-v2-subsets-{i}'
    path = ROOT / 'notebooks/exp_049_hard-negative-ranking_v2.ipynb'
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    stamp.stamp_notebook(path)
    (ROOT / 'configs/exp_049_v2.yaml').write_text(json.dumps(CONFIG, indent=2) + '\n', encoding='utf-8')
    print('Built', path)


if __name__ == '__main__':
    main()
