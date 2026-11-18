"""Author exp_120 (where class 3 answers are lost), exp_121 (mined edit library, idea_188),
exp_122 (timsTOF formula hypotheses, idea_193), exp_123 (scaled Qwen generator) and Gate 1 v2
(exp_107) from the project template.

Notebooks stay thin: each calls one function in src/casmi.
Run: python tools/build_class3_round2_notebooks.py
"""
import ast
import json
from pathlib import Path
import pprint
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from build_qwen_check_notebooks import build, code, colab_setup  # noqa: E402

DATE = '2026-11-18'
RUNBOOK = 'docs/CLASS3_GENERATOR_RUNBOOK.md'
EVAL = dict(delta_grid=[0., 1., 2., 4., 8.], lambda_grid=[0., .5, 1.], bootstrap_draws=2000)
COMMON = dict(revision='v1', seed=42, tier='Best', resume_run=None, external_data=True, cpu_threads=2)
CPU_PINS = ['rdkit==2026.03.3', 'tqdm==4.67.1', 'nbformat==5.10.4']
HF_PINS = CPU_PINS + ['transformers==4.57.3', 'peft==0.17.1', 'huggingface-hub>=0.34,<1']
QWEN_CREDIT = ('Qwen Team official model https://huggingface.co/Qwen/Qwen3-0.6B (Apache-2.0); Transformers and PEFT authors '
               'provide the libraries.')
QWEN_ELIGIBILITY = ('Qwen3-0.6B (registered `qwen3_06b`, Apache-2.0) under J\'s 2026-11-16 clearance (working assumption: '
                    'the pretraining corpus is undisclosed and NIST gradient provenance is open)')
ALL_STAGES = ['edits', 'derivatives', 'mined_edits', 'frigid', 'frigid_adapted', 'qwen', 'qwen_scaled']
FORMULA_099 = dict(element_bounds={'C': 60, 'H': 135, 'N': 12, 'O': 35, 'S': 4, 'P': 3, 'F': 5, 'Cl': 3, 'Br': 2}, formula_ppm=20.,
                   max_nodes=20000, max_train_candidates=256, formula_infer_candidates=4096, max_peaks=48, min_loss_da=1.5,
                   max_loss_da=250., loss_tol_da=.005, max_loss_matches=6, null_offset_da=.5, formula_hidden=128, formula_lr=5e-4,
                   formula_weight_decay=1e-4, formula_epochs=6, formula_batch=16, formula_train_molecules=6000, formula_top_k=5)

CFG_120 = dict(exp_id='exp_120', runs_on='colab', **COMMON, external_assets=['coconut', 'qwen3_06b'], benchmark_run=None,
               judge_run=None, stages=ALL_STAGES, deployable_only=True, relatives=50, mcs_timeout=5, relative_threshold=.7,
               small_change_atoms=6, top_deltas=25)
CFG_121 = dict(exp_id='exp_121', runs_on='colab', **COMMON, external_assets=['coconut'], benchmark_run=None, judge_run=None,
               edits_run=None, mining_molecules=250000, max_mining_smiles_chars=120, max_sub_atoms=12, min_context_atoms=4,
               max_subs_per_context=30, min_support=3, workers=8, chunk=500, seeds=20, ppm=10., two_step_top=300,
               two_step_penalty=2., two_step_seeds=5, max_products_per_seed=2000, seed_rank_weight=.1, limit=1000,
               propose_chunk=10, print_top=30, virtual_structures=1000000, virtual_oversample=1.6, virtual_two_step_rate=.3,
               virtual_max_smiles_chars=160, **EVAL)
CFG_122 = dict(exp_id='exp_122', runs_on='colab', **COMMON, external_assets=['coconut'], benchmark_run=None, **FORMULA_099,
               tims_precursor_offset_mda={'positive': .707, 'negative': .204}, isotope_min_intensity=.05, isotope_tol_da=.003,
               precursor_tol_da=.01, min_fragment_satellites=3, fragment_quantile=.9, selection_scope='timsTOF',
               min_selection_molecules=60, bootstrap_draws=2000)
CFG_123 = dict(exp_id='exp_123', runs_on='colab', **COMMON, external_assets=['coconut', 'qwen3_06b'], benchmark_run=None,
               judge_run=None, mined_edits_run=None, formula_v2_run=None, use_formula_v2=False,
               model_id='Qwen/Qwen3-0.6B', model_revision='main', model_snapshot='external/qwen3_06b_snapshot',
               model_dir='external/qwen3_06b_snapshot',
               provenance_working_assumption='J 2026-11-16: Qwen3-0.6B cleared as a working assumption; NIST gradient provenance still open',
               require_gpu=True, gradient_checkpointing=False, lora_rank=64, lora_alpha=128, lora_dropout=.05,
               lora_targets=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'], prefix_tokens=16,
               prefix_hidden=2048, max_smiles_chars=160, relative_band_da=100., relative_candidates=512, no_relative_rate=.3,
               virtual_structures=1000000, fingerprint_cache=2000000, stage1_validation=1024, batch=64, lr=3e-4,
               weight_decay=.01, warmup_steps=1000, min_lr_fraction=.1, stage1_hours=30., timing_steps=200,
               checkpoint_minutes=30., validate_every=2000, kill_check_hours=12., kill_min_recall=.10, probe_molecules=100,
               probe_samples=64, stage2_steps=3000, stage2_lr=5e-5, stage2_validation_fraction=.1, stage2_validate_every=250,
               temperature=1., top_p=.95, max_new_tokens=96, samples=256, min_samples=32, sample_batch=64, hypotheses=3,
               require_formula_match=True, levels=[1, 2, 3], molecules_limit=None, **EVAL)

HEADER_120 = f'''# exp_120 — Where class 3 answers are lost
- **exp_id:** exp_120 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** On the exp_099 absent cohort (the class 3 proxy), the answers no proposer recovers split into a few dominant causes (no close relative in the pool, a relative the judge did not retrieve, an edit too large for one step, a judge that would rank the true answer out, or a wrong formula), and the split says which proposer to build next. A label-using diagnostic, never a proposer.
- **Idea link:** idea_195 (this decomposition); {RUNBOOK}
- **Inputs / Upstream:** the exp_099 benchmark and exp_100 judge (workflow pointers); every finished proposer stage in `CONFIG["stages"]` (exp_101 edits, exp_102 derivatives, exp_121 mined edits, exp_103/104 FRIGID, exp_105 Qwen, exp_123 scaled Qwen). Missing stages are listed and skipped; only deployable, label-free proposers count as "generated".
- **Outputs:** `ckpts/exp_120/v1/<stamp>/`: `exp120_reach.parquet` (one row per absent molecule: bucket, judge rank of the true answer, relative similarity, MCS atom change, formula rank, formula difference), `exp120_summary.json`, `exp120_metrics.json`, `exp120_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU, about 10–40 min (RDKit MCS capped at `mcs_timeout` = 5 s per molecule, ~300 absent molecules; judge scoring on CPU). Good/Better/Best identical. Unmeasured. Run any time; rerun after exp_121 and exp_123 finish so their proposals are counted.
- **Dataset eligibility:** competition data, registered COCONUT through exp_099/100, J's own exp_100–123 outputs; reading exp_105/123 proposals uses {QWEN_ELIGIBILITY}. No new external asset, no NIST.
- **Prediction:** most misses fall in `no_close_relative_in_pool` or `close_relative_large_change` (exp_101 recovers ~10%, exp_105 L1 only 6.4%). Buckets are reported for all absent molecules and by role and relative group; C2 and C1 are not in scope (absent cohort only).
- **Verdict:** _(fill after execution)_

## Buckets (exclusive, checked in this order)
1. `recovered_top25`: a deployable proposer generated the answer and the merged position is within 25. `generated_ranked_out`: generated, but ranked below 25.
2. `judge_would_rank_out`: not generated, and the judge would rank the TRUE structure below 25 among the baseline candidates. A better generator alone would not help here.
3. `no_close_relative_in_pool`: no allowed pool structure has Tanimoto ≥ 0.7 to the answer. `relative_not_retrieved`: one exists, but not among the judge's 50 relatives.
4. `close_relative_small_change` (MCS atom change ≤ 6) and `close_relative_large_change`: the judge had a close relative, and nobody made the edit.

Cell 03 also prints the share of answers whose formula is among the hypotheses, and the most common formula differences between a missed answer and its best judge relative (the transformations a proposer would need).

## Run instructions
Run after the PR merges and `casmi26-code` republishes. Colab CPU, Run All.

Credits: J's exp_099–123 work. {QWEN_CREDIT}
'''

HEADER_121 = f'''# exp_121 — Mined edit library (idea_188)
- **exp_id:** exp_121 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** One-step substituent swaps mined from the database itself (pairs of allowed pool structures that share a context, weighted by how many contexts show them), applied to the judge's top 20 relatives, with two steps only from the 300 most frequent edits, reach more absent-cohort answers than exp_101's fixed operator (edit020) without ranking damage.
- **Idea link:** idea_188; {RUNBOOK}
- **Inputs / Upstream:** the exp_099 benchmark and exp_100 judge (workflow pointers); exp_101 for the printed comparison (optional). Mining reads only allowed pool structures: blocked rows and every benchmark structure are removed, so no answer can enter the library.
- **Outputs:** `ckpts/exp_121/v1/<stamp>/`: `exp121_edit_library.parquet` (env, sub_a, sub_b, support, mass delta), `exp121_virtual_structures.parquet` (up to 1M one/two-step products of random allowed pool seeds, none already in the pool; exp_123 trains on them), the stage files every proposer writes (`proposals.parquet`, `proposers.json`, `evaluation.json`, `complete.json`: fixed names, the shared stage contract read by exp_107/120/123), `exp121_metrics.json`, `exp121_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU High-RAM (8 workers). Mining 250k structures, proposals for 600 molecules x 20 relatives, then 1.6M virtual-structure attempts: about 1–4 h, unmeasured; RAM about 10–30 GB for the cut table. Good: `mining_molecules` 50000, `virtual_structures` 200000; Better: 150000 / 500000; Best: 250000 / 1000000. Recommend CPU High-RAM. Runs in parallel with exp_122.
- **Dataset eligibility:** competition data and the registered COCONUT pool through exp_099/100 (PROJECT_STATE §7); J's own exp_100 judge. No new external asset, no NIST.
- **Prediction:** absent-cohort recall above edit020's ~10% (Gate 1 asks for +0.02), no rank-1 losses beyond 1%, and a report MRR@25 delta at or above edit020's. C2 (present) and C3 (absent) proxies and overall are printed; C1 is not measured.
- **Verdict:** _(fill after execution)_

## Method
Every acyclic single bond between heavy atoms of each allowed structure is cut once, giving (context, attachment atom, substituent) records, with both sides recorded when both fit the size limits. Hydrogen is a substituent too: when the context capped with H is itself a structure in the mined set, `H → substituent` and its reverse are recorded. Two substituents seen on the same context make one transformation; support is the number of distinct contexts. Proposals keep products within 10 ppm of the query neutral mass and rank by log support minus a small penalty for the relative's rank; the shared judge scores and merges them exactly as for exp_101–105.

## Run instructions
Run after the PR merges and `casmi26-code` republishes. Colab CPU High-RAM, Run All. Cell 03 prints the top transformations, the virtual-structure count and a table of mined edits next to edit020 (absent recall, report delta with CI, C2/C3 MRR, rank-1 losses, seconds per molecule). Then start exp_123.

Credits: J's exp_020/099–101 work; COCONUT supplies the structures.
'''

HEADER_122 = f'''# exp_122 — timsTOF formula hypotheses (idea_193)
- **exp_id:** exp_122 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** Removing the measured timsTOF precursor offset (exp_109: +0.707 mDa positive, +0.204 mDa negative) and adding a carbon-count term from 13C satellites (exp_110: kept at 0.90x the expected ratio) raises top-1 formula accuracy on timsTOF molecules over exp_099's scorer. The test set is 100% timsTOF, and every class 3 generator conditions on these hypotheses.
- **Idea link:** idea_193 (from exp_109/110); {RUNBOOK}
- **Inputs / Upstream:** the exp_099 benchmark (workflow pointer) and its 074 cache. Training uses train-role molecules only (asserted disjoint from the benchmark).
- **Outputs:** `ckpts/exp_122/v1/<stamp>/`: `exp122_accuracy.parquet` (top-1/3/5 per arm, role and scope), `exp122_hypotheses_<arm>.parquet`, `exp122_formula_hypotheses.parquet` (the calibration-chosen arm, in the benchmark's schema), `exp122_formula_scorer.pt` and `exp122_formula_config.json` (for a Kaggle run), `complete.json` (stage contract), `exp122_metrics.json`, `exp122_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU High-RAM, about 1.5–4 h (two slates per training molecule and four arms per benchmark molecule; exp_099's single arm took ~1–3 h). Good: `formula_train_molecules` 1500; Better: 4000; Best: 6000, as exp_099. Unmeasured. Runs in parallel with exp_121.
- **Dataset eligibility:** competition data and the registered COCONUT pool through exp_099 (PROJECT_STATE §7). No new external asset, no NIST.
- **Prediction:** a timsTOF top-1 gain of 1–3 points for `offset_isotope` over `retrained`; little change on other instruments. Formula accuracy, not MRR, is measured here; C1/C2/C3 MRR are not.
- **Verdict:** _(fill after execution)_

## Arms
`recorded` (exp_099's frozen hypotheses), `retrained` (same features, retrained here: the noise control), `offset`, `isotope`, `offset_isotope`. The arm is chosen on the CALIBRATION role by top-1 on timsTOF molecules (`selection_scope`; falls back to all molecules if fewer than `min_selection_molecules` are timsTOF), ties to the simpler arm, then reported once on the REPORT role with a paired bootstrap against `recorded` and `retrained`.

## Run instructions
Run after the PR merges and `casmi26-code` republishes. Colab CPU High-RAM, Run All. A proposer reads the chosen hypotheses only when its CONFIG sets `use_formula_v2` True.

Credits: J's exp_099/109/110 work.
'''

HEADER_123 = f'''# exp_123 — Scaled Qwen generator (aggressive plan)
- **exp_id:** exp_123 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** exp_105's generator was under-trained (20k steps x 16 on 418k structures, under one pass, validation loss still falling, L1 recall 6.4%). Training the same model and conditioning on every allowed pool structure plus 1M mined-edit virtual structures, with a 4x wider LoRA, batch 64 and a 30 h budget, lifts true-input (L1) recall of absent answers to 25%+ and the deployable L3 above exp_101's ~10%.
- **Idea link:** idea_196 (this scale-up); idea_170 / exp_105; idea_188 / exp_121; {RUNBOOK}
- **Inputs / Upstream:** the exp_099 benchmark and exp_100 judge (workflow pointers); exp_121's virtual structures (`mined_edits` pointer); the Qwen3-0.6B snapshot exp_105 used (`external/qwen3_06b_snapshot`, its recorded commit; no download). `use_formula_v2` False keeps exp_099's formula hypotheses so only the generator changes.
- **Outputs:** `ckpts/exp_123/v1/<stamp>/`: `exp123_stage1_checkpoint.pt` (resume point), `exp123_stage1_best.pt`, `exp123_stage2.pt`, stage files (`proposals.parquet`, `proposers.json`, `evaluation.json`, `complete.json`: the shared stage contract), `exp123_metrics.json`, `exp123_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab **G4** (RTX PRO 6000, 96 GB), High-RAM. Stage 1 is a time budget, not a step count: 30 h of training steps, checkpointed every 30 min. **Kill check at 12 h:** L1 recall on 100 calibration-role absent molecules (64 samples each); below 10% the run stops with KILLED_AT_CHECK and writes no proposals. Stage 2: 3000 steps with early stopping (~20–40 min). Ladder: 600 molecules x 3 levels x 256 samples, about 2–5 h (exp_105 L3 took 2.3 s/molecule at 64 samples). Total about 34–38 h over two or more Colab sessions. Good: `stage1_hours` 8, `kill_check_hours` 4, `samples` 64; Better: 16 / 8 / 128; Best: 30 / 12 / 256. Unmeasured. A100 also works (bf16); L4/T4 too slow.
- **Dataset eligibility:** competition data, registered COCONUT through exp_099/100, J's own exp_100/121 outputs, and {QWEN_ELIGIBILITY}. No NIST data on our side of the gradient path.
- **Prediction:** L1 absent recall 0.15–0.30 (kill below 0.10), L3 0.06–0.12, report MRR@25 delta +0.005 to +0.02 with the leader kept. C2 (present) and C3 (absent) proxies and overall are printed per level; C1 is not measured.
- **Verdict:** _(fill after execution)_

## Resuming after a disconnect
Set `CONFIG["resume_run"]` to the run folder printed by cell 02 (for example `ckpts/exp_123/v1/20261119-0900`) and Run All. Stage 1 continues from `exp123_stage1_checkpoint.pt` with the optimiser, step, schedule and random state; nothing else in CONFIG may change. A run already killed at the check stays killed.

## Run instructions
Run after exp_121 has finished (its `mined_edits` pointer must exist) and after the PR merges and `casmi26-code` republishes. Colab G4 + High-RAM, Run All. Watch for the kill-check line around 12 h of training. When it finishes, run exp_107 v2 (Gate 1) and exp_120.

Credits: J's exp_099–105/121 work. {QWEN_CREDIT}
'''


def finish_cell(prefix, extra=''):
    return (f"# [cell 04] LOG & PERSIST\nMETRICS['elapsed_seconds'] = time.monotonic() - STARTED\n"
            f"sio.finish(OUT, CONFIG, METRICS, CASMI_CODE_INFO, prefix='{prefix}')\n"
            "print('[cell 04 done] elapsed minutes:', round(METRICS['elapsed_seconds'] / 60, 1), '| verdict:', METRICS['verdict'])\n"
            f"print('Download this executed notebook for review; benchmark MRR is not a leaderboard score.{extra}')\n")


def gate_v2():
    """exp_107 v2: the gate also reads exp_121 and exp_123; missing stages are reported, not fatal."""
    old, new = ROOT / 'notebooks/exp_107_class3-gate1.ipynb', ROOT / 'notebooks/exp_107_class3-gate1_v2.ipynb'
    if old.exists():
        subprocess.run(['git', 'mv', str(old), str(new)], check=True, cwd=ROOT)
    nb = json.loads(new.read_text(encoding='utf8'))
    cfg = json.loads((ROOT / 'configs/exp_107.yaml').read_text(encoding='utf8'))
    cfg.update(revision='v2', stages=ALL_STAGES, allow_missing_stages=True)
    header = ''.join(nb['cells'][0]['source'])
    if '## Changelog' not in header:
        header = header.replace('- **exp_id:** exp_107 · **Date:** 2026-11-12', f'- **exp_id:** exp_107 · **revision:** v2 · **Date:** {DATE}')
        header = header.replace('ckpts/exp_107/v1/YYYYMMDD-HHMM; metrics.json, stage artifacts, results.md',
                                'ckpts/exp_107/v2/YYYYMMDD-HHMM; `gate.json` and `gate_table.parquet` (class3_gate names, unchanged), '
                                '`exp107_metrics.json`, `exp107_results.md`')
        header += (f'\n## Changelog\n- v2 ({DATE}): gates the new proposers too: stages add `mined_edits` (exp_121) and `qwen_scaled` '
                   '(exp_123, deployable L3; L1/L2 are diagnostics); `allow_missing_stages` True so the gate runs on whatever has '
                   'finished and lists the rest; records renamed `exp107_*` (rules.md §1c). The gate rule is unchanged.\n'
                   '- v1 (2026-11-12): first version.\n')
    nb['cells'][0]['source'] = header.splitlines(True)
    nb['cells'][2]['source'] = ('# [cell 01] CONFIG\nimport os, sys, random, time\nCONFIG = ' + pprint.pformat(cfg, sort_dicts=False, width=105) +
        '\nSEED=CONFIG["seed"]\nrandom.seed(SEED)\nSTARTED=time.monotonic()\nprint("[cell 01 done]",CONFIG["exp_id"],CONFIG["tier"])\n').splitlines(True)
    nb['cells'][5]['source'] = ('# [cell 04] LOG & PERSIST\nMETRICS[\'elapsed_seconds\']=time.monotonic()-STARTED\n'
        "sio.finish(OUT,CONFIG,METRICS,CASMI_CODE_INFO,prefix='exp107')\n"
        'print(f"[cell 04 done] {CONFIG[\'exp_id\']} v2 finished in {METRICS[\'elapsed_seconds\']/60:.1f} min. Verdicts: {METRICS[\'verdicts\']}. '
        'Download the executed notebook for review; no leaderboard score is inferred.")\n').splitlines(True)
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['execution_count'] = None; c['outputs'] = []
    new.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf8')
    (ROOT / 'configs/exp_107.yaml').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf8')
    subprocess.run([sys.executable, str(ROOT / 'tools/casmi_code.py'), 'cell', str(new)], check=True, cwd=ROOT)
    print('Built', new)


def main():
    tree = ast.parse((ROOT / 'tools/build_reproduction_workflow.py').read_text(encoding='utf-8'))
    guard = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'GUARD' for t in n.targets))
    build('exp_120_class3-reach.ipynb', HEADER_120, CFG_120, colab_setup(guard, CPU_PINS, 'class3_reach', 1),
          "# [cell 03] Decompose where each absent-cohort answer is lost\n"
          "METRICS = class3_reach.run(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| stages used:', METRICS['stages_used'], '| missing:', METRICS['stages_missing'])\n",
          finish_cell('exp120'))
    build('exp_121_mined-edits.ipynb', HEADER_121, CFG_121, colab_setup(guard, CPU_PINS, 'mined_edits', 1),
          "# [cell 03] Mine the edit library, propose from judge relatives, write virtual structures, judge-evaluate\n"
          "METRICS = mined_edits.run(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| library:', METRICS.get('library'), '| virtual:', METRICS.get('virtual'))\n",
          finish_cell('exp121', ' Then start exp_123.'))
    build('exp_122_timstof-formula.ipynb', HEADER_122, CFG_122, colab_setup(guard, CPU_PINS, 'formula_v2', 1),
          "# [cell 03] Retrain the formula scorer in four arms, choose on calibration, report once\n"
          "METRICS = formula_v2.run(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| chosen arm:', METRICS['chosen_arm'], '| selected on:', METRICS['selection_scope'])\n",
          finish_cell('exp122'))
    build('exp_123_qwen-scaled-generator.ipynb', HEADER_123, CFG_123, colab_setup(guard, HF_PINS, 'qwen_scaled', 1),
          "# [cell 03] Stage 1 (time budget, checkpoints, 12 h kill check), stage 2, ladder, judge evaluation\n"
          "METRICS = qwen_scaled.run(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'])\n",
          finish_cell('exp123', ' Then run exp_107 v2 and exp_120.'))
    gate_v2()


if __name__ == '__main__':
    main()
