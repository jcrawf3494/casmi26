"""Author exp_099–111 (class 3 generator plan and Track A checks) from the project template.

Notebooks stay thin: each calls one function in src/casmi. Experiments execute only in notebooks.
Run: python tools/build_class3_notebooks.py
"""
from pathlib import Path
import copy
import json
import pprint
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATE = '2026-11-12'
RUNBOOK = 'docs/CLASS3_GENERATOR_RUNBOOK.md'
FRIGID_COMMIT = '5adba44b643e444b5b28e54645ce8dde11df2437'
BASE_PINS = ['rdkit==2026.03.3', 'tqdm==4.67.1', 'psutil']
HF_PINS = ['transformers==4.57.3', 'peft==0.17.1', 'huggingface-hub>=0.34,<1']


def cell(kind, text):
    out = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
    if kind == 'code':
        out.update(execution_count=None, outputs=[])
    return out


EVAL = dict(delta_grid=[0., 1., 2., 4., 8.], lambda_grid=[0., .5, 1.], bootstrap_draws=2000)
FRIGID = dict(frigid_commit=FRIGID_COMMIT, frigid_archive_url=f'https://github.com/coleygroup/FRIGID/archive/{FRIGID_COMMIT}.tar.gz',
    frigid_checkpoints_url='https://zenodo.org/records/23543494/files/frigid_pretrained_checkpoints.tar.gz',
    mist_checkpoint_url='https://zenodo.org/records/23303289/files/mist_msg_aug.ckpt',
    checkpoint_dir='external/frigid_checkpoints', frigid_python='3.10', uv_version='0.9.5',
    instrument_map={'tof': 'Q-ToF (LCMS)', 'tims': 'Q-ToF (LCMS)', 'other': 'Unknown (LCMS)'},
    max_spectra=4, subformula_ppm=15., mist_max_peaks=10, fp_threshold=.187, batch_size=16, softmax_temp=1.,
    randomness=10., n_required=10, max_attempts=100, hypotheses=3, molecules_limit=None, **EVAL)
FRIGID_CREDIT = ('FRIGID by the Coley group (coleygroup/FRIGID, Apache-2.0; checkpoints Zenodo 23543494, Apache-2.0) and MIST '
    '(coleygroup/MIST; encoder checkpoints Zenodo 23303289, MIT). Our driver, formula hypotheses and evaluation are our implementation.')
QWEN_CREDIT = 'Qwen Team official model https://huggingface.co/Qwen/Qwen3-0.6B (Apache-2.0); Transformers and PEFT authors provide the libraries.'

SPECS = [
 (99, 'class3-benchmark', 'A frozen benchmark that removes held-out structures from every candidate source measures class 3 recall without leakage, with a class-2-like control for damage.',
  dict(external_assets=['coconut', 'frigid'], cache='workflow/cache_v1', pool='workflow/pool_v1', train_path=None,
       molecules_per_role={'calibration': 300, 'report': 300}, absent_fraction=.5, relative_threshold=.7,
       frigid_exclusions_url=f'https://raw.githubusercontent.com/coleygroup/FRIGID/{FRIGID_COMMIT}/data/exclude_inchikeys.csv',
       element_bounds={'C': 60, 'H': 135, 'N': 12, 'O': 35, 'S': 4, 'P': 3, 'F': 5, 'Cl': 3, 'Br': 2}, formula_ppm=20., max_nodes=20000,
       max_train_candidates=256, formula_infer_candidates=4096, max_peaks=48, min_loss_da=1.5, max_loss_da=250., loss_tol_da=.005,
       max_loss_matches=6, null_offset_da=.5, formula_hidden=128, formula_lr=5e-4, formula_weight_decay=1e-4, formula_epochs=6,
       formula_batch=16, formula_train_molecules=6000, formula_top_k=5),
  'from casmi import class3_bench as experiment\nMETRICS=experiment.benchmark(CONFIG,paths,OUT)',
  'Colab CPU High-RAM ~1–3h (formula slates dominate); a GPU only speeds the small scorer. Good: molecules_per_role 100/100 and formula_train_molecules 1500; Better: 200/200 and 4000; Best: 300/300 and 6000. Recommend CPU High-RAM. Internet ON for the FRIGID exclusion list.', 'idea_164'),
 (100, 'class3-judge', 'The four identity-disjoint 076 development models give one shared, set-independent judge: baseline lists, predicted fingerprints and relatives for every proposer.',
  dict(external_assets=['coconut'], benchmark_run=None, pair_run=None, models=['compact_42', 'compact_1337', 'qwen_42', 'qwen_1337'],
       candidate_ppm=10., baseline_keep=200, relatives=50, relative_band_da=150., adaptation_molecules=4000),
  'from casmi import class3_judge as experiment\nMETRICS=experiment.judge(CONFIG,paths,OUT)',
  'Colab GPU High-RAM. CPU ~6–20h; T4 ~1–3h; L4 ~0.5–2h; A100 ~0.3–1h (provisional, 704k pool embeddings x4 models then per-molecule scoring). Good: adaptation_molecules 1000; Better: 2500; Best: 4000. Recommend L4 or A100.', 'idea_165'),
 (101, 'class3-edit-baseline', 'The exp_020 v2 one-edit operator applied to the shared judge relatives is the baseline every generator must beat on absent-cohort recall.',
  dict(external_assets=['coconut'], benchmark_run=None, judge_run=None, seeds=20, ppm=10., limit=1000, **EVAL),
  'from casmi import class3_proposers as experiment\nMETRICS=experiment.edit_baseline(CONFIG,paths,OUT)',
  'Colab CPU High-RAM ~1–4h (RDKit edits). GPU unnecessary. Good: seeds 5; Better: 10; Best: 20, same operator and ppm. Recommend CPU High-RAM.', 'idea_166'),
 (102, 'derivative-proposer', 'Natural-product derivative reactions at every site, depth 2 and mass-directed from judge relatives, reach class 3 answers the one-edit operator cannot.',
  dict(external_assets=['coconut'], benchmark_run=None, judge_run=None, seeds=20, ppm=10., depth=2, max_products=2000, limit=1000, **EVAL),
  'from casmi import class3_proposers as experiment\nMETRICS=experiment.derivative_proposer(CONFIG,paths,OUT)',
  'Colab CPU High-RAM ~1–6h (RDKit reactions; depth 2 dominates). Good: seeds 5, depth 1; Better: seeds 10, depth 2; Best: seeds 20, depth 2. Recommend CPU High-RAM.', 'idea_167'),
 (103, 'frigid-unchanged', 'FRIGID run unchanged, but fed our formula hypotheses instead of the true formula, shows how much class 3 recall a published de novo generator adds.',
  dict(external_assets=['coconut', 'frigid', 'mist_encoders'], benchmark_run=None, judge_run=None, levels=[1, 2, 3], **FRIGID),
  'from casmi import frigid_bridge as experiment\nMETRICS=experiment.frigid_unchanged(CONFIG,paths,OUT)',
  'Colab A100 High-RAM, internet ON (source archive, Zenodo checkpoints, venv). CPU infeasible; T4 not recommended; L4 ~10–30h; A100 ~5–15h for 600 molecules x 5 jobs (provisional, unmeasured). Good: molecules_limit 60 to measure runtime first; Better: 300; Best: None (all). Resumes per job via resume_run.', 'idea_168'),
 (104, 'frigid-encoder-adaptation', 'Adapting the MIST encoder to our spectra improves fingerprint quality and FRIGID recall over the unchanged encoder on identical molecules.',
  dict(external_assets=['coconut', 'frigid', 'mist_encoders'], benchmark_run=None, judge_run=None, frigid_run=None, levels=[2, 3],
       train_molecules=20000, validation_fraction=.05, finetune_strategy='ft-transformer', lr=5e-5, weight_decay=.01, steps=4000, batch=32,
       validate_every=250, **FRIGID),
  'from casmi import frigid_bridge as experiment\nMETRICS=experiment.frigid_adapted(CONFIG,paths,OUT)',
  'Colab A100 High-RAM, internet ON. CPU infeasible; L4 ~8–30h; A100 ~4–14h (fine-tune ~1–2h + generation, provisional). Good: train_molecules 4000, steps 1000, molecules_limit 60; Better: 10000/2000/300; Best: 20000/4000/None. Run after 103 with the same molecules_limit.', 'idea_169'),
 (105, 'qwen-lora-generator', 'Pretrained Qwen3-0.6B with LoRA, conditioned on a fingerprint prefix, the formula and a relative, generates class 3 answers; the three-level ladder locates where it fails.',
  dict(external_assets=['coconut', 'qwen3_06b'], benchmark_run=None, judge_run=None, model_id='Qwen/Qwen3-0.6B', model_revision='main',
       model_snapshot=None, model_dir='external/qwen3_06b_snapshot',
       provenance_working_assumption='J 2026-11-12: plan assumes Qwen, LoRA and FRIGID are cleared; host question drafted, NIST provenance still open',
       require_gpu=True, gradient_checkpointing=False, lora_rank=16, lora_alpha=32, lora_dropout=.05,
       lora_targets=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'], prefix_tokens=8, prefix_hidden=1024,
       coconut_structures=200000, max_smiles_chars=160, relative_band_da=100., relative_candidates=512, no_relative_rate=.3,
       stage1_validation=512, stage1_steps=20000, lr=2e-4, stage2_steps=3000, stage2_lr=5e-5, stage2_validation_fraction=.1,
       weight_decay=.01, batch=16, validate_every=500, temperature=1., top_p=.95, max_new_tokens=96, samples=64, min_samples=8,
       hypotheses=3, require_formula_match=True, levels=[1, 2, 3], molecules_limit=None, **EVAL),
  'from casmi import qwen_generator as experiment\nMETRICS=experiment.ladder(CONFIG,paths,OUT)',
  'Colab A100 High-RAM, internet ON (pinned Hugging Face snapshot). CPU infeasible; T4 ~20–60h; L4 ~8–24h; A100 ~3–10h (provisional). Good: stage1_steps 3000, stage2_steps 500, molecules_limit 60; Better: 10000/1500/300; Best: 20000/3000/None. Same molecules as 103/104.', 'idea_170'),
 (106, 'exp019-audit', 'A model-free audit of exp_019\'s data path finds whether its targets, tokenization or formula mask could have taught a decoder the metric\'s answers.',
  dict(external_data=False, external_assets=[], train_path=None, molecules=20000, max_len=256),
  'from casmi import exp019_audit as experiment\nMETRICS=experiment.run(CONFIG,paths,OUT)',
  'Colab CPU ~10–40min. GPU unnecessary. Good: molecules 2000; Better: 10000; Best: 20000. Competition data only. Recommend CPU.', 'idea_171'),
 (107, 'class3-gate1', 'Gate 1: on identical report molecules, a deployable proposer passes only if it beats the edit baseline on absent recall without ranking damage or a runtime overrun.',
  dict(external_assets=['coconut', 'frigid', 'mist_encoders', 'qwen3_06b'], benchmark_run=None, judge_run=None,
       stages=['edits', 'derivatives', 'frigid', 'frigid_adapted', 'qwen'], allow_missing_stages=False, reference_proposer='edit020',
       min_recall_gain=.02, max_rank1_lost_fraction=.01, max_seconds_per_molecule=20., **EVAL),
  'from casmi import class3_gate as experiment\nMETRICS=experiment.gate(CONFIG,paths,OUT)',
  'Colab CPU ~5–20min; GPU unnecessary. Good/Better/Best: identical gate. To gate a smaller set, list only finished stages in CONFIG["stages"] (or set allow_missing_stages True and the missing ones are reported).', 'idea_172'),
 (108, 'pool-key-hygiene', 'Salts and charges in pool or label SMILES may change metric keys; LargestFragmentChooser plus Uncharger measures how many keys move.',
  dict(external_assets=['coconut'], cache='workflow/cache_v1', pool='workflow/pool_v1', train_path=None),
  'from casmi import track_a_checks as experiment\nMETRICS=experiment.pool_hygiene(CONFIG,paths,OUT)',
  'Colab CPU ~5–30min (only salt/charge rows are recomputed). Good/Better/Best identical. Recommend CPU.', 'idea_173'),
 (109, 'mz-offset', 'Positive-mode m/z reads about 0.5 mDa high (host thread 743395); per-library residuals against true-formula assignments size the correction.',
  dict(external_data=False, external_assets=[], train_path=None, spectra_per_library=2000, max_subformulae=300000, match_ppm=10.,
       isotope_min_intensity=.05, isotope_tol_da=.003),
  'from casmi import track_a_checks as experiment\nMETRICS=experiment.mz_offset(CONFIG,paths,OUT)',
  'Colab CPU High-RAM ~10–40min. Good: spectra_per_library 300; Better: 1000; Best: 2000. Competition data only.', 'idea_174'),
 (110, 'isotope-satellites', 'If peak lists keep +1.003 Da satellites at about 1.07% per carbon, they carry carbon-count evidence for formula hypotheses.',
  dict(external_data=False, external_assets=[], train_path=None, spectra_per_library=2000, max_subformulae=300000, match_ppm=10.,
       isotope_min_intensity=.05, isotope_tol_da=.003),
  'from casmi import track_a_checks as experiment\nMETRICS=experiment.isotopes(CONFIG,paths,OUT)',
  'Colab CPU High-RAM ~15–60min (adds a label-free pass over test spectra). Good: 300; Better: 1000; Best: 2000 per library. Competition data only.', 'idea_175'),
 (111, 'off-database-structures', 'Counting NPAtlas structures in neither our pool nor PubChem sizes the share of natural products no retrieval list can contain.',
  dict(external_assets=['coconut', 'pubchem', 'npatlas'], pool='workflow/pool_v1', download_dir='external/npatlas',
       npatlas_url='https://www.npatlas.org/static/downloads/NPAtlas_download.tsv',
       pubchem_url='https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-InChI-Key.gz', pubchem_check=True),
  'from casmi import track_a_checks as experiment\nMETRICS=experiment.off_database(CONFIG,paths,OUT)',
  'Colab CPU, internet ON ~1–3h (streams the PubChem key file). Good: pubchem_check False (NPAtlas vs pool only, ~10min); Better/Best: True. Verify the NPAtlas URL and licence page before running.', 'idea_176'),
]

GPU = {100, 103, 104, 105}
EXTRA_PINS = {105: HF_PINS}


def main():
    template = json.loads((ROOT / 'notebooks/templates/exp_template.ipynb').read_text(encoding='utf8'))
    base = dict(revision='v1', runs_on='colab', seed=42, tier='Best', resume_run=None, external_data=True, cpu_threads=2)
    for number, slug, hypothesis, extra, body, runtime, idea in SPECS:
        exp = f'exp_{number:03d}'; cfg = dict(base, exp_id=exp); cfg.update(extra)
        credits = ["J's own exp_018/020/074/076 work and the shared judge described in " + RUNBOOK + '.']
        if 'frigid' in cfg['external_assets']:
            credits.append(FRIGID_CREDIT)
        if 'qwen3_06b' in cfg['external_assets']:
            credits.append(QWEN_CREDIT)
        if 'npatlas' in cfg['external_assets']:
            credits.append('The Natural Products Atlas (npatlas.org) and PubChem (NLM) supply the structure lists; counts only.')
        eligibility = ('competition data only.' if not cfg['external_data'] else
            'competition data plus registered assets ' + ', '.join(cfg['external_assets']) + ' (PROJECT_STATE §7). '
            'FRIGID/MIST and Qwen3-0.6B are used under J\'s 2026-11-12 working assumption that they are cleared; NIST gradient provenance '
            'and the host questions remain open (drafts in ' + RUNBOOK + ').')
        header = f'''# {exp} — {slug}
- **exp_id:** {exp} · **Date:** {DATE} · **Author:** J
- **Hypothesis:** {hypothesis}
- **Idea link:** {idea}; {RUNBOOK}
- **Inputs / Upstream:** See CONFIG and the runbook dependency graph. The 074 cache and pool and the 076 development checkpoints are read-only.
- **Outputs:** ckpts/{exp}/v1/YYYYMMDD-HHMM; metrics.json, stage artifacts, results.md and the executed-notebook archive.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** {runtime} {'GPU required.' if number in GPU else 'CPU task.'}
- **Dataset eligibility:** {eligibility}
- **Verdict:** _(fill after execution)_

Credits: {' '.join(credits)}

Read {RUNBOOK} first. Run all cells in order. A stage writes its completion pointer under workflow/class3 only after success; exact run paths can override it in CONFIG. Runtime estimates are unmeasured. Proxy MRR is not leaderboard score and no forecast is made. Benchmark C2/C3 labels are proxies (present/absent cohorts); C1 is not measured here.
'''
        config = ('# [cell 01] CONFIG\nimport os, sys, random, time\nCONFIG = ' + pprint.pformat(cfg, sort_dicts=False, width=105) +
            '\nSEED=CONFIG["seed"]\nrandom.seed(SEED)\nSTARTED=time.monotonic()\nprint("[cell 01 done]",CONFIG["exp_id"],CONFIG["tier"])\n')
        pins = BASE_PINS + EXTRA_PINS.get(number, [])
        guard = f'''# [cell 02] Setup and runtime contract
ON_COLAB = os.path.exists('/var/colab/hostname')            # file only Colab VMs have
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))  # env var only Kaggle sets
RUNTIME = 'kaggle' if ON_KAGGLE else 'colab' if ON_COLAB else 'local'
print(f"  runtime: {{RUNTIME}} (colab marker={{ON_COLAB}}, kaggle marker={{ON_KAGGLE}})")
assert RUNTIME == CONFIG['runs_on'], (
    f"{{CONFIG['exp_id']}} runs on {{CONFIG['runs_on']}} only, but this runtime is {{RUNTIME}} — "
    f"open it on {{CONFIG['runs_on']}} (rules.md §1.3a)")
from casmi import paths
assert paths.ENV == CONFIG['runs_on']
from pathlib import Path
import subprocess
subprocess.run([sys.executable,"-m","pip","install","-q",{", ".join(repr(p) for p in pins)}],check=True)
from casmi import external_pool as xp
POLICY=xp.check_external_policy(CONFIG, attached=None)
import numpy as np
import torch
from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3"
np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(CONFIG['cpu_threads'])
torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
torch.set_float32_matmul_precision('highest')
from casmi import sprint_io as sio
OUT=sio.start(CONFIG,paths,CASMI_CODE_INFO)
print("[cell 02 done]",sys.version,torch.__version__,rdBase.rdkitVersion,"cuda:",torch.cuda.is_available(),"outputs:",OUT)
'''
        finish = '''# [cell 04] LOG & PERSIST
METRICS['elapsed_seconds']=time.monotonic()-STARTED
sio.finish(OUT,CONFIG,METRICS,CASMI_CODE_INFO)
print(f"[cell 04 done] {CONFIG['exp_id']} finished in {METRICS['elapsed_seconds']/60:.1f} min. Download the executed notebook for review; no leaderboard score is inferred.")
'''
        nb = copy.deepcopy(template)
        nb['cells'] = [cell('markdown', header), cell('code', config), cell('code', guard),
            cell('code', '# [cell 03] Workflow\n' + body + '\nprint("[cell 03 done]",METRICS.get("verdict"))\n'), cell('code', finish)]
        target = ROOT / 'notebooks' / f'{exp}_{slug}.ipynb'
        target.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf8')
        (ROOT / 'configs' / f'{exp}.yaml').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf8')
        subprocess.run([sys.executable, str(ROOT / 'tools/casmi_code.py'), 'cell', str(target)], check=True, cwd=ROOT)
        print(target.name)


if __name__ == '__main__':
    main()
