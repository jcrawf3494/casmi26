"""Authoring utility: generate thin notebooks from the project's notebook template."""
import copy
import json
import shutil
from pathlib import Path
import subprocess
import sys

SELECTED = None

ROOT=Path(__file__).resolve().parents[1]
TEMPLATE=json.loads((ROOT/'notebooks/templates/exp_template.ipynb').read_text(encoding='utf-8'))
CREDITS='''## Credits and scope
Author: J. Reproduction source: popwenman, *CASMI26 0482 Gold Apex V22*;
romanrozen, *From Peaks to Structures v9*; zz3t3rn41 Gold Apex V22; bgunshui
dual-scorer ensemble; busyaprime Variant M; Roman Tamrazov Spectral Parallax;
Alex Chilton leader-safe fusion; Saner Turhaner spectrum-candidate kit;
Dmitrii Gluzdov attributed assets/priors; Ahmed Berat Özer, canqiang,
prvsiyan, megayak and the upstream authors retained in the supplied reference.
Sources, roles, limitations and licences: `docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md`.
New training implementation is ours; no claim of originating the credited methods.
Upstream score 0.481 is author-reported, not a score of this workflow.
'''
GUARD='''# Runtime guard — rules.md §1.3a, copied verbatim from docs/ENV.md "Runtime contract". Only these two
# markers decide the platform: /kaggle/input exists on Colab too, and google.colab imports on Kaggle.
ON_COLAB = os.path.exists('/var/colab/hostname')            # file only Colab VMs have
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))  # env var only Kaggle sets
RUNTIME = 'kaggle' if ON_KAGGLE else 'colab' if ON_COLAB else 'local'
print(f"  runtime: {RUNTIME} (colab marker={ON_COLAB}, kaggle marker={ON_KAGGLE})")
assert RUNTIME == CONFIG['runs_on'], (
    f"{CONFIG['exp_id']} runs on {CONFIG['runs_on']} only, but this runtime is {RUNTIME} — "
    f"open it on {CONFIG['runs_on']} (rules.md §1.3a)")
from casmi import paths
assert paths.ENV == CONFIG['runs_on']
'''
MODEL=dict(width=192,layers=4,heads=6,dropout=.1,max_peaks=96,min_peaks=3,
    frequencies=16,min_wavelength=.02,max_wavelength=2000.,temperature=.1,
    batch_size=96,negatives=16,negative_pool=128,steps=40000,validate_every=1000,
    benchmark_steps=100,aux_weight=.5,lr=.0002,weight_decay=.01,grad_clip=1.,
    candidate_ppm=10.,spectra_limit=0,spectrum_batch=32,candidate_batch=256,require_gpu=True)


def code(text):return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.strip().splitlines(True))
def md(text):return dict(cell_type='markdown',metadata={},source=text.strip().splitlines(True))


def notebook(number,slug,hypothesis,body,cfg=None,kaggle=False,attach=(),runtime=None):
    if SELECTED is not None and number not in SELECTED:return
    eid=f'exp_{number:03d}';platform='kaggle' if kaggle else 'colab'
    config=dict(exp_id=eid,revision='v1',runs_on=platform,seed=42,tier='Best',resume_run=None,external_data=False,external_assets=[])
    config.update(cfg or {})
    revision=config['revision']
    date='2026-11-09' if number==76 and revision=='v2' else '2026-11-08'
    attachment=', '.join(['casmi26-code',*attach]) if kaggle else 'none'
    header=f'''# {eid} — {slug.replace('-',' ')}
- **exp_id:** {eid} · **Date:** {date} · **Author:** J
- **Hypothesis:** {hypothesis}
- **Idea link:** idea_140–145; docs/REPRODUCTION_TRANSFORMER_RUNBOOK.md
- **Inputs / Upstream:** exact CONFIG paths and versions; see runbook dependency graph.
- **Outputs:** ckpts/{eid}/{revision}/YYYYMMDD-HHMM; executed_experiments/{eid}/ results and notebook.
- **Dataset eligibility:** competition data (OK); declared external artifacts require asset-manifest review; no NIST.
- **Runs on:** {platform}
- **Attach on Kaggle:** {attachment}
- **Runtime plan:** {runtime or 'CPU 10–60 min; T4/L4/A100 10–60 min (CPU work; unmeasured). Good/Better/Best use identical data. Recommend CPU High-RAM.'}
- **GPU need:** {'T4 or better; Drive unavailable on Kaggle (technical exemption).' if kaggle else 'See runtime plan. Drive mounts in generated cell 00 before any work.'}
- **Verdict:** _(fill after execution)_
## Changelog
{('- v3 (2026-11-08): accepts J’s scoped v9 working assumption without changing provenance records; reuses prior wheels and publishes the 073 source package.' + chr(10)) if revision=='v3' else ''}
{('- v2 (2026-11-08): bundled factual pins replace the blank template; metadata-only asset checks, explicit Kaggle wheel target, readiness report and guarded publication.' + chr(10)) if number==72 and revision in ('v2','v3') else ''}
{('- v2 (2026-11-09): verified recovered 074 inputs; selective resumable staging, vectorized float32 reads, bounded RAM cache, cached validation and checkpoints before validation.' + chr(10)) if number==76 and revision=='v2' else ''}{{CHANGELOG_V1}}

{CREDITS}'''
    header=header.replace('{CHANGELOG_V1}','- v1 (2026-11-08): initial workflow; built, not executed on competition data.')
    if number==72:
        shutil.copy2(ROOT/'docs/PUBLIC_ASSET_REVIEW_2026-11-08.md',ROOT/'src/casmi/resources/PUBLIC_ASSET_REVIEW.md')
        header+='''\n## Preparation contract\nRun All on Colab **CPU**. V3 accepts J's documented v9 working assumption and publishes the private 073 source package by default. The original provenance caveat remains in its manifest. Use the newly published casmi26-code for both 072 and 073. No GPU, model loading or bulk public-dataset downloads.\nThe source records and exact pins are bundled; an untouched v1 Drive template is upgraded automatically.\nExisting edited records are preserved. Public metadata checks do not certify model eligibility.\nKaggle wheels target Python 3.13/Linux even if Colab uses a different Python version.\nThe final cell distinguishes preparation success from READY_FOR_073; current legacy-engine\nproducer questions remain documented. Optional publication skips an unready package and still archives the run.\nNo manual review checkbox or blank manifest is required to complete preparation.\nSource review: PUBLIC_ASSET_REVIEW.md in the output; repo docs/PUBLIC_ASSET_REVIEW_2026-11-08.md.\nMRR@25 and novelty-class metrics are not applicable: this notebook makes no predictions.\n'''
    cfgtext='# [cell 01] CONFIG — exact input paths are relative to casmi.paths.WORK unless absolute\n'
    cfgtext+='import os, sys, random\nfrom casmi import paths\nCONFIG = '+repr(config)+'\n'
    cfgtext+='SEED = CONFIG["seed"]\nrandom.seed(SEED)\nprint("[cell 01 done] CONFIG", CONFIG)\n'
    setup='# [cell 02] Setup and runtime contract\n'+GUARD
    if not kaggle:
        setup+='import subprocess\nsubprocess.run([sys.executable,"-m","pip","install","-q","rdkit==2026.03.3","transformers==4.57.3","tqdm==4.67.1","nbformat==5.10.4"], check=True)\n'
    if kaggle:
        setup+='from pathlib import Path\nimport subprocess\nWHEEL_DIRS = sorted(set(str(p.parent) for p in (Path(paths.WORK).parent/"input").rglob("*.whl")))\nassert WHEEL_DIRS, "Attach exp_072 Linux wheels / casmi26-wheels"\ncommand = [sys.executable,"-m","pip","install","--no-index"]\nfor directory in WHEEL_DIRS:\n    command += ["--find-links",directory]\nsubprocess.run(command+["rdkit==2026.03.3","transformers==4.57.3"],check=True)\n'
    setup+='from casmi import external_pool as xp\nPOLICY = xp.check_external_policy(CONFIG, attached=xp.kaggle_attached() if CONFIG["runs_on"]=="kaggle" else None)\n'
    setup+='import numpy as np\nimport torch\nfrom rdkit import rdBase\n'
    setup+='print("Environment", sys.version, torch.__version__, rdBase.rdkitVersion, "CUDA", torch.cuda.is_available())\n'
    setup+='assert rdBase.rdkitVersion == "2026.03.3"\nnp.random.seed(SEED)\ntorch.manual_seed(SEED)\n'
    setup+='torch.backends.cudnn.deterministic = True\ntorch.backends.cudnn.benchmark = False\n'
    setup+='from casmi import sprint_io as sio\nOUT = sio.start(CONFIG, paths, CASMI_CODE_INFO)\nprint("[cell 02 done] output", OUT, "code", CASMI_CODE_INFO)\n'
    cells=[md(header),copy.deepcopy(TEMPLATE['cells'][1]),code(cfgtext),code(setup)]
    for i,text in enumerate(body,3):cells.append(code(f'# [cell {i:02d}] Workflow stage\n'+text+f'\nprint("[cell {i:02d} done]")'))
    i=len(body)+3
    cells.append(code(f'# [cell {i:02d}] LOG & PERSIST\nsio.finish(OUT, CONFIG, METRICS, CASMI_CODE_INFO)\nprint("[cell {i:02d} done] Review and archive this executed notebook.")'))
    nb=copy.deepcopy(TEMPLATE);nb['cells']=cells
    suffix='' if revision=='v1' else '_'+revision
    name=f'{eid}_{slug}{suffix}.ipynb';path=ROOT/'notebooks'/name
    path.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    if revision in ('v2', 'v3'):
        previous=ROOT/'notebooks'/f'{eid}_{slug}{"_v2" if revision=="v3" else ""}.ipynb'
        if previous.exists():previous.unlink()
    (ROOT/'configs'/f'{eid}.yaml').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    args=[sys.executable,str(ROOT/'tools/casmi_code.py'),'cell',str(path)]
    if kaggle:
        args+=['--attach',*attach] if attach else []
    subprocess.run(args,check=True)


def main():
    import argparse
    global SELECTED
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only',type=int,nargs='+',help='Regenerate only these experiment IDs')
    args=parser.parse_args()
    SELECTED=set(args.only) if args.only else None
    notebook(72,'public-baseline-assets','Pinned public assets and the supplied source can be staged reproducibly without changing ranking.',[
        'from pathlib import Path\nfrom casmi import sprint_assets as assets\nPREPARATION = assets.prepare_sources(dict(CONFIG, asset_manifest=str(Path(paths.WORK)/CONFIG["asset_manifest"])),OUT)',
        'from casmi import sprint_baseline as baseline\nassets.reuse_wheels(Path(paths.WORK)/CONFIG["reuse_wheels_run"],OUT)\nWHEELS = baseline.download_wheels(OUT,CONFIG["wheel_requirements"],python_version=CONFIG["kaggle_python"],platforms=CONFIG["wheel_platforms"])',
        'METRICS = assets.finalize(OUT,WHEELS)\nprint("Ready for 073:",METRICS["ready_for_073"],"— see ATTACHMENTS.md in the output.")',
        'METRICS["publication"] = assets.publish_prepared(OUT,CONFIG["dataset_ref"]) if CONFIG["publish"] else dict(verdict="NOT_REQUESTED")\nprint("Publication:",METRICS["publication"]["verdict"])'],
        dict(revision='v3',accept_v9_working_assumption=True,reuse_wheels_run='ckpts/exp_072/v2/20261108-2132',external_data=True,external_assets=['public_baseline'],asset_manifest='workflow/public_assets.json',check_public_pins=True,request_timeout_seconds=30,
            kaggle_python='3.13',wheel_platforms=['manylinux_2_28_x86_64','manylinux_2_27_x86_64','manylinux_2_17_x86_64','manylinux2014_x86_64'],
            wheel_requirements=['rdkit==2026.03.3','transformers==4.57.3','nbformat==5.10.4','lightgbm==4.6.0','tqdm==4.67.1'],publish=True,dataset_ref='jcrawf1077/casmi26-baseline-source'),
        runtime='CPU only; approximately 5–30 min network/wheel preparation, unmeasured on Colab. T4/L4/A100 provide no benefit. No model or bulk-data download. Good/Better/Best use the same pinned preparation; there is no model-training budget. Recommend CPU; Best is the default.')
    notebook(73,'public-baseline-reproduction','The supplied public baseline reproduces a competitive score when its full hidden rerun and components execute.',[
        'from casmi import sprint_baseline as baseline\nfrom pathlib import Path\nINPUT = Path(paths.WORK).parent / "input"\nmanifest = sorted(INPUT.rglob("resolved_assets.json"))\nassert len(manifest)==1, "Attach exp_072 published source/manifest"\nCONFIG["asset_manifest"]=str(manifest[0])\nMETRICS=baseline.run(CONFIG,OUT,INPUT,paths.WORK)'],
        dict(external_data=True,external_assets=['public_baseline'],baseline_mode='reproduce',predicted_lb=.481,submit_baseline=False),True,
        ['casmi26-baseline-source','casmi26-wheels','casmi26-attributed-v4g-reproduction-assets','casmi26-pubchem-popularity-prior','casmi26-natural-product-panel-benchmark','casmi26-natural-product-knowledge-table','casmi-spectrum-model-v1','casmi26-fold-safe-fpnet','casmi26-lotus-candidates','casmi26-scorer-train-v80'],
        'CPU infeasible; T4 ~3–9h, L4 ~2–7h, A100 ~1–5h, unmeasured. Kaggle T4 recommended for source parity. Good: visible setup only; Better: visible smoke; Best: full hidden scoring rerun. Optional upstream stages have time guards; inspect logs.')
    notebook(74,'shared-spectral-cache','Float32 cached spectra and frozen identity/scaffold splits support fair model and retrieval comparisons.',[
        'from casmi import sprint_data as data\nfrom casmi.sprint_pipeline import resolve\nCACHE = resolve(paths.WORK,CONFIG["cache"])\ndata.prepare(paths.TRAIN_PARQUET,CACHE,CONFIG)\ncache=data.Cache(CACHE)',
        'POOL=resolve(paths.WORK,CONFIG["pool"])\nexternal=resolve(paths.WORK,CONFIG["external_pool"]) if CONFIG["external_pool"] else None\npool=data.build_pool(cache,external,POOL)\nqueries=data.queries(cache,pool,CONFIG)\nsio.write_frame(resolve(paths.WORK,CONFIG["queries"]),queries)\nMETRICS=dict(verdict="CACHE_READY",**cache.info,queries=len(queries),pool_rows=len(pool.frame))'],
        dict(cache='workflow/cache_v1',pool='workflow/pool_v1',queries='workflow/queries_v1.parquet',max_peaks=96,min_peaks=3,batch_rows=8192,max_input_rows=0,split_mode='identity',candidate_ppm=10.,queries_per_role=1000,external_pool='candidates/casmi26-ranker-b/ranker_pool.parquet',external_data=True,external_assets=['coconut']),
        runtime='CPU High-RAM ~2–8h preparation; T4/L4/A100 same CPU bottleneck. Good: max_input_rows=8192 for smoke only; Better/Best: all rows, identity/scaffold split respectively. Recommend CPU High-RAM; chunked resume.')
    shared=dict(external_data=True,external_assets=['coconut'],pair_run='SET_EXACT_EXP_076_RUN',cache='workflow/cache_v1',pool='workflow/pool_v1',
        additional_evidence={},legacy_ranker=None,legacy_scope=None,forward_package=None,forward_scope=None,forward_evidence_out='workflow/forward_evidence')
    notebook(75,'candidate-failure-report','A common candidate table distinguishes missing answers, screening losses, ranking losses and fusion regressions.',[
        'from casmi import sprint_pipeline as pipeline\nMETRICS=pipeline.comparison(CONFIG,paths,OUT)'],shared)
    notebook(76,'qwen-compact-training','A full-budget Qwen3 candidate ranker contributes useful ranking evidence compared with a matched bidirectional compact transformer.',[
        'from casmi import sprint_pipeline as pipeline, sprint_runtime\nassert sprint_runtime.REVISION >= 2, "Merge the 076 v2 PR and wait for casmi26-code publication first"\nMETRICS=pipeline.train_pair(CONFIG,paths,OUT)'],
        dict(revision='v2',preload_cache_gib=8,external_data=True,external_assets=['coconut'],cache='workflow/cache_v1',pool='workflow/pool_v1',queries='workflow/queries_v1.parquet',stage_local=True,backbones=['compact','qwen'],seeds=[42,1337],model=MODEL),
        runtime='CPU infeasible for accuracy runs; four full runs: T4 ~16–48h, L4 ~8–24h, A100 ~4–12h, unmeasured. Good: 100-step CPU/GPU wiring smoke only; Better: one seed each full 40k steps; Best: two seeds each full 40k. Recommend A100 High-RAM; float32 computation, no peak/candidate cuts. Benchmark 100 steps and include measured validation cost; estimates above remain provisional. V2 resumes each model independently, stages only required files, and saves training before validation plus every 15 minutes.')
    notebook(77,'evidence-selection','Calibration-selected complementary evidence improves report MRR without candidate deletion or upstream exposure leakage.',[
        'from casmi import sprint_pipeline as pipeline\nMETRICS=pipeline.selection(CONFIG,paths,OUT)'],
        dict(**shared,blend_grid=[.25,.5,.75],bootstrap_draws=2000,minimum_gain=.005))
    notebook(78,'production-refit-package','Refitting selected architectures on all development identities produces a deployable package with frozen fusion.',[
        'from casmi import sprint_pipeline as pipeline\nMETRICS=pipeline.refit(CONFIG,paths,OUT,CASMI_CODE_INFO)'],
        dict(stage_local=True,external_data=True,external_assets=['coconut'],selection_run='SET_EXACT_EXP_077_RUN',cache='workflow/cache_v1',pool='workflow/pool_v1'),
        runtime='CPU infeasible; per selected model T4 ~4–12h, L4 ~2–6h, A100 ~1–3h, unmeasured. Good: package parity only; Better/Best: full refit at selected calibration step, hardware only differs. Recommend A100; resume checkpoints every validation interval.')
    notebook(79,'winning-offline-inference','The frozen selected scorer combination improves the reproduced baseline on the hidden Kaggle evaluation.',[
        'from pathlib import Path\nfrom casmi import sprint_pipeline as pipeline\nINPUT=Path(paths.WORK).parent / "input"\npackages=sorted(INPUT.rglob("package.json"))\nassert len(packages)==1, "Attach exactly one exp_078 package"\ntests=sorted(INPUT.rglob("test.parquet"))\nassert len(tests)==1\nMETRICS=pipeline.infer_with_baseline(CONFIG,paths,packages[0].parent,tests[0],OUT)'],
        dict(challenger_weight=.25,include_public_baseline=True,baseline_csv=None,predicted_lb=None,external_data=True,external_assets=['public_baseline']),True,
        ['casmi26-transformer-winner','casmi26-wheels','casmi26-baseline-source','casmi26-attributed-v4g-reproduction-assets','casmi26-pubchem-popularity-prior','casmi26-natural-product-panel-benchmark','casmi26-natural-product-knowledge-table','casmi-spectrum-model-v1','casmi26-fold-safe-fpnet','casmi26-lotus-candidates','casmi26-scorer-train-v80'],
        'CPU ~1–6h; T4 ~0.5–3h; L4 ~0.3–2h; A100 ~0.2–1h, unmeasured. Good/Better/Best use full selected package. Recommend T4, benchmark visible run. Baseline CSV must be generated from the current hidden test in the same rerun; never attach visible-test predictions.')
    notebook(80,'publish-and-score','Explicit versioned publication and receipt capture establish an auditable Kaggle result.',[
        'from casmi.sprint_pipeline import resolve\nif CONFIG["publish"]:\n    sio.publish(resolve(paths.WORK,CONFIG["package"]),CONFIG["dataset_ref"],"CASMI26 selected transformer package")\nMETRICS=dict(verdict="PUBLICATION_REQUESTED" if CONFIG["publish"] else "REVIEW_ONLY")',
        'from casmi import sprint_baseline as baseline\nif CONFIG["submit_baseline"]:\n    from kaggle.api.kaggle_api_extended import KaggleApi\n    api=KaggleApi();api.authenticate()\n    baseline.score_receipt(api,CONFIG["kernel_ref"],CONFIG["kernel_version"],CONFIG,OUT)\nif CONFIG["submission_ref"]:\n    from kaggle.api.kaggle_api_extended import KaggleApi\n    api=KaggleApi();api.authenticate()\n    METRICS=baseline.collect_score(api,CONFIG["competition"],CONFIG["submission_ref"],OUT)\nprint("After score returns, archive receipt and update scored_notebooks.md at review.")'],
        dict(package='SET_EXACT_EXP_078_RUN/package',publish=False,dataset_ref='jcrawf1077/casmi26-transformer-winner',
        submit_baseline=False,submission_ref=None,kernel_ref='',kernel_version=None,predicted_lb=None,submission_message='exp_073 pinned supplied baseline reproduction',competition='enveda-CASMI26-molecule-id-mass-spectra'))


if __name__=='__main__':main()
