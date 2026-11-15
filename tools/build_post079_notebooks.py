"""Author exp_087–097 from the project template; experiments execute only in notebooks."""
from pathlib import Path
import copy
import json
import pprint
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def cell(kind,text):
    result=dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
    if kind=='code':result.update(execution_count=None,outputs=[])
    return result


def main():
    template=json.loads((ROOT/'notebooks/templates/exp_template.ipynb').read_text(encoding='utf8'))
    base=dict(revision='v1',runs_on='colab',seed=42,tier='Best',resume_run=None,
        external_data=True,external_assets=['public_baseline','coconut'],cpu_threads=2,preload_cache_gib=8)
    model=dict(width=192,layers=4,heads=6,frequencies=16,dropout=.1,max_peaks=96,max_spectra=3,
        temperature=.1,steps=2000,validate_every=100,benchmark_steps=10,accumulate_molecules=4,
        negatives=8,negative_policy='hard',single_spectrum=False,lr=.0002,weight_decay=.01,grad_clip=1.,
        require_gpu=True,inference_batch=8,rerank_candidates=64,prefix_tokens_per_spectrum=8,
        training_universe='all_cache',candidate_ppm=10.,baseline_batch_fraction=.5,
        smiles_tokens=128,lora_rank=8,lora_alpha=16,gradient_checkpointing=True)
    requirements=['rdkit==2026.03.3','transformers==4.57.3','peft==0.17.1','lightgbm==4.6.0','nbformat==5.10.4','tqdm==4.67.1']
    wheel=dict(wheel_requirements=requirements,target_python='3.13',platforms=['manylinux_2_28_x86_64','manylinux_2_27_x86_64','manylinux_2_17_x86_64','manylinux2014_x86_64'])
    specs=[
      (87,'hard-benchmark','Scaffold-separated queries and reference exclusion expose losses hidden by the previous easy cohort.',
       dict(cache='workflow/cache_v1',pool='workflow/pool_v1',train_path=None,train_fraction=.8,calibration_end=.9,
            queries_per_role=dict(train=256,calibration=128,report=128),holdout_instruments=[],candidate_ppm=10.,batch_rows=32768,
            publish=True,dataset_slug='casmi26-hard-benchmark-v1'),
       'from casmi import post079_data as experiment\nMETRICS=experiment.benchmark(CONFIG,paths,OUT)\nfrom casmi import post079_workflow as workflow\nMETRICS["publication"]=workflow.publish_benchmark(CONFIG,paths,OUT)',
       'Colab CPU High-RAM ~1–4h; T4/L4/A100 same CPU task. Good: 128/64/64 query pilot; Better/Best: 256/128/128, same original spectra. Recommend CPU High-RAM. Cohort is bounded to keep 088 inside a Kaggle session; enlarge only after runtime measurement.',None),
      (88,'hard-baseline-replay','Running the complete baseline on the frozen cohort reveals mistakes and preserves candidate evidence for matched comparisons.',
       dict(runs_on='kaggle',external_assets=['public_baseline'],molecules=512,batch_rows=32768,capture_ppm=40.,
            identity_budget_per_source_query=64,alternative_adducts=['[M+H]+','[M-H]-','[M+Na]+','[M+K]+','[M+NH4]+','[M+Cl]-','[M+2H]2+']),
       'from casmi import post079_inference as transfer\nBENCH_ROOTS=sorted(p for p in INPUT.rglob("casmi26-hard-benchmark-v1") if p.is_dir())\nassert len(BENCH_ROOTS)==1, "Attach the processed 087 benchmark dataset"\nBENCHMARK=transfer.unpack(BENCH_ROOTS[0],OUT,"labels.parquet")\nCONFIG["prebuilt_input"]=str(BENCHMARK)\nfrom casmi import baseline_audit as audit\nMETRICS=audit.run(CONFIG,OUT,INPUT,paths.WORK)',
       'Kaggle GPU, internet OFF. CPU infeasible; T4 ~3–7h per 512-molecule cohort (provisional), L4 ~2–5h, A100 ~1–3h if available. Good: 087 pilot; Better/Best: full frozen cohort with identical fidelity. Recommend GPU; do not enlarge before measuring runtime.',
       ['casmi26-code','casmi26-baseline-source','casmi26-scorer-train-v80','casmi26-hard-benchmark-v1','enveda-casmi26-molecule-id-mass-spectra']),
      (89,'candidate-union-rescoring','Existing encoders may improve candidates outside their original mass-pool shortlist when every baseline candidate is scored.',
       dict(benchmark_run=None,pair_run=None,baseline_evidence='workflow/exp088_baseline_audit_evidence.zip',candidate_ppm=10.,existing_models=['compact_42','compact_1337','qwen_42','qwen_1337']),
       'from casmi import post079_workflow as experiment\nMETRICS=experiment.union(CONFIG,paths,OUT)',
       'Colab GPU + High-RAM. CPU ~8–30h; T4 ~2–8h; L4 ~1–4h; A100 ~0.5–3h, provisional. Good: frozen pilot cohort; Better/Best: complete benchmark, unchanged full candidate union. Recommend A100.',None),
      (90,'learned-evidence-control','A compact learned combination of mass, baseline and neural evidence may outperform fixed rank fusion.',
       dict(union_run=None,legacy_run=None,include_legacy=True,use_public_features=True,rounds=200,num_leaves=15,learning_rate=.03),
       'from casmi import post079_workflow as experiment\nMETRICS=experiment.evidence_ranker(CONFIG,paths,OUT)',
       'Colab CPU High-RAM ~5–45min; GPU adds little. Good/Better/Best: same full slates and 200-round control; recommend CPU. Imported baseline exposure makes this arm diagnostic.',None),
      (91,'attention-multispectrum-controls','Matched causal/bidirectional encoders and separate aggregation/negative ablations identify which training changes matter.',
       dict(stage='encoders',union_run=None,seeds=[42,1337],model=model,arms=[
           dict(name='qwen_causal_single_random',kind='qwen_causal',settings=dict(single_spectrum=True,negative_policy='random')),
           dict(name='qwen_bidir_single_random',kind='qwen_bidir',settings=dict(single_spectrum=True,negative_policy='random')),
           dict(name='compact_single_random',kind='compact',settings=dict(single_spectrum=True,negative_policy='random')),
           dict(name='compact_multi_random',kind='compact',settings=dict(negative_policy='random')),
           dict(name='compact_single_hard',kind='compact',settings=dict(single_spectrum=True)),
           dict(name='compact_multi_hard',kind='compact')]),
       'from casmi import post079_workflow as experiment\nMETRICS=experiment.train_suite(CONFIG,paths,OUT)',
       'Colab A100 High-RAM recommended. CPU infeasible; full suite T4 ~30–100h; L4 ~15–60h; A100 ~8–36h (provisional; resume across sessions). Good: one seed/500 steps (pilot); Better: one seed/2000 steps; Best: two seeds/2000 steps, matched arms. First 10 steps benchmark actual cost.',None),
      (92,'candidate-aware-compact','Joint attention between measured peaks and candidate fingerprint tokens improves same-formula discrimination.',
       dict(stage='cross',union_run=None,seeds=[42,1337],model=model,arms=[dict(name='compact_cross',kind='compact_cross')]),
       'from casmi import post079_workflow as experiment\nMETRICS=experiment.train_suite(CONFIG,paths,OUT)',
       'Colab GPU High-RAM. CPU infeasible; T4 ~8–30h; L4 ~4–15h; A100 ~2–8h (both seeds, provisional). Good: one seed/500 steps; Better: one seed/2000; Best: two seeds/2000, identical slates. Recommend A100.',None),
      (93,'pretrained-qwen-assets','Pinned official pretrained weights and offline wheels make the real pretrained experiment reproducible without submission downloads.',
       dict(external_assets=['qwen3_06b'],model_id='Qwen/Qwen3-0.6B',revision_name='main',nist_gradient_verified=False,provenance_evidence=[],**wheel),
       'from casmi import post079_workflow as experiment\nMETRICS=experiment.prepare_assets(CONFIG,paths,OUT)',
       'Colab CPU, internet ON ~5–30min after provenance clearance; GPU unnecessary. Good/Better/Best: identical official snapshot and Linux wheels. Default audits metadata only and reports MODEL_PROVENANCE_PENDING; full corpus provenance is not disclosed. See runbook before clearing the gate.',None),
      (94,'pretrained-qwen-ranking','Pretrained Qwen with numerical spectral prefix tokens and LoRA may resolve candidate ambiguities better than a frozen pretrained control and the compact cross encoder.',
       dict(stage='pretrained',union_run=None,assets_run=None,external_assets=['public_baseline','coconut','qwen3_06b'],seeds=[42,1337],
            model=dict(model,steps=2000,lr=.0001,inference_batch=4),arms=[dict(name='qwen_frozen',kind='pretrained_frozen'),dict(name='qwen_lora',kind='pretrained_lora')]),
       'from casmi import post079_workflow as experiment\nMETRICS=experiment.train_suite(CONFIG,paths,OUT)',
       'Colab A100 High-RAM recommended. CPU infeasible; T4 ~20–80h; L4 ~10–40h; A100 ~6–24h for both arms/seeds (provisional). Good: one seed/500 steps; Better: one seed/2000; Best: two seeds/2000. No quantization or free-form generation; resume checkpoints across sessions.',None),
      (95,'frozen-selection','Calibration-selected model/blend choices should show a positive paired report effect before production refit.',
       dict(union_run=None,evidence_run=None,encoders_run=None,cross_run=None,pretrained_run=None,
            stages=['evidence','encoders','cross','pretrained'],challenger_weights=[.1,.25,.5],bootstrap_draws=2000,minimum_gain=.005),
       'from casmi import post079_selection as experiment\nMETRICS=experiment.select(CONFIG,paths,OUT)',
       'Colab CPU ~5–30min; GPU unnecessary. Good/Better/Best: same frozen selection grid and paired bootstrap; recommend CPU. Missing stages fail clearly. To conclude an explicitly smaller experiment, list only its completed stages in CONFIG.',None),
      (96,'production-refit-package','Refitting only the frozen selected model and preserving shortlist generation yields a deployable combination without report-set tuning.',
       dict(selection_run=None,transformer_package=None,publish=True,dataset_slug='casmi26-post079-selected-v1',**wheel),
       'from casmi import post079_selection as experiment\nMETRICS=experiment.refit(CONFIG,paths,OUT)\nfrom casmi import post079_workflow as workflow\nMETRICS["publication"]=workflow.publish_package(CONFIG,paths,OUT)',
       'Colab A100 High-RAM for challenger refit: T4 ~4–30h, L4 ~2–15h, A100 ~1–8h, provisional; baseline-only CPU ~10–30min packaging. Good/Better/Best retain the exact calibration-selected duration; hardware changes speed only. Publishes a PRIVATE versioned dataset; wait for processing.',None),
      (97,'verified-offline-inference','Enforcing full-cohort scorer completion and recording final rank changes proves whether the selected model participates in submission decisions.',
       dict(runs_on='kaggle',external_assets=['public_baseline','coconut','qwen3_06b'],package_dataset='casmi26-post079-selected-v1',predicted_lb=.481,
            candidate_ppm=10.,maximum_seconds=32400,gpu_devices=[0,1],expected_models=['compact_42','compact_1337','qwen_42','qwen_1337']),
       'from casmi import post079_inference as experiment\nMETRICS=experiment.run(CONFIG,paths,OUT)',
       'Kaggle 2×T4, internet OFF, full visible replay before scoring. CPU infeasible; 2×T4 provisional 3–8h; other Kaggle GPUs depend on availability. Good/Better/Best: identical predictions; no accuracy-reducing runtime tier. Recommend 2×T4, target <6h; do not submit if the measured full run approaches 9h.',
       ['casmi26-code','casmi26-baseline-source','casmi26-scorer-train-v80','casmi26-post079-selected-v1','enveda-casmi26-molecule-id-mass-spectra']),
      (98,'legacy-forward-inverse-evidence','Our strongest earlier inverse and forward fragment models may supply complementary evidence on the exact new candidate shortlists.',
       dict(union_run=None,forward_package=None,rerank_candidates=64),
       'from casmi import post079_workflow as experiment\nMETRICS=experiment.legacy_evidence(CONFIG,paths,OUT)',
       'Colab A100 High-RAM recommended. CPU ~10–40h; T4 ~4–16h; L4 ~2–8h; A100 ~1–5h, provisional. Good/Better/Best use identical saved 046/050 weights and the same 64-candidate shortlist. This additional branch runs after 089 and before 090; old-model exposure is diagnostic.',None)]
    for number,slug,hypothesis,extra,body,runtime,attachments in specs:
        exp=f'exp_{number:03d}';cfg=dict(base,exp_id=exp,**{k:v for k,v in extra.items() if k not in base})
        cfg.update(extra)
        # Copy the template's document metadata; all execution remains thin orchestration.
        nb=copy.deepcopy(template)
        header=f'''# {exp} — {slug}
- **exp_id:** {exp} · **Date:** 2026-11-11 · **Author:** J
- **Hypothesis:** {hypothesis}
- **Idea link:** idea_{number+65}; docs/POST079_EXPERIMENT_RUNBOOK.md
- **Inputs / Upstream:** See CONFIG and runbook dependency graph; original 074 cache, 076 development checkpoints and 078 production package remain read-only.
- **Outputs:** ckpts/{exp}/v1/YYYYMMDD-HHMM; metrics, durable artifacts, results.md and executed-notebook archive.
- **Runs on:** {cfg['runs_on']}
- **Attach on Kaggle:** {', '.join(attachments) if attachments else 'none'}
- **Runtime plan:** {runtime}
- **Dataset eligibility:** competition data; COCONUT registered; public baseline under J's recorded v9 working assumption and this requested continuation. Official Qwen Apache-2.0 license verified; no-NIST gradient provenance remains pending. No new weights loaded before clearance.
- **Verdict:** _(fill after execution)_

Credits: J's own exp_046/050/070/071/076–086 work; supplied Gold Apex lineage by popwenman, dmitriigluzdov, sanpier, baidalinadilzhan and romanrozen as detailed in docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md and preserved upstream notebook. New ranking code is our implementation. Qwen Team official model: https://huggingface.co/Qwen/Qwen3-0.6B ; Transformers and PEFT authors provide model/adapter libraries.

Read docs/POST079_EXPERIMENT_RUNBOOK.md first. Run all cells in order. Completion pointers are written only after success; exact paths can override them in CONFIG. Runtime estimates are unmeasured. Proxy MRR is not leaderboard score. C1 may be absent; unavailable classes are reported with n=0. Upstream public-model exposure stays explicit.
'''
        config='# [cell 01] CONFIG\nimport os, sys, random, time\nCONFIG = '+pprint.pformat(cfg,sort_dicts=False,width=105)+'\nSEED=CONFIG["seed"]\nrandom.seed(SEED)\nSTARTED=time.monotonic()\nprint("[cell 01 done]",CONFIG["exp_id"],CONFIG["tier"])\n'
        guard='''# [cell 02] Setup and runtime contract
ON_COLAB = os.path.exists('/var/colab/hostname')            # file only Colab VMs have
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))  # env var only Kaggle sets
RUNTIME = 'kaggle' if ON_KAGGLE else 'colab' if ON_COLAB else 'local'
print(f"  runtime: {RUNTIME} (colab marker={ON_COLAB}, kaggle marker={ON_KAGGLE})")
assert RUNTIME == CONFIG['runs_on'], (
    f"{CONFIG['exp_id']} runs on {CONFIG['runs_on']} only, but this runtime is {RUNTIME} — "
    f"open it on {CONFIG['runs_on']} (rules.md §1.3a)")
from casmi import paths
assert paths.ENV == CONFIG['runs_on']
from pathlib import Path
import subprocess
'''
        if attachments:
            guard+='''INPUT=Path(paths.WORK).parent/"input"
import zipfile
for archive_path in INPUT.rglob('wheels.zip'):
    WHEEL_TARGET=Path(paths.SCRATCH)/'post079_wheels'
    WHEEL_TARGET.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            if member.filename.endswith('.whl'):
                (WHEEL_TARGET/Path(member.filename).name).write_bytes(archive.read(member))
WHEEL_DIRS=sorted(set(str(p.parent) for p in INPUT.rglob("*.whl")))
WHEEL_DIRS+=sorted(set(str(p.parent) for p in Path(paths.SCRATCH).rglob("*.whl")))
assert WHEEL_DIRS, "Attach the 072 source wheels or 096 package wheels"
COMMAND=[sys.executable,"-m","pip","install","--no-index"]
for directory in WHEEL_DIRS: COMMAND += ["--find-links",directory]
'''
            install=['rdkit==2026.03.3','transformers==4.57.3','lightgbm==4.6.0']
            if number==97:install+=['peft==0.17.1']
            guard+='subprocess.run(COMMAND+'+repr(install)+',check=True)\n'
        else:
            guard+='subprocess.run([sys.executable,"-m","pip","install","-q","rdkit==2026.03.3","transformers==4.57.3","peft==0.17.1","lightgbm==4.6.0","huggingface-hub>=0.34,<1"],check=True)\n'
        guard+='''from casmi import external_pool as xp
POLICY=xp.check_external_policy(CONFIG, attached=xp.kaggle_attached() if CONFIG['runs_on']=='kaggle' else None)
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
print("[cell 02 done]",sys.version,torch.__version__,rdBase.rdkitVersion,"outputs:",OUT)
'''
        finish='''# [cell 04] LOG & PERSIST
METRICS['elapsed_seconds']=time.monotonic()-STARTED
sio.finish(OUT,CONFIG,METRICS,CASMI_CODE_INFO)
print("[cell 04 done] Download the executed notebook for review; no leaderboard score is inferred.")
'''
        nb['cells']=[cell('markdown',header),cell('code',config),cell('code',guard),
            cell('code','# [cell 03] Workflow\n'+body+'\nprint("[cell 03 done]",METRICS.get("verdict"))\n'),cell('code',finish)]
        target=ROOT/'notebooks'/f'{exp}_{slug}.ipynb'
        target.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
        (ROOT/'configs'/f'{exp}.yaml').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
        cmd=[sys.executable,str(ROOT/'tools/casmi_code.py'),'cell',str(target)]
        if attachments:cmd+=['--attach']+attachments
        subprocess.run(cmd,check=True,cwd=ROOT)
        print(target.name)


if __name__=='__main__':main()

