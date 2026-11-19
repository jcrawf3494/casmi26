"""Run the supplied public reference with preserved attribution and stage evidence.

The foreign reference is kept verbatim as a resource. Its inherited integrity
checks are part of that executed upstream notebook, not new project artifact checks.
"""
from __future__ import annotations
import ast
import json
import os
import shutil
import time
from pathlib import Path
from . import sprint_io as sio

REFERENCE = Path(__file__).parent/'resources'/'gold_apex_supplied.ipynb'


def input_inventory(root):
    root=Path(root)
    markers=['ATTRIBUTION.md','pc_lsid.npy','panel.parquet','natural_products.parquet',
             'final_model.pt','config_used.json','candidates_lotus.parquet']
    return {m:[str(p) for p in sorted(root.rglob(m))] for m in markers}


def prepare_sources(cfg,out):
    """Compatibility entry point; exp_072 v2 uses the explicit preparation/readiness stages."""
    from . import sprint_assets
    sprint_assets.prepare_sources(cfg,out)
    return sio.read_json(Path(out)/'resolved_assets.json')['assets']


_LEGACY_MANYLINUX={'manylinux2014':17,'manylinux2010':12,'manylinux1':5}


def glibc_platforms(platforms):
    """Add every older manylinux tag a manylinux_2_N target runs (PEP 600: glibc is backward
    compatible). pip already accepts e.g. manylinux2010 wheels for a manylinux2014 target."""
    import re
    out=list(platforms)
    for platform in platforms:
        match=re.fullmatch(r'manylinux_2_(\d+)_(\w+)',platform)
        prefix,_,arch=platform.partition('_')
        glibc=int(match[1]) if match else _LEGACY_MANYLINUX.get(prefix)
        if match:arch=match[2]
        if glibc is not None:
            out+=[f'manylinux_2_{minor}_{arch}' for minor in range(glibc,4,-1)]
            out+=[f'{name}_{arch}' for name,minor in _LEGACY_MANYLINUX.items() if minor<=glibc]
    return list(dict.fromkeys(out))


def download_wheels(out,requirements,*,python_version=None,platforms=None):
    """Stage binary wheels for an explicit Kaggle Python/Linux target, independent of Colab."""
    import subprocess
    import sys
    folder=Path(out)/'wheels';folder.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,'-m','pip','download','--only-binary=:all:','--dest',str(folder)]
    if python_version:
        if not platforms:raise ValueError('Explicit Kaggle Linux platforms are required with python_version')
        command+=['--python-version',python_version,'--implementation','cp']
        for platform in platforms or []:command+=['--platform',platform]
    subprocess.run(command+list(requirements),check=True)
    if python_version:
        from .sprint_assets import missing_linux_dependencies
        for _ in range(8):
            missing=missing_linux_dependencies(folder,requirements,python_version)
            if not missing:break
            print('Completing Kaggle Linux dependencies:',missing,flush=True)
            subprocess.run(command+list(requirements)+missing,check=True)
        else:raise ValueError('Kaggle wheel dependency closure incomplete')
    from packaging.requirements import Requirement
    from packaging.utils import parse_wheel_filename
    from packaging.tags import cpython_tags, compatible_tags
    supported=None
    if python_version:
        version=tuple(int(n) for n in python_version.split('.'))
        target=glibc_platforms(platforms)
        supported=set(cpython_tags(python_version=version,platforms=target))
        supported.update(compatible_tags(python_version=version,
            interpreter='cp'+''.join(python_version.split('.')),platforms=target))
    packages={};files=[]
    for path in sorted(folder.glob('*.whl')):
        name,version,_,tags=parse_wheel_filename(path.name)
        if supported is not None and not tags.intersection(supported):
            raise ValueError(f'Wheel is incompatible with Kaggle target: {path.name}')
        packages[name]=version;files.append(dict(name=path.name,bytes=path.stat().st_size))
    for text in requirements:
        req=Requirement(text)
        if req.name.lower().replace('_','-') not in packages or packages[req.name.lower().replace('_','-')] not in req.specifier:
            raise ValueError(f'Missing compatible required wheel: {text}')
    record=dict(ready=True,producer_python=sys.version,target_python=python_version,
                platforms=platforms,requirements=requirements,wheel_count=len(files),files=files,
                linux_dependencies_checked=bool(python_version))
    sio.write_json(Path(out)/'wheel_environment.json',record)
    print('Offline wheels ready:',len(files),'| target Python',python_version or sys.version.split()[0],flush=True)
    return record


def resolve_competition(root):
    choices=sorted(set(p.resolve().parent for p in Path(root).rglob('test.parquet')
                       if (p.parent/'sample_submission.csv').exists()))
    if len(choices)!=1:raise ValueError(f'Need exactly one competition input: {choices}')
    return choices[0]


def core43_stage(original,snapshot):
    """Opt-in (exp_116): route the frozen child through our runner, which copies the cell-43 list.

    The supplied stage machinery is otherwise untouched: same arguments, same process, same
    logging. Our runner executes every frozen cell unchanged and additionally copies the
    pre-fusion predictions aside, so one run yields both the earlier and the final leader.
    """
    runner=Path(__file__).with_name('leader_runner.py')
    def staged(args,log,name,quiet=None):
        args=list(args)
        if len(args)>1 and Path(str(args[1])).name=='runner.py':
            args[1]=str(runner);args=args+[str(snapshot)]
        return original(args,log,name,quiet)
    staged.casmi_core43=True
    return staged


def run(cfg,out,input_root,work):
    """Execute supplied cells with their original hidden-rerun decision intact."""
    from tqdm.auto import tqdm
    from rdkit import rdBase
    from .submission import validate
    if rdBase.rdkitVersion!='2026.03.3':raise RuntimeError('install pinned RDKit before baseline')
    out=Path(out);work=Path(work);out.mkdir(parents=True,exist_ok=True)
    manifest=sio.read_json(cfg['asset_manifest']);sio.require_assets(manifest)
    inventory=input_inventory(input_root)
    if not inventory['config_used.json']:
        raise FileNotFoundError('Attach popwenman/casmi26-scorer-train-v80 output; otherwise the ensemble silently falls back')
    sio.write_json(out/'inputs.json',inventory)
    nb=json.loads(REFERENCE.read_text(encoding='utf-8'));ns={'__name__':'__main__'}
    stage=[];t0=time.monotonic()
    force_full_visible=bool(cfg.get('force_full_visible'))
    rerun_env='KAGGLE_IS_COMPETITION_RERUN'
    previous_rerun_env=os.environ.get(rerun_env)
    forced=False
    try:
        for index,cell in enumerate(tqdm(nb['cells'],desc='Supplied baseline cells',miniters=5,maxinterval=20)):
            if cell['cell_type']!='code':continue
            source=''.join(cell['source'])
            # Optional visible smoke mode is explicitly recorded as a runtime-only deviation.
            if cfg['baseline_mode']=='smoke' and "COMMIT_MODE = 'fast'" in source:
                source=source.replace("COMMIT_MODE = 'fast'","COMMIT_MODE = 'smoke'",1)
            ast.parse(source);before=time.monotonic();exec(compile(source,f'upstream_cell_{index}','exec'),ns)
            # exp_125 only: one-stage ablations set the supplied configuration cell's own switches
            # right after it runs, before any stage reads them. Absent this key nothing changes.
            if cfg.get('config_overrides') and "VARIANT = 'CUSTOM'" in source:
                unknown=sorted(set(cfg['config_overrides'])-set(ns))
                if unknown:raise KeyError(f'config_overrides names switches the supplied cell does not define: {unknown}')
                ns.update(cfg['config_overrides'])
                print('Supplied configuration overridden:',cfg['config_overrides'],flush=True)
            # exp_116 only: wrap the supplied stage runner as soon as it is defined, so the
            # frozen child also copies its cell-43 list aside. Absent this key nothing changes.
            if cfg.get('core43_snapshot') and callable(ns.get('run_stage')) and not getattr(ns['run_stage'],'casmi_core43',False):
                ns['run_stage']=core43_stage(ns['run_stage'],cfg['core43_snapshot'])
            # Kaggle's scoring rerun already runs the supplied pipeline in full on the hidden
            # test, so forcing is a VISIBLE-run device only. Mutating a real rerun's namespace
            # and environment is an unnecessary deviation on the scored path (exp_113 v3).
            if index==5 and force_full_visible and not bool(ns.get('IS_RERUN')):
                forced=True
                ns['_CASMI_ACTUAL_RERUN']=False
                ns.update(IS_RERUN=True,RUN_PIPELINE=True,SHOW=False)
                # The frozen pipeline runs in a child process and repeats the run-mode check
                # from KAGGLE_IS_COMPETITION_RERUN, so the outer flag alone leaves it on the
                # 12-molecule fast path. The supplied run_stage copies os.environ into every
                # child, so set the marker here, after cell 5 recorded the real mode. Editing
                # MODULES['runner.py'] instead breaks the supplied source check (exp_113 v2).
                os.environ[rerun_env]='1'
            stage.append(dict(cell=index,seconds=time.monotonic()-before))
            sio.write_json(out/'stages.json',stage)
    finally:
        if previous_rerun_env is None:os.environ.pop(rerun_env,None)
        else:os.environ[rerun_env]=previous_rerun_env
        sio.write_json(out/'elapsed.json',dict(seconds=time.monotonic()-t0))
    real=bool(ns.get('PIPELINE_DONE'));hidden=bool(ns.get('_CASMI_ACTUAL_RERUN',ns.get('IS_RERUN')))
    for name in ['merge_report.json','spectral_parallax_report.json','provenance_tournament_report.json',
                 'neural_candidate_features.parquet','effective_query_spectra.parquet',
                 'execution_receipt.json','frozen_run_info.json']:
        if (work/name).exists():shutil.copy2(work/name,out/name)
    import pandas as pd
    comp=resolve_competition(input_root);expected=set(pd.read_parquet(comp/'test.parquet',columns=['molecule_id']).molecule_id.astype(str))
    result=work/'submission.csv'
    if not real:
        # Kaggle needs the named output in the commit to expose code submission.
        # The supplied source creates distinct dummy structures here; only the
        # hidden rerun produces real predictions. Preserve its launch contract.
        if result.exists():shutil.copy2(result,work/'setup_placeholder_preview.csv')
        return dict(verdict='SETUP_ONLY',hidden_rerun=hidden,source_score='reported 0.481; not our score')
    receipt_path=work/'execution_receipt.json'
    receipt=sio.read_json(receipt_path) if receipt_path.is_file() else {}
    processed=int(receipt.get('processed_molecules',-1))
    if forced:
        # The v1 regression: the child runner stayed on its 12-molecule fast path while the
        # outer namespace said otherwise. Only the forced visible run needs this receipt proof.
        if not receipt_path.is_file():raise RuntimeError('Baseline runner did not write execution_receipt.json')
        if processed!=len(expected):
            raise RuntimeError(f'Full-visible baseline stopped early: processed {processed} of {len(expected)} test molecules; '
                               'do not continue to edit scoring or use this CSV')
    frame=pd.read_csv(result,dtype=str,keep_default_na=False)
    if list(frame.columns)!=['molecule_id','smiles']:raise ValueError(f'Baseline CSV columns: {list(frame.columns)}')
    if not frame.molecule_id.is_unique:raise ValueError('Baseline CSV repeats a molecule_id')
    if set(frame.molecule_id)!=expected:
        raise ValueError(f'Baseline CSV covers {len(set(frame.molecule_id))} molecules against {len(expected)} test molecules')
    lengths=frame.smiles.str.split(';').map(len)
    short=int((~lengths.eq(25)).sum())
    if short:
        bad=frame.loc[~lengths.eq(25),['molecule_id']].copy();bad['slots']=lengths[~lengths.eq(25)].to_numpy()
        detail=(f'{short}/{len(frame)} rows; length_counts={lengths.value_counts().sort_index().to_dict()}; '
                f'first_bad={bad.head(8).to_dict("records")}')
        # A hidden-test molecule can legitimately leave the supplied pipeline short of
        # candidates; the visible format example never does. Record it on the scored path
        # instead of throwing away a real submission, and never pad the list (exp_113 v3).
        if not hidden:raise ValueError(f'Baseline output has incomplete lists: {detail}')
        print('Baseline short lists on the scored rerun:',detail,flush=True)
    if not hidden:
        # Strict per-row validation belongs to the visible run, where the format example's
        # chemistry is known. The caller audits and repairs the scored rerun's own CSV.
        validate(str(result),expected)
    verdict='READY_FOR_SCORING' if hidden else ('FULL_VISIBLE_READY' if forced else 'VISIBLE_SMOKE_ONLY')
    return dict(verdict=verdict,hidden_rerun=hidden,processed_molecules=int(len(expected)),
        receipt_processed=processed,full_visible_forced=forced,short_lists=short,
        source_score='reported 0.481; score this version on Kaggle',seconds=time.monotonic()-t0)


def score_receipt(api,kernel_ref,version,cfg,out):
    """Explicit notebook action after a successful commit; records submission, not a guessed score."""
    if not cfg.get('submit_baseline'):return dict(verdict='NOT_SUBMITTED')
    if cfg.get('predicted_lb') is None:raise ValueError('record predicted_lb before submitting')
    if not kernel_ref or not isinstance(version,int) or version<1:
        raise ValueError('choose the completed Kaggle kernel and integer version')
    receipt=api.competition_submit_code(file_name='submission.csv',message=cfg['submission_message'],
        competition=cfg['competition'],kernel=kernel_ref,kernel_version=version)
    sio.write_json(Path(out)/'submission_receipt.json',dict(receipt=str(receipt),kernel=kernel_ref,version=version,
        predicted_lb=cfg['predicted_lb'],public_lb=None))
    return receipt


def collect_score(api,competition,submission_ref,out):
    """Read the exact submission receipt; never infer a score from a notebook title."""
    response=api.competition_submissions(competition)
    items=getattr(response,'submissions',response)
    for item in items:
        ref=getattr(item,'ref',getattr(item,'id',getattr(item,'submission_id',None)))
        if str(ref)!=str(submission_ref):continue
        score=getattr(item,'public_score',getattr(item,'publicScore',None))
        record=dict(submission_ref=str(ref),status=str(getattr(item,'status','unknown')),
            public_lb=float(score) if score not in (None,'') else None)
        sio.write_json(Path(out)/'actual_score.json',record)
        return record
    raise ValueError('submission reference not found; read the receipt and use its exact ID')
