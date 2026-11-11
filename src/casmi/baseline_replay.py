"""Replay original outer layers from cached evidence, with control fidelity checks.

Author: J. Credited physical/consensus/prior code remains the supplied foreign resource.
Frozen inner engines are held fixed; these are outer-layer ablations only.
"""
from pathlib import Path
import ast
import contextlib
import importlib
import io as streamio
import os
import shutil
import sys
import time
import numpy as np
import pandas as pd
from . import sprint_io as io, baseline_audit as audit, baseline_diagnostics as bd

REVISION = 2


def physical_input(root, cfg):
    """Require original same-cohort evidence; never synthesize missing source ranks."""
    path = Path(cfg['physical_input']) if cfg.get('physical_input') else Path(root)/'e004_candidate_inputs.json'
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing original physical evidence: {path}. Recover e004_candidate_inputs.json '
            'from the completed 081 Kaggle Output, place it in MyDrive/casmi26/workflow/, '
            'and set CONFIG["physical_input"] to that path. Do not rerun 083 unchanged.')
    payload = io.read_json(path)
    for name in ['engine2', 'pubchem', 'base_tail', 'fusion_overflow']:
        if not isinstance(payload.get(name), dict):
            raise ValueError(f'Physical evidence lacks original {name} mapping')
    expected = set(pd.read_csv(Path(root)/'final.csv', dtype=str).molecule_id)
    mids = set().union(*(set(payload[k]) for k in ['engine2','pubchem','base_tail','fusion_overflow']))
    if mids != expected:
        raise ValueError('Physical evidence molecule IDs differ from the 081 cohort')
    return path


def require_physical(report, out, arm, expected):
    if arm == 'remove_physical':
        if report != {'status':'disabled in this experiment'}:
            raise ValueError('Physical removal did not explicitly disable its stage')
        return
    if not isinstance(report, dict) or report.get('error') or report.get('status') or report.get('time_budget_exceeded') or report.get('rows') != len(expected):
        raise ValueError(f'Physical replay failed or incomplete: {report}')
    audit_rows = pd.read_csv(Path(out)/'spectral_parallax_audit.csv', dtype={'molecule_id':str})
    if not audit_rows.molecule_id.is_unique or set(audit_rows.molecule_id) != set(expected):
        raise ValueError('Physical replay audit coverage differs')
    reasons = audit_rows.get('reason', pd.Series('', index=audit_rows.index)).fillna('').astype(str)
    if reasons.str.startswith('error:').any() or reasons.isin(['time_budget','not_processed']).any():
        raise ValueError('Physical replay contains per-molecule failures or skipped work')


def ensemble(public,ours,mode):
    a=public.set_index(['molecule_id','smiles']).copy();b=ours.set_index(['molecule_id','smiles']).reindex(a.index)
    if b.neural_score.isna().any():raise ValueError('Incomplete public/v80 alignment')
    def z(values):
        group=values.groupby(level=0)
        return (values-group.transform('mean'))/group.transform(lambda x:x.std(ddof=0)).clip(lower=1e-6)
    if mode=='public':a['neural_score']=z(a.neural_score)
    elif mode=='v80':a['neural_score']=z(b.neural_score)
    elif mode=='none':a['neural_score']=-a.baseline_rank.astype(float)
    else:a['neural_score']=.5*z(a.neural_score)+.5*z(b.neural_score)
    for col in ['neural_cos','neural_fp','neural_std']:
        if col in a and col in b:
            a[col]=b[col] if mode=='v80' else .5*a[col]+.5*b[col] if mode=='ensemble' else a[col]
    a['neural_ok']=a.neural_ok.astype(bool)&b.neural_ok.astype(bool)
    return a.reset_index()


def replay(root,out,cfg,arm='control'):
    """Recompute consensus, physical, prior, dedupe/backfill and mass rules in order."""
    root,out=Path(root).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    source = physical_input(root, cfg)
    expected = pd.read_csv(root/'final.csv', dtype=str).molecule_id.tolist()
    contract=dict(source=str(root.resolve()),arm=arm,config=cfg,revision=REVISION,
                  physical_input=str(source.resolve()))
    if (out/'replay.json').exists() and (out/'predictions.csv').exists():
        saved=io.read_json(out/'replay.json')
        if saved.get('contract')!=contract or not saved.get('complete'):
            raise ValueError('Replay cache is stale; use the new 083 v2 run directory, preserving v1')
        require_physical(saved.get('physical'),out,arm,expected)
        return pd.read_csv(out/'predictions.csv',dtype=str)
    raw=['frozen_candidate_evidence.parquet','effective_query_spectra.parquet','submission_baseline0465.csv']
    for name in raw:shutil.copy2(root/name,out/name)
    shutil.copy2(source,out/'e004_candidate_inputs.json')
    if (root/'outsider_neural_features.parquet').exists():shutil.copy2(root/'outsider_neural_features.parquet',out/'outsider_neural_features.parquet')
    code=out/'p2s_code';shutil.copytree(root/'helpers',code,dirs_exist_ok=True)
    shutil.copy2(root/'helpers'/'frag_rescore.py',out/'frag_rescore.py')
    inputs=out/'input';inputs.mkdir(exist_ok=True)
    shutil.copy2(root/'queries.parquet',inputs/'test.parquet')
    if (root/'candidates_lotus.parquet').exists():shutil.copy2(root/'candidates_lotus.parquet',inputs/'candidates_lotus.parquet')
    mode={'remove_public_neural':'v80','remove_v80_neural':'public','remove_neural':'none'}.get(arm,'ensemble')
    neural=ensemble(pd.read_parquet(root/'neural_public.parquet'),pd.read_parquet(root/'neural_ours.parquet'),mode)
    io.write_frame(out/'neural_candidate_features.parquet',neural)
    ns={'__name__':'__main__'};old_cwd=Path.cwd();old_path=list(sys.path)
    try:
        # Load original definitions without running their model stages/session path detection.
        audit.execute(4,ns)
        # Reuse the original reference's imports, including its retained runtime checks.
        for node in ast.parse(''.join(audit.cells()[5]['source'])).body:
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                if any(word in ast.unparse(node) for word in ['matplotlib','IPython']):continue
                exec(compile(ast.Module(body=[node],type_ignores=[]),'original_session_imports','exec'),ns)
        ns.update(os=os,sys=sys,np=np,pd=pd,Path=Path,time=time,shutil=shutil,
            ROOT=out.resolve(),CODE=code.resolve(),INPUT=inputs.resolve(),COMP=inputs.resolve(),
            NB_T0=time.time(),IS_RERUN=True,RUN_PIPELINE=True,SHOW=False,
            SAMPLE_IDS=pd.read_csv(root/'final.csv',dtype=str).molecule_id.tolist(),
            tiles=lambda *a,**k:None,note=lambda *a,**k:None,minutes=lambda v:str(v),
            BLUE='blue',RED='red',YELLOW='yellow',VIOLET='violet')
        os.chdir(out);sys.path[:0]=[str(code.resolve()),str(out.resolve())]
        for name in ['consensus','ranking','submission','parallax_physical','frag_rescore']:
            sys.modules.pop(name,None)
        audit.execute(12,ns);audit.execute(13,ns)
        ns.update(PIPELINE_DONE=True,NEURAL_OK=True,OUTSIDERS_OK=(root/'outsider_neural_features.parquet').exists())
        if arm=='remove_physical':ns['PHYSICAL']=False
        if arm=='remove_mass':ns['MASS_ON']=False
        if arm=='remove_documentation':ns['POP_W']=0.
        if arm=='remove_natural_product':ns['NP_W']=0.
        if arm=='remove_spectral_prior':ns['SPEC_W']=0.
        ok,report,moves=ns['build_consensus']()
        if not ok:raise ValueError('Original consensus replay failed')
        ns.update(CONSENSUS_OK=True,REPORT=report,MOVES=moves)
        ns['SUBMITTED']=ns['choose_and_submit']()
        shutil.copy2(out/'submission.csv',out/'submission_control_V2.csv')
        audit.execute(15,ns)
        try:
            require_physical(ns.get('PARALLAX_DIAGNOSTICS'),out,arm,expected)
        except (ValueError, FileNotFoundError):
            io.write_json(out/'replay_failure.json',dict(complete=False,physical=ns.get('PARALLAX_DIAGNOSTICS')))
            raise
        audit.execute(19,ns)
        # Substitute exact candidate prior lookups recorded by 081; do not rescan external data.
        tree=ast.parse(''.join(audit.cells()[20]['source']))
        definitions=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.Import,ast.ImportFrom,ast.Assign))]
        # Execute original top-level statements, replacing only the data loader definition.
        priors=io.read_json(root/'priors.json')
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name=='_load_pop_prior':
                ns[node.name]=lambda *args:tuple(priors[k] for k in ['pop','spectral','natural_product'])
            else:exec(compile(ast.Module(body=[node],type_ignores=[]),'original_outer_merge','exec'),ns)
        audit.execute(22,ns)
        frame=pd.read_csv(out/'submission.csv',dtype=str)
        frame.to_csv(out/'predictions.csv',index=False)
        io.write_json(out/'replay.json',dict(contract=contract,complete=True,
            physical=ns.get('PARALLAX_DIAGNOSTICS'),merge=ns.get('MERGE_REPORT'),mass=ns.get('MASS_REPORT')))
        return frame
    finally:os.chdir(old_cwd);sys.path[:]=old_path


def ablations(path,out,cfg):
    root,labels=bd.evidence(path);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    control=replay(root,out/'control',cfg)
    expected=pd.read_csv(root/'final.csv',dtype=str)
    if not control.equals(expected):
        a=bd.per_molecule(control,labels);b=bd.per_molecule(expected,labels)
        bd.save_report(out,'replay_fidelity',dict(verdict='REPLAY_MISMATCH',
            note='No ablation conclusion is valid until cached control reproduces the captured final lists.'),
            [('replayed',a),('captured',b)])
        raise ValueError('Control replay differs from 081; inspect replay_fidelity report before using ablations')
    arms={'control':control}
    from tqdm.auto import tqdm
    for name in tqdm(cfg['ablations'],desc='Replay selected outer components',miniters=5,maxinterval=20):
        arms[name]=replay(root,out/name,cfg,name)
    report=bd.compare_rankings(arms,labels,out,cfg)
    report.update(control_fidelity=True,scope='Outer-layer removals only; frozen inner engines and retrieval held fixed.')
    io.write_json(out/'comparison.json',report)
    return report
