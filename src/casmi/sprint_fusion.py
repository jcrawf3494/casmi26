"""Candidate comparison, provenance-aware calibration, selection and packaging."""
from __future__ import annotations
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from . import sprint_io as sio
from . import sprint_train as st


def check_scores(frame):
    required={'molecule_id','candidate_key','smiles','score'}
    if required-set(frame):raise ValueError(f'missing score columns {required-set(frame)}')
    if frame.duplicated(['molecule_id','candidate_key']).any():raise ValueError('duplicate metric identities')
    if len(frame) and not np.isfinite(frame.score).all():raise ValueError('nonfinite scores')
    from .metric import smiles_to_inchikey14
    if any(smiles_to_inchikey14(s)!=k for s,k in zip(frame.smiles,frame.candidate_key)):
        raise ValueError('candidate key differs from official metric')


def clean_scope(scope,queries):
    return (not scope.get('production_refit',False) and not scope.get('smoke',False) and
            set(queries.answer_key)<=set(scope.get('excluded_keys',[])))


def blend(tables,weights):
    """Union candidates, zero reciprocal-rank contribution for missing evidence."""
    all_rows=[]
    for name,frame in tables.items():
        check_scores(frame)
        f=frame[['molecule_id','candidate_key','smiles','score']].copy()
        f=f.sort_values(['molecule_id','score','candidate_key'],ascending=[True,False,True])
        ranks=f.groupby('molecule_id',sort=False).cumcount()+1
        f['score']=float(weights.get(name,0))/(3+ranks)
        all_rows.append(f)
    merged=pd.concat(all_rows,ignore_index=True)
    return merged.groupby(['molecule_id','candidate_key'],sort=True).agg(smiles=('smiles','first'),score=('score','sum')).reset_index()


def compare(tables,queries,scopes,out,cfg):
    """Diagnostic contaminated models are retained in reports, never eligible for selection."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True);summary={};per=[]
    for name,frame in tables.items():
        check_scores(frame);clean=clean_scope(scopes.get(name,{}),queries)
        if set(frame.molecule_id)-set(queries.molecule_id):
            raise ValueError(f'{name} scores a different query cohort; regenerate common-query evidence')
        summary[name]=dict(metrics=st.metrics(frame,queries),validation_status='clean' if clean else 'diagnostic_exposure_unknown_or_seen')
        p=st.per_query(frame,queries);p['model']=name;per.append(p)
    sio.write_frame(out/'per_molecule_failures.parquet',pd.concat(per,ignore_index=True))
    # Candidate rows show disagreements as well as reach; absent evidence remains NaN.
    union=None
    for name,frame in tables.items():
        f=frame[['molecule_id','candidate_key','smiles','score']].rename(columns={'score':name})
        union=f if union is None else union.merge(f.drop(columns='smiles'),on=['molecule_id','candidate_key'],how='outer',validate='one_to_one')
    sio.write_frame(out/'candidate_comparison.parquet',union)
    sio.write_json(out/'comparison.json',summary)
    return summary


def select(tables,queries,scopes,out,cfg):
    """Select weights on calibration ONLY; evaluate frozen choice on report once."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    names=[n for n in sorted(tables) if clean_scope(scopes.get(n,{}),queries)]
    if not names:raise ValueError('no clean upstream model; do not train/select on memorized public panels')
    cal=queries[queries.role=='calibration'];report=queries[queries.role=='report']
    if not len(cal) or not len(report) or set(cal.molecule_id)&set(report.molecule_id):raise ValueError('invalid calibration/report split')
    candidates=[{n:float(n==name) for n in names} for name in names]
    candidates += [{n:1/len(names) for n in names}]
    # Small, declared grid prevents hundreds of report-driven tweaks.
    for i,a in enumerate(names):
        for b in names[i+1:]:
            for w in cfg['blend_grid']:candidates.append({n:(w if n==a else 1-w if n==b else 0) for n in names})
    rows=[];winner=None;best=-1
    for weights in candidates:
        frame=blend({n:tables[n] for n in names},weights)
        score=st.metrics(frame,cal)['all']['mrr25'];rows.append(dict(weights=weights,calibration_mrr=score))
        if score>best:best=score;winner=weights
    frozen=blend({n:tables[n] for n in names},winner)
    best_single=max(names,key=lambda n:st.metrics(tables[n],cal)['all']['mrr25'])
    delta=st.paired(frozen,tables[best_single],report,seed=cfg['seed'],draws=cfg['bootstrap_draws'])
    record=dict(weights=winner,best_single=best_single,calibration_mrr=best,
        report=st.metrics(frozen,report),paired_report=delta,grid=rows,
        selected_models=[n for n,w in winner.items() if w>0],
        verdict='BLEND_SUPPORTED' if delta['delta']>=cfg['minimum_gain'] and delta['ci95'][0]>0 else 'KEEP_BEST_SINGLE')
    if record['verdict']=='KEEP_BEST_SINGLE':record['weights']={n:float(n==best_single) for n in names};record['selected_models']=[best_single]
    sio.write_json(out/'selection.json',record);sio.write_frame(out/'frozen_report_scores.parquet',frozen)
    return record


def package(selection,models,pool_folder,output,code_info):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    kinds={}
    for name in selection['selected_models']:
        if isinstance(models[name],dict):
            entry=models[name];kinds[name]=entry['kind']
            shutil.copytree(entry['source'],output/name,dirs_exist_ok=True)
            continue
        source=Path(models[name]);scope=sio.read_json(source/'training_scope.json')
        if not scope.get('production_refit') or not (source/'production.pt').is_file():
            raise ValueError(f'{name} has not completed a production refit')
        target=output/name;target.mkdir(exist_ok=True)
        for file in ['production.pt','config.json','training_scope.json','result.json']:shutil.copy2(source/file,target/file)
        kinds[name]='neural'
    target=output/'pool';target.mkdir(exist_ok=True)
    for file in ['pool.parquet','fingerprints.npy']:shutil.copy2(Path(pool_folder)/file,target/file)
    sio.write_json(output/'selection.json',selection);sio.write_json(output/'code_version.json',code_info)
    sio.write_json(output/'model_types.json',kinds)
    sio.write_json(output/'query_config.json',dict(max_peaks=96,min_peaks=3))
    notice=Path(__file__).parent/'resources'/'ATTRIBUTION.md'
    if notice.exists():shutil.copy2(notice,output/'ATTRIBUTION.md')
    sio.write_json(output/'package.json',dict(models=selection['selected_models'],n_slots=25,
        rdkit='2026.03.3',source='exp_077',external_model_weights=False))
    return output


def legacy_ranker_scores(cache,pool,queries,folder):
    """Score identical windows with our existing exp_027/061 fingerprint component."""
    from types import SimpleNamespace
    from . import ranker_prod as rp
    from tqdm.auto import tqdm
    models,old_pool,meta=rp.load_dataset(folder,device='cpu');cfg=meta['config'];rows=[]
    for q in tqdm(queries.itertuples(index=False),total=len(queries),desc='Existing ranker-b evidence',miniters=5,maxinterval=20):
        spectra=[]
        for sr in cache.groups[q.molecule_id]:
            x,m=cache.spectra([sr]);x=x[0];valid=x[:,3]>0
            spectra.append(SimpleNamespace(ms2_mzs=x[valid,0],ms2_normalized_intensities=x[valid,1]**2,
                precursor_mz=float(m[0,0]*1000),adduct='[M+H]+'))
        embedding=rp.embed(models,spectra,q.neutral_mass,cfg,device='cpu')
        ids=pool.window(q.neutral_mass,10);fps=pool.fps(ids)
        scores=fps@embedding if np.asarray(embedding).ndim==1 else fps@np.asarray(embedding).mean(0)
        rows += [dict(molecule_id=q.molecule_id,candidate_key=pool.keys[i],smiles=pool.frame.smiles.iloc[i],score=float(s)) for i,s in zip(ids,scores)]
    return pd.DataFrame(rows)
