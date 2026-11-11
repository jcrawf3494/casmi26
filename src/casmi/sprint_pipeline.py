"""Notebook orchestration for exp_072–079; no hidden labels or network in inference."""
from __future__ import annotations
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from . import sprint_data as sd, sprint_io as sio, sprint_train as st, sprint_fusion as sf


def resolve(base,value):
    p=Path(value)
    return p if p.is_absolute() else Path(base)/p


def training_inputs(cfg,paths,out):
    cache=resolve(paths.WORK,cfg['cache']);pool=resolve(paths.WORK,cfg['pool'])
    if cfg.get('stage_local'):
        from .sprint_runtime import stage
        scratch=Path(paths.SCRATCH)/Path(out).parents[1].name/Path(out).parent.name/Path(out).name
        for source,name in [(cache,'cache'),(pool,'pool')]:
            stage(source,scratch/name,name)
        cache=scratch/'cache';pool=scratch/'pool'
    cache=sd.Cache(cache)
    if cfg.get('preload_cache_gib',0):cache.preload(cfg['preload_cache_gib'])
    return cache,sd.Pool(pool)


def train_pair(cfg,paths,out):
    import torch
    torch.set_float32_matmul_precision('highest')
    cache,pool=training_inputs(cfg,paths,out)
    queries=pd.read_parquet(resolve(paths.WORK,cfg['queries']))
    from .sprint_runtime import preflight
    preflight(cache,pool,queries,cfg,out)
    tier=cfg.get('tier')
    if len(set(cfg['seeds']))!=len(cfg['seeds']):raise ValueError('seeds must be distinct')
    if tier in ('Best','Better') and set(cfg['backbones'])!={'compact','qwen'}:
        raise ValueError('paired accuracy experiment requires both compact and qwen')
    if tier=='Best' and (len(cfg['seeds'])<2 or cfg['model']['steps']<40000):
        raise ValueError('Best requires two seeds and >=40k steps per backbone')
    if tier=='Better' and (len(cfg['seeds'])!=1 or cfg['model']['steps']<40000):
        raise ValueError('Better requires one seed and >=40k steps per backbone')
    if tier=='Good' and cfg['model']['steps']>100:
        raise ValueError('Good is a <=100-step wiring test; set the model budget explicitly')
    cal=queries[queries.role=='calibration'];results={}
    train_keys=sorted(cache.mol.loc[cache.mol.role.eq('train'),'key'])
    negatives=st.negative_pools(cache,pool,train_keys,cfg['model']['negative_pool'])
    for backbone in cfg['backbones']:
        for seed in cfg['seeds']:
            name=f'{backbone}_{seed}';mcfg=dict(cfg['model'],seed=seed,smoke=tier=='Good')
            folder=Path(out)/name
            result=st.fit(cache,pool,mcfg,backbone,folder,calibration=cal,negative_cache=negatives)
            model,_=st.load_model(folder)
            scores=st.score_model(model,cache,pool,queries,mcfg)
            sio.write_frame(folder/'scores.parquet',scores)
            result['report']=st.metrics(scores,queries[queries.role=='report']);results[name]=result
            del model
            if torch.cuda.is_available():torch.cuda.empty_cache()
    sio.write_frame(Path(out)/'queries.parquet',queries)
    sio.write_json(Path(out)/'pair_results.json',results)
    return dict(verdict='TRAINED_EVALUATED',models=results,cache=str(cache.folder),pool=str(pool.folder))


def load_evidence(cfg,paths):
    pair=resolve(paths.WORK,cfg['pair_run']);tables={};scopes={};folders={}
    queries=pd.read_parquet(pair/'queries.parquet')
    for folder in sorted(pair.iterdir()):
        if (folder/'scores.parquet').exists():
            tables[folder.name]=pd.read_parquet(folder/'scores.parquet')
            scopes[folder.name]=sio.read_json(folder/'training_scope.json');folders[folder.name]=str(folder)
    for name,record in cfg.get('additional_evidence',{}).items():
        # Existing 046/050 or external pipeline evidence is imported with explicit columns and scope.
        frame=pd.read_parquet(resolve(paths.WORK,record['scores'])).rename(columns=record.get('columns',{}))
        frame['molecule_id']=frame.molecule_id.astype(str)
        tables[name]=frame[['molecule_id','candidate_key','smiles','score']]
        scopes[name]=sio.read_json(resolve(paths.WORK,record['scope'])) if record.get('scope') else {}
    if cfg.get('legacy_ranker'):
        cache=sd.Cache(resolve(paths.WORK,cfg['cache']));pool=sd.Pool(resolve(paths.WORK,cfg['pool']))
        tables['ranker_b']=sf.legacy_ranker_scores(cache,pool,queries,resolve(paths.WORK,cfg['legacy_ranker']))
        scope=cfg.get('legacy_scope');scopes['ranker_b']=sio.read_json(resolve(paths.WORK,scope)) if scope else {}
    if cfg.get('forward_package'):
        from .sprint_existing import forward_inverse
        cache=sd.Cache(resolve(paths.WORK,cfg['cache']));pool=sd.Pool(resolve(paths.WORK,cfg['pool']))
        old=forward_inverse(cache,pool,queries,resolve(paths.WORK,cfg['forward_package']),
            resolve(paths.WORK,cfg['forward_evidence_out']),cfg['seed'])
        for name,frame in old.items():
            tables[name]=frame
            scope=cfg.get('forward_scope');scopes[name]=sio.read_json(resolve(paths.WORK,scope)) if scope else {}
    return queries,tables,scopes,folders


def comparison(cfg,paths,out):
    queries,tables,scopes,folders=load_evidence(cfg,paths)
    summary=sf.compare(tables,queries,scopes,out,cfg)
    sio.write_json(Path(out)/'model_folders.json',folders)
    return dict(verdict='COMPARISON_COMPLETE',models=summary,
        note='Unknown/full-refit public model exposure is diagnostic, not clean validation.')


def selection(cfg,paths,out):
    queries,tables,scopes,folders=load_evidence(cfg,paths)
    frozen={}
    if cfg.get('legacy_ranker'):
        frozen['ranker_b']=dict(kind='ranker_b',source=str(resolve(paths.WORK,cfg['legacy_ranker'])))
    if cfg.get('forward_package'):
        for name in ['final046','forward050','fragment_coverage']:
            frozen[name]=dict(kind=name,source=str(resolve(paths.WORK,cfg['forward_package'])))
    eligible={n:t for n,t in tables.items() if n in folders or n in frozen}
    record=sf.select(eligible,queries,scopes,out,cfg)
    record['source_models']=folders;record['frozen_models']=frozen
    sio.write_json(Path(out)/'selection.json',record)
    return record


def refit(cfg,paths,out,code):
    selected=sio.read_json(resolve(paths.WORK,cfg['selection_run'])/'selection.json')
    cache,pool=training_inputs(cfg,paths,out)
    if not cache.info['full_input']:raise ValueError('production refit refuses smoke/subsample cache')
    folders={}
    for name in selected['selected_models']:
        if name in selected.get('frozen_models',{}):
            folders[name]=selected['frozen_models'][name]
            continue
        source=Path(selected['source_models'][name]);old=sio.read_json(source/'config.json')
        result=sio.read_json(source/'result.json');steps=result['best_step']
        if steps<1:raise ValueError('no calibrated training duration')
        old.pop('backbone',None);old.pop('refit_steps',None)
        folder=Path(out)/name
        st.fit(cache,pool,old,name.rsplit('_',1)[0],folder,refit_steps=steps);folders[name]=str(folder)
    package=sf.package(selected,folders,pool.folder,Path(out)/'package',code)
    return dict(verdict='REFIT_PACKAGED',package=str(package),selected_models=selected['selected_models'],
        validation='Production models include former report identities; use development results only.')


class QueryCache:
    """Minimal label-free equivalent of Cache for fresh Kaggle test spectra."""
    def __init__(self,frame,cfg):
        xs=[];ms=[];rows=[]
        for r in frame.to_dict('records'):
            try:x,m,mass=sd.encode(r,cfg)
            except (ValueError,TypeError):continue
            rows.append(dict(key=str(r['molecule_id']),neutral_mass=mass));xs.append(x);ms.append(m)
        self.x=np.array(xs,np.float32);self.meta=np.array(ms,np.float32)
        self.spec=pd.DataFrame(rows,columns=['key','neutral_mass'])
        self.groups={k:g.index.to_numpy() for k,g in self.spec.groupby('key',sort=True)}

    def spectra(self,ids):return self.x[list(ids)],self.meta[list(ids)]


def infer_package(package,test_path,cfg,out):
    """Fresh label-free inference; same score function and fixed fusion as development."""
    from .metric import smiles_to_inchikey14
    from .submission import validate
    from . import sprint_inference as si
    package=Path(package);selection=sio.read_json(package/'selection.json');pool=sd.Pool(package/'pool')
    columns=['molecule_id','precursor_mz','adduct','ms2_mzs','ms2_normalized_intensities',
             'collision_energy_ev','instrument_type','ionization_mode']
    import pyarrow.parquet as pq
    available=pq.ParquetFile(test_path).schema_arrow.names
    test=pd.read_parquet(test_path,columns=[c for c in columns if c in available])
    test['molecule_id']=test.molecule_id.astype(str)
    if cfg.get('_smoke_molecules'):
        ids=sorted(test.molecule_id.unique())[:cfg['_smoke_molecules']]
        test=test[test.molecule_id.isin(ids)].copy()
    expected=set(test.molecule_id);tables={}
    if not expected:raise ValueError('Test input contains no molecules')
    kinds=sio.read_json(package/'model_types.json') if (package/'model_types.json').exists() else {}
    neural=[n for n in selection['selected_models'] if kinds.get(n,'neural')=='neural']
    tables=si.score_neural(package,neural,pool,test,cfg,QueryCache,out)
    for name in selection['selected_models']:
        if name in tables:continue
        if kinds.get(name) in ['ranker_b','final046','forward050','fragment_coverage']:
            # Older architectures consume the same float32 reconstructed raw spectra.
            any_cfg=sio.read_json(package/'query_config.json')
            cache=QueryCache(test,any_cfg)
            qs=[]
            for k,ids in cache.groups.items():
                vals=cache.spec.loc[ids,'neutral_mass'].dropna()
                qs.append(dict(molecule_id=k,neutral_mass=float(vals.median()) if len(vals) else float('nan'),role='hidden'))
            qframe=pd.DataFrame(qs)
            if kinds[name]=='ranker_b':tables[name]=sf.legacy_ranker_scores(cache,pool,qframe,package/name)
            else:
                from .sprint_existing import forward_inverse
                old=forward_inverse(cache,pool,qframe,package/name,Path(out)/'old_evidence')
                tables[name]=old[name]
            continue
        raise ValueError(f'Unsupported production model type: {name}')
    tables=si.reconcile(tables,out)
    fused=sf.blend(tables,selection['weights']);rows=[]
    baseline=pd.read_csv(cfg['baseline_csv'],dtype={'molecule_id':str}).set_index('molecule_id') if cfg.get('baseline_csv') else None
    challenger_ids=set(fused.molecule_id)
    final_scores=fused
    if baseline is not None:
        if not baseline.index.is_unique or set(baseline.index)!=expected:
            raise ValueError('Baseline and current test molecule IDs differ')
        baseline_rows=[]
        for mid in sorted(expected):
            for i,smi in enumerate(str(baseline.loc[mid,'smiles']).split(';')):
                baseline_rows.append(dict(molecule_id=mid,candidate_key=smiles_to_inchikey14(smi),smiles=smi,score=-float(i)))
        base=pd.DataFrame(baseline_rows)
        weight=cfg['challenger_weight']
        if not 0<=weight<=1:raise ValueError('challenger_weight must be between zero and one')
        # One global merge is equivalent to the per-molecule merge, avoiding repeated scans.
        final_scores=sf.blend({'baseline':base,'challenger':fused},
                             {'baseline':1-weight,'challenger':weight})
    grouped={mid:g.sort_values(['score','candidate_key'],ascending=[False,True],kind='stable')
             for mid,g in final_scores.groupby('molecule_id',sort=False)}
    fallback=[]
    for mid in sorted(expected):
        frame=grouped.get(mid)
        choices=frame.smiles.tolist() if frame is not None else []
        if baseline is not None and (mid not in challenger_ids or cfg['challenger_weight']==0):
            choices=str(baseline.loc[mid,'smiles']).split(';')
        seen=set();final=[]
        for smi in choices:
            key=smiles_to_inchikey14(smi)
            if key and key not in seen:seen.add(key);final.append(smi)
            if len(final)==25:break
        fill_count=0
        if len(final)<25:
            # Deterministic pool filler; never use answers or test labels.
            for smi in pool.frame.smiles:
                key=smiles_to_inchikey14(smi)
                if key and key not in seen:seen.add(key);final.append(smi);fill_count+=1
                if len(final)==25:break
        if len(final)!=25:raise ValueError('pool has fewer than 25 distinct valid structures')
        fallback.append(dict(molecule_id=mid,challenger_empty=mid not in challenger_ids,pool_fillers=fill_count))
        rows.append(dict(molecule_id=mid,smiles=';'.join(final)))
    Path(out).mkdir(parents=True,exist_ok=True)
    path=Path(out)/'submission.csv';temp=path.with_name('submission.pending.csv')
    pd.DataFrame(rows).to_csv(temp,index=False);validate(str(temp),expected)
    temp.replace(path)
    sio.write_frame(Path(out)/'candidate_scores.parquet',fused)
    sio.write_frame(Path(out)/'fallbacks.parquet',pd.DataFrame(fallback))
    return dict(verdict='READY_FOR_SCORING',molecules=len(rows),challenger_weight=cfg['challenger_weight'])


def infer_with_baseline(cfg,paths,package,test_path,out):
    """Recompute the baseline on the SAME hidden queries; never load visible predictions."""
    if cfg.get('baseline_csv'):
        raise ValueError('baseline_csv is internal; recompute the baseline on current hidden queries')
    if cfg.get('predicted_lb') is None:
        raise ValueError('record a pre-submission predicted_lb after reviewing the development results')
    if cfg.get('include_public_baseline'):
        from . import sprint_baseline as baseline
        input_root=Path(paths.WORK).parent/'input'
        manifests=sorted(input_root.rglob('resolved_assets.json'))
        if len(manifests)!=1:raise ValueError('attach the reviewed baseline asset manifest')
        bc=dict(cfg,asset_manifest=str(manifests[0]),baseline_mode='reproduce')
        record=baseline.run(bc,Path(out)/'baseline',input_root,paths.WORK)
        if record['verdict']!='READY_FOR_SCORING':
            if record['verdict']=='SETUP_ONLY' and cfg.get('visible_smoke_molecules',0):
                smoke=infer_package(package,test_path,dict(cfg,baseline_csv=None,
                    _smoke_molecules=cfg['visible_smoke_molecules']),Path(out)/'challenger_smoke')
                record['challenger_smoke']=smoke
                print('Visible production-model smoke passed; root submission remains the baseline setup placeholder.',flush=True)
            return record
        source=Path(paths.WORK)/'submission.csv';target=Path(out)/'baseline_current_hidden.csv'
        shutil.copy2(source,target);cfg=dict(cfg,baseline_csv=str(target))
    result=infer_package(package,test_path,cfg,paths.WORK)
    sio.write_json(Path(out)/'submission_manifest.json',dict(result=result,config=cfg,public_lb=None))
    return result
