"""Notebook stages for candidate union, evidence ranking and controlled training."""
from pathlib import Path
import gc
import shutil
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from . import sprint_io as io, sprint_data as sd, sprint_train as old
from . import post079_data as data
from .metric import smiles_to_inchikey14


def union(cfg,paths,out):
    from . import baseline_diagnostics as bd
    # Preflight: every input this stage needs is resolved and checked before the first
    # expensive read, so a wrong path or an ambiguous run fails in seconds, not hours.
    b=data.require_files(data.upstream(cfg,paths,'benchmark'),
        ('benchmark.json','queries.parquet','molecules.parquet'),'benchmark_run')
    evidence_archive=data.require_input(paths.WORK,cfg['baseline_evidence'],'baseline_evidence','*.zip')
    pair=data.development_pair(cfg,paths,cfg['existing_models'])
    view=data.View(b)
    q=pd.read_parquet(b/'queries.parquet');pool=sd.Pool(view.record['pool'])
    root,labels=bd.evidence(evidence_archive)
    if set(labels.molecule_id)!=set(q.molecule_id):raise ValueError('088 evidence is from a different frozen benchmark')
    baseline=pd.read_csv(root/'final.csv',dtype=str)
    slates=data.candidate_union(q,pool,baseline,cfg)
    io.write_frame(Path(out)/'slates.parquet',slates)
    io.write_frame(Path(out)/'queries.parquet',q)
    shutil.copy2(root/'final.csv',Path(out)/'baseline.csv')
    io.write_frame(Path(out)/'slates.parquet',slates)
    tables={};scopes={};runtime=[]
    import torch,time
    from .post079_train import tensors
    for name in cfg['existing_models']:
        folder=pair/name;scope=io.read_json(folder/'training_scope.json')
        model,mcfg=old.load_model(folder);model.eval();device=next(model.parameters()).device;parts=[];started=time.monotonic()
        grouped={k:g for k,g in slates.groupby('molecule_id',sort=True)}
        target=Path(out)/name;target.mkdir(exist_ok=True)
        for row in tqdm(q.itertuples(),total=len(q),desc=f'{name} scores candidate union',miniters=5):
            dest=target/f'{row.molecule_id}.parquet'
            if dest.exists():parts.append(pd.read_parquet(dest));continue
            g=grouped[row.molecule_id];ids=view.groups[row.molecule_id];emb=[]
            with torch.inference_mode():
                for i in range(0,len(ids),mcfg['spectrum_batch']):
                    x,m=view.spectra(ids[i:i+mcfg['spectrum_batch']])
                    z,_=model.spectrum(torch.as_tensor(x,device=device),torch.as_tensor(m,device=device));emb.append(z)
                z=torch.cat(emb).mean(0,keepdim=True);values=[]
                for i in range(0,len(g),mcfg['candidate_batch']):
                    sub=g.iloc[i:i+mcfg['candidate_batch']]
                    fp=np.stack([np.unpackbits(sd.chemistry(s)[-1]).astype(np.float32) for s in sub.smiles])
                    values.extend(model.scores(z,torch.as_tensor(fp[None],device=device))[0].cpu().tolist())
            table=g[['molecule_id','candidate_key','smiles']].assign(score=values)
            io.write_frame(dest,table);parts.append(table)
        table=pd.concat(parts,ignore_index=True);data.audit_table(table,q,name)
        if len(table)!=len(slates):raise ValueError(f'{name}: incomplete full-union scoring')
        io.write_frame(target/'scores.parquet',table);io.write_json(target/'training_scope.json',scope)
        tables[name]=table;scopes[name]=data.exposure(scope,q)
        runtime.append(dict(model=name,molecules=len(q),candidate_rows=len(table),seconds=time.monotonic()-started,complete=True))
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    # Keep raw neural magnitudes and missing-evidence flags for a learned evidence combiner.
    features=slates.copy()
    features['baseline_rr']=np.where(features.baseline_rank.gt(0),1/(3+features.baseline_rank),0.)
    masses=q.set_index('molecule_id').neutral_mass
    features['mass_error_ppm']=(features.mass/features.molecule_id.map(masses)-1)*1e6
    for name,table in tables.items():
        features=features.merge(table[['molecule_id','candidate_key','score']].rename(columns={'score':name}),on=['molecule_id','candidate_key'],validate='one_to_one')
    for name in ['neural_candidate_features.parquet','outsider_neural_features.parquet']:
        if not (root/name).exists():continue
        f=pd.read_parquet(root/name)
        if 'smiles' not in f:continue
        f['candidate_key']=f.smiles.map(smiles_to_inchikey14)
        cols=[c for c in f if c.startswith('neural_') and pd.api.types.is_numeric_dtype(f[c])]
        f=f[['molecule_id','candidate_key']+cols].drop_duplicates(['molecule_id','candidate_key'])
        f=f.rename(columns={c:name.split('.')[0]+'_'+c for c in cols})
        features=features.merge(f,on=['molecule_id','candidate_key'],how='left',validate='one_to_one')
    io.write_frame(Path(out)/'features.parquet',features)
    io.write_frame(Path(out)/'model_execution.parquet',pd.DataFrame(runtime))
    coverage=[]
    for row in q.itertuples():
        g=slates[slates.molecule_id.eq(row.molecule_id)]
        coverage.append(dict(molecule_id=row.molecule_id,role=row.role,in_pool=row.in_database,in_window=row.in_window,
            in_union=row.answer_key in set(g.candidate_key),candidates=len(g)))
    io.write_frame(Path(out)/'coverage.parquet',pd.DataFrame(coverage))
    io.write_json(Path(out)/'inputs.json',dict(benchmark=str(b),baseline=str(root),pair_run=str(pair),scopes=scopes))
    return data.completed(out,'union',paths,dict(verdict='UNION_SCORED',models=scopes,metrics={n:old.metrics(t,q[q.role.ne('train')]) for n,t in tables.items()},
        baseline_exposure='unknown; no clean public-baseline generalization claim'))


def feature_matrix(frame,columns):
    arr=frame[columns].replace([np.inf,-np.inf],np.nan)
    return np.concatenate([arr.fillna(0).to_numpy(np.float32),arr.isna().to_numpy(np.float32)],axis=1)


def evidence_ranker(cfg,paths,out):
    import lightgbm as lgb
    root=data.require_files(data.upstream(cfg,paths,'union'),
        ('queries.parquet','features.parquet','inputs.json'),'union_run')
    q=pd.read_parquet(root/'queries.parquet');f=pd.read_parquet(root/'features.parquet')
    legacy_columns=[]
    if cfg.get('include_legacy'):
        # 098 must have completed; set include_legacy=False to conclude without it (runbook).
        legacy=data.require_files(data.upstream(cfg,paths,'legacy'),
            ('inputs.json','final046.parquet','forward050.parquet','fragment_coverage.parquet'),'legacy_run')
        if Path(io.read_json(legacy/'inputs.json')['union']).resolve()!=root.resolve():raise ValueError('Legacy evidence belongs to another candidate benchmark')
        for name in ['final046','forward050','fragment_coverage']:
            t=pd.read_parquet(legacy/(name+'.parquet'))
            f=f.merge(t[['molecule_id','candidate_key','score']].rename(columns={'score':name}),on=['molecule_id','candidate_key'],how='left',validate='one_to_one')
            legacy_columns.append(name)
    # Public and exposed upstream predictions may be inspected but never fit into this clean control.
    scopes=io.read_json(root/'inputs.json')['scopes']
    columns=['baseline_rr','mass_error_ppm','mass_source']
    if cfg['use_public_features']:
        columns += [c for c in f if c.startswith('neural_') or c.startswith('outsider_')]
    columns+=legacy_columns
    columns += [n for n,status in scopes.items() if status=='identity_disjoint']
    # Baseline predictions have unknown upstream exposure. This ranker is explicitly diagnostic.
    train=f[f.molecule_id.isin(q.loc[q.role.eq('train'),'molecule_id'])].sort_values(['molecule_id','candidate_key']).copy()
    answers=q.set_index('molecule_id').answer_key
    y=train.candidate_key.eq(train.molecule_id.map(answers)).astype(int).to_numpy()
    groups=train.groupby('molecule_id',sort=True).size().to_numpy()
    if not y.any():raise ValueError('No reachable positives in training; inspect union coverage')
    ds=lgb.Dataset(feature_matrix(train,columns),label=y,group=groups,free_raw_data=False)
    model=lgb.train(dict(objective='lambdarank',metric='ndcg',verbosity=-1,seed=cfg['seed'],
        num_threads=cfg['cpu_threads'],num_leaves=cfg['num_leaves'],learning_rate=cfg['learning_rate'],
        deterministic=True,force_col_wise=True),ds,num_boost_round=cfg['rounds'])
    model.save_model(str(Path(out)/'ranker.txt'))
    table=f[['molecule_id','candidate_key','smiles']].assign(score=model.predict(feature_matrix(f,columns)))
    io.write_frame(Path(out)/'scores.parquet',table)
    io.write_json(Path(out)/'features.json',columns)
    scope=dict(training_keys=q.loc[q.role.eq('train'),'answer_key'].tolist(),
        excluded_keys=q.loc[q.role.ne('train'),'answer_key'].tolist(),upstream_exposure='baseline unknown',production_refit=False)
    io.write_json(Path(out)/'training_scope.json',scope)
    io.write_json(Path(out)/'inputs.json',dict(union=str(root)))
    return data.completed(out,'evidence',paths,dict(verdict='EVIDENCE_RANKER_TRAINED',metrics=old.metrics(table,q[q.role.ne('train')]),
        validation='Diagnostic: imported baseline features may be trained on these identities'))


def legacy_evidence(cfg,paths,out):
    from types import SimpleNamespace
    from .sprint_existing import forward_inverse
    root=data.require_files(data.upstream(cfg,paths,'union'),
        ('inputs.json','queries.parquet','features.parquet'),'union_run')
    # Resolve the forward/inverse package BEFORE the multi-GiB cache preload: an unset or
    # ambiguous package used to surface only after the expensive load.
    value=cfg.get('forward_package')
    if value:
        package=data.require_input(paths.WORK,value,'forward_package')
    else:
        package=data.single_run(paths.WORK,'**/comparison_meta.json','forward_package',
            'It is the completed own exp052/053 deployment package containing comparison_meta.json.')
    inputs=io.read_json(root/'inputs.json');view=data.View(inputs['benchmark'])
    if cfg.get('preload_cache_gib'):view.base.preload(cfg['preload_cache_gib'])
    q=pd.read_parquet(root/'queries.parquet');slates=shortlist(pd.read_parquet(root/'features.parquet'),cfg['rerank_candidates'])
    unique=slates[['candidate_key','smiles']].drop_duplicates('candidate_key').sort_values('candidate_key').reset_index(drop=True)
    index={k:i for i,k in enumerate(unique.candidate_key)}
    ids={mid:np.array([index[k] for k in g.candidate_key]) for mid,g in slates.groupby('molecule_id',sort=True)}
    pool=SimpleNamespace(frame=unique.rename(columns={'candidate_key':'key'}),keys=unique.candidate_key.tolist())
    tables=forward_inverse(view,pool,q,package,Path(out)/'raw',cfg['seed'],candidate_ids=ids)
    metrics={}
    for name,table in tables.items():
        data.audit_table(table,q,name);io.write_frame(Path(out)/(name+'.parquet'),table)
        metrics[name]=dict(metrics=old.metrics(table,q[q.role.ne('train')]),rows=len(table),expected_rows=len(slates),
            exposure='unknown; old production models may include these identities; diagnostic only')
    io.write_json(Path(out)/'inputs.json',dict(union=str(root),package=str(package)))
    return data.completed(out,'legacy',paths,dict(verdict='LEGACY_EVIDENCE_SCORED',models=metrics))


def train_suite(cfg,paths,out):
    from . import post079_train as training
    root=data.require_files(data.upstream(cfg,paths,'union'),
        ('inputs.json','queries.parquet','features.parquet'),'union_run')
    # The 093 asset gate is checked before the preload and the first training step.
    asset=None
    if cfg['stage']=='pretrained':
        asset_run=data.require_files(data.upstream(cfg,paths,'assets'),('asset.json',),'assets_run')
        record=io.read_json(asset_run/'asset.json')
        if record.get('ready') is not True:raise ValueError('093 asset review/preparation is incomplete; read asset.json')
        asset=data.require_files(asset_run/'model',('config.json',),'assets_run')
    inputs=io.read_json(root/'inputs.json');view=data.View(inputs['benchmark'])
    if cfg.get('preload_cache_gib'):view.base.preload(cfg['preload_cache_gib'])
    q=pd.read_parquet(root/'queries.parquet');slates=shortlist(pd.read_parquet(root/'features.parquet'),cfg['model']['rerank_candidates']);results={}
    for arm in cfg['arms']:
        for seed in cfg['seeds']:
            model_cfg=dict(cfg['model'],seed=seed,**arm.get('settings',{}));name=f"{arm['name']}_{seed}"
            folder=Path(out)/name
            model,result=training.fit(view,slates,q,model_cfg,arm['kind'],folder,asset)
            table=training.predict(model,view,slates,q[q.role.ne('train')],model_cfg,folder/'predictions')
            io.write_frame(folder/'scores.parquet',table)
            result['metrics']=old.metrics(table,q[q.role.ne('train')]);results[name]=result
            report=q[q.role.eq('report')]
            per=old.per_query(table,report).merge(report[['molecule_id']+[c for c in ['source','instrument_group','instrument_heldout','spectra','neutral_mass'] if c in report]],on='molecule_id',validate='one_to_one')
            io.write_frame(folder/'report_failures.parquet',per)
            if 'instrument_group' in report:
                result['report_by_instrument']={str(group):old.metrics(table,part) for group,part in report.groupby('instrument_group',sort=True)}
            del model;gc.collect()
            import torch
            if torch.cuda.is_available():torch.cuda.empty_cache()
    io.write_json(Path(out)/'inputs.json',dict(union=str(root),benchmark=inputs['benchmark'],asset=str(asset) if asset else None))
    io.write_frame(Path(out)/'queries.parquet',q)
    io.write_json(Path(out)/'models.json',results)
    return data.completed(out,cfg['stage'],paths,dict(verdict='TRAINED_EVALUATED',models=results))


def shortlist(features,limit):
    """Identical input-only shortlist in training/inference; baseline's 25 are retained."""
    if limit<25:raise ValueError('Rerank candidate cap must preserve all 25 baseline slots')
    f=features.copy();score=f.baseline_rr.copy()
    for col in sorted(c for c in f if c.startswith('compact_') or c.startswith('qwen_')):
        rank=f.groupby('molecule_id',sort=True)[col].rank(method='first',ascending=False)
        score=score+1/(3+rank)
    f['_priority']=score
    f['_base']=f.baseline_rank.gt(0)
    return f.sort_values(['molecule_id','_base','_priority','candidate_key'],ascending=[True,False,False,True]).groupby('molecule_id',sort=True).head(limit).drop(columns=['_priority','_base']).reset_index(drop=True)


def prepare_assets(cfg,paths,out):
    """Online Colab only; fetch official metadata first, weights only after eligibility gate."""
    from huggingface_hub import HfApi,snapshot_download,hf_hub_download
    api=HfApi();info=api.model_info(cfg['model_id'],revision=cfg['revision_name'])
    pinned=info.sha  # upstream git revision, not a digest computed over our artifacts
    license_path=hf_hub_download(cfg['model_id'],'LICENSE',revision=pinned)
    card_path=hf_hub_download(cfg['model_id'],'README.md',revision=pinned)
    license_text=Path(license_path).read_text(encoding='utf8')
    if 'Apache' not in license_text or '2.0' not in license_text:raise ValueError('Unexpected official model license')
    for p,name in [(license_path,'QWEN_LICENSE.txt'),(card_path,'QWEN_MODEL_CARD.md')]:shutil.copy2(p,Path(out)/name)
    record=dict(model_id=cfg['model_id'],upstream_revision=pinned,license='Apache-2.0',
        license_url=f"https://huggingface.co/{cfg['model_id']}/blob/{pinned}/LICENSE",
        provenance='General-purpose official Qwen checkpoint; no spectroscopy-specific NIST training disclosed. Full pretraining corpus is not public.',
        nist_gradient_verified=cfg['nist_gradient_verified'],ready=False)
    io.write_json(Path(out)/'asset.json',record)
    if not cfg['nist_gradient_verified'] or not cfg.get('provenance_evidence'):
        return data.completed(out,'assets',paths,dict(verdict='MODEL_PROVENANCE_PENDING',**record))
    record['provenance_evidence']=cfg['provenance_evidence']
    snapshot_download(cfg['model_id'],revision=pinned,local_dir=Path(out)/'model',
        allow_patterns=['*.json','*.safetensors','*.txt','*.model','LICENSE','README.md','*.jinja'])
    from .sprint_baseline import download_wheels
    download_wheels(out,cfg['wheel_requirements'],python_version=cfg['target_python'],platforms=cfg['platforms'])
    record['ready']=True;io.write_json(Path(out)/'asset.json',record)
    return data.completed(out,'assets',paths,dict(verdict='PRETRAINED_ASSETS_STAGED',**record))


def publish_benchmark(cfg,paths,out):
    if not cfg['publish']:return dict(verdict='LOCAL_ONLY',folder=str(Path(out)/'baseline_input'))
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate();owner=api.get_config_value('username')
    return io.publish(Path(out)/'baseline_input',f"{owner}/{cfg['dataset_slug']}",'CASMI26 frozen hard benchmark',api=api)


def publish_package(cfg,paths,out):
    from .sprint_baseline import download_wheels
    package=Path(out)/'package'
    download_wheels(package,cfg['wheel_requirements'],python_version=cfg['target_python'],platforms=cfg['platforms'])
    if not cfg['publish']:return dict(verdict='LOCAL_ONLY',folder=str(package))
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate();owner=api.get_config_value('username')
    return io.publish(package,f"{owner}/{cfg['dataset_slug']}",'CASMI26 post079 selected production package',api=api)
