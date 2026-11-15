"""Frozen calibration selection, paired report evidence and production refit."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from . import sprint_io as io, sprint_train as old, sprint_fusion as fusion
from . import post079_data as data


def baseline_scores(frame):
    from .metric import smiles_to_inchikey14
    rows=[]
    for q in frame.itertuples():
        for rank,smi in enumerate(str(q.smiles).split(';'),1):
            key=smiles_to_inchikey14(smi)
            if not key:raise ValueError('Invalid baseline structure')
            rows.append(dict(molecule_id=str(q.molecule_id),candidate_key=key,smiles=smi,score=-float(rank)))
    return pd.DataFrame(rows)


def paired(table,base,q,cfg):
    a=old.per_query(table,q).set_index('molecule_id');b=old.per_query(base,q).set_index('molecule_id')
    delta=(a.rr-b.rr).to_numpy();rng=np.random.default_rng(cfg['seed'])
    draws=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(cfg['bootstrap_draws'])])
    return dict(n=len(delta),delta=float(delta.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),
        improved=int((delta>0).sum()),worsened=int((delta<0).sum()))


def select(cfg,paths,out):
    root=data.require_files(data.upstream(cfg,paths,'union'),
        ('queries.parquet','baseline.csv','inputs.json'),'union_run')
    # Every requested stage is resolved up front, so a missing stage fails before any scoring.
    runs={stage:data.require_files(data.upstream(cfg,paths,stage),('inputs.json',),stage+'_run') for stage in cfg['stages']}
    q=pd.read_parquet(root/'queries.parquet')
    base=baseline_scores(pd.read_csv(root/'baseline.csv',dtype=str));tables={};sources={};diagnostic={}
    for stage in cfg['stages']:
        run=runs[stage]
        folders=[run] if stage=='evidence' else sorted(p.parent for p in run.glob('*/scores.parquet'))
        if not folders:raise ValueError(f'{stage} has no completed models')
        source_inputs=io.read_json(run/'inputs.json')
        if Path(source_inputs['union']).resolve()!=root.resolve():raise ValueError(f'{stage}: stale candidate benchmark')
        for folder in folders:
            name=f'{stage}__{folder.name}';table=pd.read_parquet(folder/'scores.parquet')
            data.audit_table(table,q,name);scope=io.read_json(folder/'training_scope.json')
            status=data.exposure(scope,q)
            if stage=='evidence' or status!='identity_disjoint':
                diagnostic[name]=dict(reason='upstream baseline exposure unknown' if stage=='evidence' else status,
                    metrics=old.metrics(table,q[q.role.ne('train')]))
                continue
            expected=set(q.loc[q.role.ne('train'),'molecule_id'])
            if set(table.molecule_id)!=expected:raise ValueError(f'{name}: incomplete evaluation molecule coverage')
            tables[name]=table;sources[name]=dict(folder=str(folder),stage=stage)
    if not tables:raise ValueError('No clean own-model score tables; no challenger can be selected')
    cal=q[q.role.eq('calibration')];report=q[q.role.eq('report')]
    # Report labels are never used to choose arm or blend. Baseline-only is always selectable.
    grid=[dict(name='baseline',weight=0.,table=base)]
    for name,table in tables.items():
        for w in cfg['challenger_weights']:
            grid.append(dict(name=name,weight=w,table=fusion.blend({'baseline':base,'challenger':table},{'baseline':1-w,'challenger':w})))
    metrics=[old.metrics(r['table'],cal)['all']['mrr25'] for r in grid]
    chosen=grid[int(np.argmax(metrics))]
    effect=paired(chosen['table'],base,report,cfg)
    gate=(chosen['name']!='baseline' and effect['delta']>=cfg['minimum_gain'] and effect['ci95'][0]>0)
    # Failed confirmation falls back to the original control, never the report-set runner-up.
    selected=chosen if gate else grid[0]
    result=dict(verdict='CHALLENGER_SUPPORTED' if gate else 'KEEP_BASELINE',selected_model=selected['name'],
        challenger_weight=selected['weight'],calibration_choice=chosen['name'],calibration_weight=chosen['weight'],
        report_effect=effect,report=old.metrics(chosen['table'],report),baseline_report=old.metrics(base,report),
        own_model_training='scaffold-disjoint',public_baseline_training='unknown; paired baseline comparison remains diagnostic',
        sources=sources,diagnostic_models=diagnostic,union=str(root),benchmark=io.read_json(root/'inputs.json')['benchmark'])
    io.write_json(Path(out)/'selection.json',result)
    io.write_frame(Path(out)/'calibration_grid.parquet',pd.DataFrame([dict(model=r['name'],weight=r['weight'],mrr=m) for r,m in zip(grid,metrics)]))
    io.write_frame(Path(out)/'selected_scores.parquet',selected['table'])
    return data.completed(out,'selection',paths,result)


def refit(cfg,paths,out):
    from . import post079_train as training
    from .post079_workflow import shortlist
    selection=data.require_files(data.upstream(cfg,paths,'selection'),('selection.json',),'selection_run')
    record=io.read_json(selection/'selection.json')
    # The original 078 package is needed to reproduce shortlist features offline. Resolve it
    # BEFORE the production refit, which costs GPU hours; an ambiguous match names its candidates.
    source=None
    if record['selected_model']!='baseline':
        if cfg.get('transformer_package'):
            source=data.require_input(paths.WORK,cfg['transformer_package'],'transformer_package')
        else:
            source=data.single_run(paths.CKPTS,'exp_078/*/*/package/package.json','transformer_package',
                'It is the completed 078 production package folder.')
        if not source.is_dir():raise NotADirectoryError(f'transformer_package is not a folder: {source}')
    package=Path(out)/'package';package.mkdir(exist_ok=True)
    credit=Path(__file__).parent/'resources'/'ATTRIBUTION.md'
    if credit.exists():shutil.copy2(credit,package/'BASELINE_ATTRIBUTION.md')
    (package/'README.md').write_text('Author: J. Own post079 ranking implementation; Qwen Team, Transformers and PEFT credited. '
        'Baseline lineage and unchanged upstream attribution: BASELINE_ATTRIBUTION.md. '
        'Selection evidence and upstream exposure: selection.json. No new leaderboard score claimed.\n',encoding='utf8')
    shutil.copy2(selection/'selection.json',package/'selection.json')
    for source in ('docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md','docs/POST079_EXPERIMENT_RUNBOOK.md'):
        # Source documents are also packaged by the code Dataset; optional here for local checkout use.
        p=Path(source)
        if p.exists():shutil.copy2(p,package/p.name)
    if record['selected_model']!='baseline':
        folder=Path(record['sources'][record['selected_model']]['folder'])
        model_cfg=io.read_json(folder/'config.json');result=io.read_json(folder/'result.json')
        steps=result['best_step']
        if steps<1:raise ValueError('Selected model has no calibrated refit duration')
        root=Path(record['union']);slates=shortlist(pd.read_parquet(root/'features.parquet'),model_cfg['rerank_candidates'])
        q=pd.read_parquet(root/'queries.parquet');view=data.View(record['benchmark'])
        asset=Path(model_cfg['asset']) if model_cfg.get('asset') else None
        # All benchmark roles become training only AFTER the frozen selection is saved.
        fit_cfg={k:v for k,v in model_cfg.items() if k not in ('kind','asset','production_steps')}
        model,_=training.fit(view,slates,q,fit_cfg,model_cfg['kind'],Path(out)/'refit_model',asset,production_steps=steps)
        del model
        (package/'model').mkdir(exist_ok=True)
        for name in ('config.json','production.pt','result.json','training_scope.json'):
            shutil.copy2(Path(out)/'refit_model'/name,package/'model'/name)
        if asset:shutil.copytree(asset,package/'pretrained',dirs_exist_ok=True)
        io.write_json(package/'inference.json',dict(model_cfg=model_cfg,kind=model_cfg['kind']))
    # Fixed own-model feature generation needs the original four production encoders.
    if source is not None:
        shutil.copytree(source,package/'retriever',dirs_exist_ok=True)
    io.write_json(package/'post079_package.json',dict(complete=True,selection=str(selection),
        production_refit=True,validation='Use development scores only; production weights include former report identities',
        pretrained=record['selected_model'].startswith('pretrained'),requires_full_visible_preflight=True))
    return data.completed(out,'refit',paths,dict(verdict='PRODUCTION_PACKAGED',package=str(package),selected=record['selected_model']))
