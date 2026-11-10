"""Molecule-level diagnostics for the attributed 0.481 baseline (Author: J).

All accuracy from competition-training examples is descriptive, with upstream exposure
explicit. Labels join after prediction; unknown funnel coverage is never called absence.
"""
from pathlib import Path
import time
import zipfile
import numpy as np
import pandas as pd
from . import sprint_io as io
from .metric import smiles_to_inchikey14, dedupe_candidates
from .sprint_data import ADDUCTS, SHIFTS

SCHEMA = 1
EXPOSURE = 'competition-training cohort; public-model exposure possible; diagnostic only'


def evidence(path):
    path=Path(path)
    if path.suffix=='.zip':
        target=path.with_suffix('')
        marker=target/'unpacked.json';lock=target.with_name(target.name+'.unpack.lock')
        owner=False
        for attempt in range(120):
            if marker.exists():break
            try:
                with lock.open('x'):pass
                owner=True;break
            except FileExistsError:
                if attempt%10==0:print('Waiting for the shared evidence archive to finish unpacking.',flush=True)
                time.sleep(1)
        else:raise RuntimeError(f'Archive extraction lock still present: {lock}')
        if owner:
            try:
                with zipfile.ZipFile(path) as archive:
                    for name in archive.namelist():
                        dest=(target/name).resolve()
                        if not dest.is_relative_to(target.resolve()):raise ValueError('Unsafe evidence archive path')
                    archive.extractall(target)
                io.write_json(marker,dict(source=str(path.resolve()),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
            finally:lock.unlink(missing_ok=True)
        if io.read_json(marker)['bytes']!=path.stat().st_size or io.read_json(marker)['mtime_ns']!=path.stat().st_mtime_ns:
            raise ValueError('Evidence archive changed; give the new archive a distinct name')
        path=target
    marker=io.read_json(path/'evidence.json')
    if marker.get('schema')!=SCHEMA or marker.get('complete') is not True:
        raise ValueError('Need completed exp_081 evidence, not setup-only output')
    labels=pd.read_parquet(path/'labels.parquet')
    if labels.molecule_id.duplicated().any() or not {'calibration','report'}<=set(labels.role):
        raise ValueError('Unique molecules and both evaluation roles required')
    return path,labels


def ranking(frame):
    if frame.molecule_id.duplicated().any():raise ValueError('Duplicate molecule predictions')
    return {str(r.molecule_id):dedupe_candidates(str(r.smiles).split(';')) for r in frame.itertuples()}


def per_molecule(predictions, labels):
    predictions=ranking(predictions);rows=[]
    for q in labels.itertuples():
        keys=[smiles_to_inchikey14(s) for s in predictions.get(str(q.molecule_id),[])]
        rank=keys.index(q.answer_key)+1 if q.answer_key in keys else None
        rows.append(dict(molecule_id=str(q.molecule_id),role=q.role,
            novelty_proxy=q.novelty_proxy,rr=1/rank if rank else 0.,rank=rank,
            top1=rank==1,recall25=rank is not None))
    return pd.DataFrame(rows)


def summary(per):
    result={}
    for name,g in [('all',per)]+[(c,per[per.novelty_proxy==c]) for c in ['C1','C2','C3']]:
        result[name]=dict(n=len(g),mrr25=float(g.rr.mean()) if len(g) else None,
            top1=float(g.top1.mean()) if len(g) else None,recall25=float(g.recall25.mean()) if len(g) else None)
    result['exposure']=EXPOSURE
    return result


def paired(new, base, seed=42, draws=2000):
    a=new.set_index('molecule_id');b=base.set_index('molecule_id')
    if set(a.index)!=set(b.index):raise ValueError('Paired cohorts differ')
    delta=(a.rr-b.loc[a.index,'rr']).to_numpy();rng=np.random.default_rng(seed)
    if not len(delta):return dict(n=0,delta=None,ci95=None)
    values=[float(rng.choice(delta,len(delta),replace=True).mean()) for _ in range(draws)]
    return dict(n=len(delta),delta=float(delta.mean()),ci95=np.quantile(values,[.025,.975]).tolist(),
        improved=int((delta>0).sum()),worsened=int((delta<0).sum()))


def save_report(out, name, report, frames=()):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    report=dict(report,exposure=EXPOSURE,public_lb=None)
    io.write_json(out/f'{name}.json',report)
    for filename,frame in frames:io.write_frame(out/f'{filename}.parquet',frame)
    (out/f'{name}.md').write_text(f'# {name}\n\nAuthor: J\n\n{EXPOSURE}\n\n'
        'C1/C2/C3 are null when no audited novelty labels are provided. '
        'Use JSON and parquet tables for counts, paired effects and limitations.\n',encoding='utf-8')
    print(name,report,flush=True)
    return report


def compare_rankings(arms, labels, out, cfg):
    base=per_molecule(arms['control'],labels);reports={};tables=[]
    for name,frame in arms.items():
        per=per_molecule(frame,labels)
        reports[name]=dict(metrics=summary(per),by_role={})
        for role in ['calibration','report']:
            reports[name]['by_role'][role]=paired(per[per.role==role],base[base.role==role],cfg['seed'],cfg['bootstrap_draws'])
        tables.append(per.assign(arm=name))
    return save_report(out,'comparison',dict(verdict='DIAGNOSTIC_COMPARISON',arms=reports),
        [('per_molecule',pd.concat(tables,ignore_index=True))])


def retrieval_funnel(path,out,cfg):
    root,labels=evidence(path);trace=pd.read_parquet(root/'candidates.parquet')
    membership=pd.read_parquet(root/'source_membership.parquet');rows=[]
    branches=[]
    for q in labels.itertuples():
        g=trace[trace.molecule_id.eq(q.molecule_id)]
        source=membership[membership.molecule_id.eq(q.molecule_id)]
        hits=g[g.candidate_key.eq(q.answer_key)]
        for stage in ['retrieved','shortlist','core_final','final']:
            h=hits[hits.stage.eq(stage)]
            observed=bool(len(g[g.stage.eq(stage)]))
            present=bool(len(h)) if observed else None
            if stage=='retrieved':
                # A later branch shortlist proves retrieval; missing main-engine
                # retrieval does not prove absence from uninstrumented branches.
                present=True if len(hits[hits.stage.isin(['retrieved','shortlist'])]) else None
            rows.append(dict(molecule_id=q.molecule_id,role=q.role,stage=stage,
                observed=observed,answer_present=present,
                candidate_count=g[g.stage.eq(stage)].candidate_key.nunique()))
        for source_name in ['main','engine2','pubchem']:
            for stage in ['retrieved','shortlist']:
                b=g[g.source.eq(source_name)&g.stage.eq(stage)]
                branches.append(dict(molecule_id=q.molecule_id,source=source_name,stage=stage,
                    candidate_count=b.candidate_key.nunique(),
                    answer_present=q.answer_key in set(b.candidate_key) if len(b) else None))
        rows.append(dict(molecule_id=q.molecule_id,role=q.role,stage='source_mass_index',
            observed=bool(len(source)) and bool(source.available.all()),
            answer_present=True if source.answer_present.eq(True).any() else
                False if len(source) and source.available.all() else None,
            candidate_count=None))
    table=pd.DataFrame(rows);counts={}
    for stage,g in table.groupby('stage',sort=True):
        counts[stage]=dict(observed=int(g.observed.sum()),unknown=int(g.answer_present.isna().sum()),
                          answer_present=int(g.answer_present.eq(True).sum()))
    final=per_molecule(pd.read_csv(root/'final.csv',dtype=str),labels)
    reasons=[]
    for q in labels.itertuples():
        g=table[table.molecule_id.eq(q.molecule_id)].set_index('stage')
        failed=[s for s in ['source_mass_index','retrieved','shortlist','core_final','final']
                if g.loc[s,'answer_present'] is not None and pd.notna(g.loc[s,'answer_present'])
                and not g.loc[s,'answer_present']]
        outcome=final.set_index('molecule_id').loc[q.molecule_id]
        reason='ranked_first' if outcome.top1 else 'ranked_2_to_25' if outcome.recall25 else failed[0] if failed else 'ordering_or_unobserved'
        reasons.append(dict(molecule_id=q.molecule_id,first_observed_loss=reason))
    return save_report(out,'retrieval_funnel',dict(verdict='FUNNEL_COMPLETE',stages=counts,
        metrics=summary(final),source_definition='Metric-normalized structures in source mass-index neighborhoods; uninstrumented sources remain unknown.'),
        [('funnel',table),('branch_funnel',pd.DataFrame(branches)),('failure_reasons',pd.DataFrame(reasons)),('source_membership',membership)])


def spectrum_aggregation(path,out,cfg):
    root,labels=evidence(path);scores=pd.read_parquet(root/'spectrum_scores.parquet')
    base=pd.read_parquet(root/'neural_candidate_features.parquet')
    if scores.empty:raise ValueError('081 must finish per-spectrum scoring before 084')
    arms={'full_baseline_context':pd.read_csv(root/'final.csv',dtype=str)};details=[]
    for mode in ['all_equal','quality_weighted','adduct_balanced','single_best_quality']:
        model_tables=[]
        for (mid,model),g in scores.groupby(['molecule_id','model'],sort=True):
            matrix=g.pivot(index='spectrum_id',columns='candidate_key',values='score')
            if matrix.isna().any().any():raise ValueError('Incomplete per-spectrum candidate scores')
            meta=g.drop_duplicates('spectrum_id').set_index('spectrum_id').loc[matrix.index]
            weights=np.ones(len(matrix))
            if mode=='quality_weighted':weights=np.maximum(meta.quality.to_numpy(),1e-8)
            elif mode=='adduct_balanced':weights=1/meta.groupby('adduct').adduct.transform('size').to_numpy()
            elif mode=='single_best_quality':
                weights[:]=0;weights[int(np.argmax(meta.quality.to_numpy()))]=1
            values=np.average(matrix.to_numpy(),axis=0,weights=weights)
            values=(values-values.mean())/max(values.std(),1e-6)
            model_tables.append(pd.DataFrame(dict(molecule_id=mid,candidate_key=matrix.columns,score=values,model=model)))
        merged=pd.concat(model_tables).groupby(['molecule_id','candidate_key'],sort=True).score.mean().reset_index()
        rows=[]
        for mid,g in base.groupby('molecule_id',sort=False):
            g=g.sort_values('baseline_rank',kind='stable').copy()
            values=merged[merged.molecule_id.eq(mid)].set_index('candidate_key').score
            if set(g.metric_key)-set(values.index):raise ValueError('Aggregation candidate cohort differs')
            order=np.argsort(-g.metric_key.map(values).to_numpy(),kind='stable');nr=np.empty(len(g),int);nr[order]=np.arange(1,len(g)+1)
            # Fixed-candidate neural ordering experiment; baseline leader protected.
            fused=1/(3+g.baseline_rank.to_numpy())+cfg['tail_neural_weight']/(3+nr)
            original=arms['full_baseline_context'].set_index('molecule_id').loc[mid,'smiles'].split(';')
            lead=original[0] if smiles_to_inchikey14(original[0]) in set(g.metric_key) else g.smiles.iloc[0]
            tail=g.iloc[np.argsort(-fused,kind='stable')].smiles.tolist()
            chosen=dedupe_candidates([lead]+[s for s in tail if smiles_to_inchikey14(s)!=smiles_to_inchikey14(lead)])
            rows.append(dict(molecule_id=mid,smiles=';'.join(chosen)))
        arms[mode]=pd.DataFrame(rows)
        io.write_frame(Path(out)/f'{mode}_scores.parquet',merged)
    # Compare alternative aggregation only against all_equal; preserve final baseline as context.
    report=compare_rankings(dict(control=arms['all_equal'],**{k:v for k,v in arms.items() if k!='all_equal'}),labels,out,cfg)
    individual=[];answers=labels.set_index('molecule_id').answer_key.to_dict()
    for (mid,sid),g in scores.groupby(['molecule_id','spectrum_id'],sort=True):
        values=[]
        for name,h in g.groupby('model',sort=True):
            v=h.set_index('candidate_key').score
            values.append((v-v.mean())/max(float(v.std(ddof=0)),1e-6))
        average=pd.concat(values,axis=1).mean(axis=1).sort_values(ascending=False,kind='stable')
        rank=average.index.tolist().index(answers[mid])+1 if answers[mid] in average.index else None
        individual.append(dict(molecule_id=mid,spectrum_id=sid,rr=1/rank if rank and rank<=25 else 0.,rank=rank))
    io.write_frame(Path(out)/'individual_spectrum_neural_ranks.parquet',pd.DataFrame(individual))
    report['scope']='Frozen-candidate neural tail experiment; all_equal is the matched control. Full baseline is context. Individual-spectrum neural ranks are a separate diagnostic, not a selectable best-spectrum oracle.'
    io.write_json(Path(out)/'comparison.json',report)
    return report


def neutral_mass(precursor,adduct):
    # Bind constants before the upstream engine takes the package name "casmi".
    if adduct not in ADDUCTS:return float('nan')
    charge=2 if adduct=='[M+2H]2+' else 1
    return float(precursor)*charge-SHIFTS[ADDUCTS.index(adduct)]


def mass_robustness(path,out,cfg):
    root,labels=evidence(path);bank=pd.read_parquet(root/'source_windows.parquet')
    spectra=pd.read_parquet(root/'queries.parquet');rows=[]
    info=io.read_json(root/'evidence.json')
    if not set(cfg['alternative_adducts'])<=set(info['alternative_adducts']):raise ValueError('Adduct hypothesis was not captured by 081')
    if max(cfg['ppm_windows'])+max(abs(v) for v in cfg['offsets_ppm'])>info['capture_ppm']:
        raise ValueError('Requested mass experiment exceeds captured neighborhoods')
    # Truth-only source audit rows never enter operational retrieval experiments.
    bank=bank[~bank.truth_only.astype(bool)]
    for q in labels.itertuples():
        spec=spectra[spectra.molecule_id.eq(q.molecule_id)]
        candidates=bank[bank.molecule_id.eq(q.molecule_id)].drop_duplicates(
            ['source','source_row'] if 'source_row' in bank else ['source','candidate_key'])
        masses=np.array([neutral_mass(r.precursor_mz,r.adduct) for r in spec.itertuples()])
        good=masses[np.isfinite(masses)&(masses>0)]
        for policy in ['median','union_observed_adducts','alternative_adducts']:
            centers=good if policy!='median' else np.array([np.median(good)]) if len(good) else np.array([])
            if policy=='alternative_adducts':
                centers=np.array([neutral_mass(r.precursor_mz,a) for r in spec.itertuples() for a in cfg['alternative_adducts']
                    if (a.endswith('+') and str(r.ionization_mode)=='positive') or (a.endswith('-') and str(r.ionization_mode)=='negative')])
                centers=centers[np.isfinite(centers)&(centers>0)]
            for width in cfg['ppm_windows']:
                for offset in cfg['offsets_ppm']:
                    mask=np.zeros(len(candidates),bool)
                    for mass in centers:
                        ppm=(candidates.mass.to_numpy()-mass)/mass*1e6
                        mask|=np.abs(ppm-offset)<=width
                    selected=candidates[mask]
                    hit=q.answer_key in set(selected.candidate_key.dropna())
                    uncertain=selected.candidate_key.isna() & (np.abs(selected.mass-q.exact_mass)<=max(q.exact_mass*1e-5,1e-4))
                    rows.append(dict(molecule_id=q.molecule_id,role=q.role,policy=policy,ppm=width,offset=offset,
                        candidate_count=len(selected),answer_retrieved=True if hit else None if uncertain.any() else False,
                        recall_lower=float(hit),recall_upper=float(hit or uncertain.any()),
                        adduct='|'.join(sorted(set(spec.adduct.astype(str)))),
                        mass_bin=int(np.median(good)//100)*100 if len(good) else -1,
                        instrument='|'.join(sorted(set(spec.instrument_type.astype(str))))))
    table=pd.DataFrame(rows)
    grouped=table.groupby(['role','policy','ppm','offset'],sort=True).agg(
        recall_lower=('recall_lower','mean'),recall_upper=('recall_upper','mean'),candidate_mean=('candidate_count','mean'),n=('molecule_id','size')).reset_index()
    cal=grouped[grouped.role.eq('calibration')].sort_values(['recall_lower','candidate_mean'],ascending=[False,True],kind='stable')
    selected=cal.iloc[0].to_dict() if len(cal) else None
    strata=table.groupby(['role','policy','ppm','offset','instrument','adduct','mass_bin'],sort=True).agg(
        recall_lower=('recall_lower','mean'),recall_upper=('recall_upper','mean'),
        candidate_mean=('candidate_count','mean'),n=('molecule_id','size')).reset_index()
    return save_report(out,'mass_robustness',dict(verdict='RETRIEVAL_DIAGNOSTIC',selected_on_calibration=selected,
        mrr25=dict(all=None,C1=None,C2=None,C3=None),scope='Captured sources only; retrieval bounds retain unknown identities. Counts are source rows, not metric-deduplicated structures. No reranked MRR.'),
        [('mass_per_molecule',table),('mass_summary',grouped),('mass_strata',strata)])


def confidence(path,out,cfg):
    root,labels=evidence(path);base=pd.read_csv(root/'final.csv',dtype=str)
    features=pd.read_parquet(root/'neural_candidate_features.parquet');traces=pd.read_parquet(root/'candidates.parquet')
    pub=pd.read_parquet(root/'neural_public.parquet');ours=pd.read_parquet(root/'neural_ours.parquet')
    predictions=ranking(base);records=[]
    for mid,g in features.groupby('molecule_id',sort=True):
        g=g.sort_values(['neural_score','metric_key'],ascending=[False,True],kind='stable')
        best=g.iloc[0];key=str(best.metric_key);votes=0;available=0
        for table in [pub,ours]:
            h=table[table.molecule_id.eq(mid)]
            if len(h) and h.neural_ok.all():
                available+=1;votes+=str(h.sort_values('neural_score',ascending=False,kind='stable').iloc[0].metric_key)==key
        margin=float(g.neural_score.iloc[0]-g.neural_score.iloc[1]) if len(g)>1 else 0.
        records.append(dict(molecule_id=mid,challenger=best.smiles,votes=votes,models_available=available,
            library_max=float(g.library_max.max()),margin=margin,
            source_votes=int(traces[traces.molecule_id.eq(mid)&traces.candidate_key.eq(key)&traces.source.isin(['main','engine2','pubchem'])].source.nunique())))
    stats=pd.DataFrame(records);baseline=per_molecule(base,labels);rules=[];arms={}
    if set(stats.molecule_id)!=set(labels.molecule_id):raise ValueError('Incomplete confidence cohort')
    for lib in cfg['library_gates']:
        for gap in cfg['margin_gates']:
            name=f'lib_{lib}_gap_{gap}';rows=[]
            for r in stats.itertuples():
                original=predictions[r.molecule_id]
                accept=r.models_available==2 and r.votes==2 and r.library_max<lib and r.margin>=gap and r.source_votes>=cfg['minimum_source_votes']
                new=dedupe_candidates(([r.challenger]+original) if accept else original)
                rows.append(dict(molecule_id=r.molecule_id,smiles=';'.join(new)))
            frame=pd.DataFrame(rows);per=per_molecule(frame,labels);arms[name]=(frame,per)
            gain=paired(per[per.role.eq('calibration')],baseline[baseline.role.eq('calibration')],cfg['seed'],cfg['bootstrap_draws'])
            rules.append(dict(rule=name,calibration_delta=gain['delta']))
    choice=max(rules,key=lambda r:r['calibration_delta'])
    name=choice['rule'] if choice['calibration_delta']>0 else 'keep_baseline'
    frame,per=arms[name] if name in arms else (base,baseline)
    report=paired(per[per.role.eq('report')],baseline[baseline.role.eq('report')],cfg['seed'],cfg['bootstrap_draws'])
    joined=stats.merge(baseline[['molecule_id','top1','rr','role']],on='molecule_id',validate='one_to_one')
    joined['margin_bin']=pd.cut(joined.margin,[-np.inf,0,.1,.5,1,np.inf]).astype(str)
    bins=joined.groupby(['role','votes','margin_bin'],observed=True).agg(n=('molecule_id','size'),top1=('top1','mean'),mrr25=('rr','mean')).reset_index()
    return save_report(out,'confidence',dict(verdict='DIAGNOSTIC_RULE_SELECTED',selected_rule=name,report_effect=report,
        metrics=summary(per),rules=rules,deployable=False),
        [('confidence_features',joined),('reliability',bins),('selected_predictions',frame)])
