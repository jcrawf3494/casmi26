"""exp_051: training-derived attachment fragments, bounded reassembly and honest gates.

The operational generator accepts observed spectra/mass and a training-only fragment
bank. Truth structures are accepted ONLY by the separately named oracle diagnostic.
"""
from __future__ import annotations
import copy
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from . import next72 as n72, wildcard_model as wm, wildcard_search as ws
from . import wildcard_recovery as wr, wildcard_accel as wa, ranker_prod as rp
from .metric import smiles_to_inchikey14


def _rng(text, seed):
    return np.random.default_rng(int.from_bytes(hashlib.sha256((str(seed)+text).encode()).digest()[:8],'little'))


def pieces(smiles,cfg,key=''):
    """Cut one/two non-ring single bonds; preserve explicit dummy attachment sites."""
    canonical=n72.canonical_smiles(smiles)
    mol=Chem.MolFromSmiles(canonical) if canonical else None
    if mol is None or len(Chem.GetMolFrags(mol))!=1:return []
    eligible=[b.GetIdx() for b in mol.GetBonds() if not b.IsInRing() and b.GetBondType()==Chem.BondType.SINGLE]
    rng=_rng(key or canonical,cfg['seed'])
    eligible=list(rng.permutation(eligible))
    cuts=[(int(i),) for i in eligible[:cfg['assembly_single_cuts']]]
    pairs=list(itertools.combinations(eligible,2))
    if pairs:
        picks=rng.permutation(len(pairs))[:cfg['assembly_double_cuts']]
        cuts += [tuple(int(i) for i in pairs[j]) for j in picks]
    result=[]
    for chosen in cuts:
        try:
            split=Chem.FragmentOnBonds(mol,chosen,addDummies=True,dummyLabels=[(0,0)]*len(chosen))
            group=Chem.GetMolFrags(split,asMols=True,sanitizeFrags=True)
            values=[]
            for frag in group:
                sites=sum(a.GetAtomicNum()==0 for a in frag.GetAtoms())
                heavy=sum(a.GetAtomicNum()>1 for a in frag.GetAtoms())
                if sites not in (1,2) or not cfg['assembly_min_piece_atoms']<=heavy<=cfg['assembly_max_piece_atoms']:
                    break
                values.append(dict(smiles=Chem.MolToSmiles(frag,isomericSmiles=False),sites=sites,
                                   mass=float(rdMolDescriptors.CalcExactMolWt(frag)),heavy=heavy))
            if len(values)==len(group) and len(group) in (2,3):result.append(values)
        except (ValueError,RuntimeError):continue
    return result


def join(parts):
    """Join terminal+terminal, or terminal+two-site centre+terminal; remove all dummies."""
    mols=[Chem.MolFromSmiles(p['smiles']) for p in parts]
    if any(m is None for m in mols):return None
    offsets=[];sites=[];combined=None;total=0
    for mol in mols:
        offsets.append(total)
        locations=[]
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum()==0:
                if atom.GetDegree()!=1:return None
                locations.append((total+atom.GetIdx(),total+atom.GetNeighbors()[0].GetIdx()))
        sites.append(locations)
        combined=mol if combined is None else Chem.CombineMols(combined,mol)
        total+=mol.GetNumAtoms()
    if len(parts)==2 and list(map(len,sites))==[1,1]:connections=[(sites[0][0][1],sites[1][0][1])]
    elif len(parts)==3 and list(map(len,sites))==[1,2,1]:
        connections=[(sites[0][0][1],sites[1][0][1]),(sites[1][1][1],sites[2][0][1])]
    else:return None
    try:
        edit=Chem.RWMol(combined)
        for a,b in connections:edit.AddBond(a,b,Chem.BondType.SINGLE)
        for atom in sorted([a for group in sites for a,_ in group],reverse=True):edit.RemoveAtom(atom)
        mol=edit.GetMol();Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol))!=1:return None
        return n72.canonical_smiles(Chem.MolToSmiles(mol,isomericSmiles=False))
    except (ValueError,RuntimeError):return None


def build_bank(ctx,progress):
    cfg=ctx['cfg'];folder=Path(ctx['out'])/'fragment_bank';folder.mkdir(exist_ok=True)
    final=folder/'bank.json';state=folder/'progress.json'
    if final.exists():return json.loads(final.read_text())
    keys=list(ctx['train_keys'])
    rng=np.random.default_rng(cfg['seed'])
    keys=sorted(rng.choice(keys,min(len(keys),cfg['assembly_bank_train_keys']),replace=False).tolist())
    forbidden=set(ctx['manifest']['calibration_keys'])|set(ctx['manifest']['report_keys'])
    if set(keys)&forbidden:raise ValueError('Fragment bank identity split leaked')
    records={};start=0
    if state.exists():
        saved=json.loads(state.read_text());records=saved['records'];start=saved['completed']
        if saved['keys']!=keys:raise ValueError('Fragment-bank training selection changed')
    def save(position):n72.atomic_json(dict(completed=position,keys=keys,records=records),state)
    for position in progress(range(start,len(keys)),desc='Training-only attachment fragments'):
        key=keys[position];smi=ctx['pool'].smiles[ctx['pool'].at[key]]
        for group in pieces(smi,cfg,key):
            for piece in group:
                token=piece['smiles']
                if token not in records:records[token]=dict(piece,count=0,parents=[])
                row=records[token];row['count']+=1
                if key not in row['parents'] and len(row['parents'])<cfg['assembly_parent_provenance_cap']:row['parents'].append(key)
        if len(records)>cfg['assembly_bank_max_fragments']*2:
            keep=sorted(records,key=lambda k:(-records[k]['count'],hashlib.sha256(k.encode()).hexdigest()))[:cfg['assembly_bank_max_fragments']]
            records={k:records[k] for k in keep}
        if (position+1)%cfg['assembly_bank_checkpoint_every']==0:save(position+1)
    keep=sorted(records,key=lambda k:(-records[k]['count'],hashlib.sha256(k.encode()).hexdigest()))[:cfg['assembly_bank_max_fragments']]
    bank=dict(rows=[records[k] for k in keep],train_keys=keys,training_identities=len(keys),
              fragments_before_final_cap=len(records),retained=len(keep),
              scope='Cuts of supervised TRAINING identities only; no NP or calibration identity contributes.')
    n72.atomic_json(bank,final);return bank


def spectral_prior(rows,fragments,target,cfg):
    """Adduct-retention assumption and H transfers are soft evidence, never rejection."""
    masses=np.array([p['mass'] for p in fragments]);sites=np.array([p['sites'] for p in fragments])
    values=np.zeros(len(fragments),float)
    for row in rows:
        mz=np.asarray(row.ms2_mzs,float);inten=np.asarray(row.ms2_normalized_intensities,float)
        if len(mz)!=len(inten):raise ValueError('Unaligned spectrum arrays')
        good=np.isfinite(mz)&np.isfinite(inten)&(mz>0)&(inten>0)
        mz,inten=mz[good],inten[good]
        take=np.argsort(-inten,kind='stable')[:cfg['assembly_evidence_peaks']]
        if not len(take):continue
        shift,charge=rp.ADDUCT_SHIFTS.get(str(row.adduct),(1.007276 if str(row.ionization_mode).lower().startswith('pos') else -1.007276,1))
        observed=mz[take]*charge-shift
        weight=np.sqrt(inten[take]/max(float(inten[take].max()),1e-12))
        for h in cfg['assembly_hydrogen_shifts']:
            expected=masses+(sites+h)*1.00782503223
            # Evaluate in fragment batches; bound the host matrix size.
            for start in range(0,len(masses),cfg['assembly_evidence_batch']):
                stop=start+cfg['assembly_evidence_batch'];x=expected[start:stop]
                tolerance=np.maximum(cfg['assembly_fragment_da'],np.abs(x)*cfg['assembly_fragment_ppm']*1e-6)
                match=np.abs(x[:,None]-observed[None,:])<=tolerance[:,None]
                loss=np.abs((target-x)[:,None]-observed[None,:])<=tolerance[:,None]
                score=np.maximum((match*weight).max(1),cfg['assembly_neutral_loss_weight']*(loss*weight).max(1))
                values[start:stop]=np.maximum(values[start:stop],score)
    return values+cfg['assembly_frequency_weight']*np.log1p([p['count'] for p in fragments])


def generate(bank,rows,key,cfg):
    target=ws.neutral(rows);started=time.perf_counter();attempts=0;valid=0;seen={};censored=False
    if not np.isfinite(target):return [],dict(invalid_mass=True,seconds=0.,attempts=0,censored=False)
    fragments=bank['rows'];prior=spectral_prior(rows,fragments,target,cfg)
    terminal=sorted([i for i,p in enumerate(fragments) if p['sites']==1],key=lambda i:(fragments[i]['mass'],fragments[i]['smiles']))
    masses=np.array([fragments[i]['mass'] for i in terminal]);tol=target*cfg['candidate_ppm']*1e-6
    seed_order=sorted(terminal,key=lambda i:(-prior[i],fragments[i]['smiles']))
    rng=_rng(key,cfg['seed']);random_ids=rng.permutation(terminal).tolist()
    # Reserve half the frontier for spectrum evidence and half for exploration.
    seed_order=list(dict.fromkeys(seed_order[:cfg['assembly_terminal_seeds']//2]+random_ids[:cfg['assembly_terminal_seeds']//2]))
    centres=sorted([i for i,p in enumerate(fragments) if p['sites']==2],key=lambda i:(-prior[i],fragments[i]['smiles']))[:cfg['assembly_centre_seeds']]
    routes=[('two',None)]+[('three',i) for i in centres]
    retained={'two':{},'three':{}}
    for left in seed_order:
        for route,centre in routes:
            if time.perf_counter()-started>=cfg['assembly_search_seconds'] or attempts>=cfg['assembly_max_joins']:
                censored=True;break
            remaining=target-fragments[left]['mass']-(fragments[centre]['mass'] if centre is not None else 0.)
            lo,hi=np.searchsorted(masses,[remaining-tol,remaining+tol])
            hi=int(np.searchsorted(masses,remaining+tol,side='right'))
            rights=terminal[int(lo):hi]
            rights=sorted(rights,key=lambda i:(-prior[i],fragments[i]['smiles']))[:cfg['assembly_partners_per_mass']]
            for right in rights:
                ids=[left,right] if centre is None else [left,centre,right]
                parents=set(p for i in ids for p in fragments[i]['parents'])
                if len(parents)<2:continue
                attempts+=1
                product=join([fragments[i] for i in ids])
                mol=Chem.MolFromSmiles(product) if product else None
                identity=smiles_to_inchikey14(product) if product else None
                if mol is None or not identity or mol.GetNumAtoms()>cfg['max_atoms']:continue
                if abs(rdMolDescriptors.CalcExactMolWt(mol)-target)>tol:continue
                valid+=1
                value=dict(key=identity,smiles=product,route='direct',assembly_route=route,
                    fragment_smiles=[fragments[i]['smiles'] for i in ids],
                    source_parents=sorted(parents),proposal_prior=float(sum(prior[i] for i in ids)/len(ids)),
                    generated=True,parents=[],library_score=0.,sources=['fragment-assembly'])
                if identity not in retained[route] or retained[route][identity]['proposal_prior']<value['proposal_prior']:
                    retained[route][identity]=value
                if attempts>=cfg['assembly_max_joins'] or time.perf_counter()-started>=cfg['assembly_search_seconds']:
                    censored=True;break
            if censored:break
        if censored:break
    # Separate quotas preserve both grammars after the search cap.
    for route,values in retained.items():
        for identity in sorted(values,key=lambda k:(-values[k]['proposal_prior'],k))[:cfg['assembly_products_per_route']]:
            seen.setdefault(identity,values[identity])
    return list(seen.values()),dict(seconds=time.perf_counter()-started,attempts=attempts,valid=valid,
        two_unique=len(retained['two']),three_unique=len(retained['three']),retained=len(seen),censored=censored,
        target_mass=float(target),scope='Observed-input generation; exact final mass; grammar/search caps apply.')


def edit_control(ctx,rows,key,excluded):
    cfg=ctx['cfg'];start=time.perf_counter();target=ws.neutral(rows)
    if not np.isfinite(target):return [],dict(seconds=0.,attempts=0,censored=False)
    index=ctx.get('index')
    if index is None:
        if '_assembly_index' not in ctx:ctx['_assembly_index']=wa.DeviceIndex(ctx['pool'],ctx['vectors'],ctx['store'].valid,ctx['device'],cfg)
        index=ctx['_assembly_index']
    ids=index.eligible(target-cfg['assembly_relative_mass_da'],target+cfg['assembly_relative_mass_da'],excluded)
    query=ctx['scorer'].screen_queries(key,wm.spectrum(rows,ctx['model_cfg']))
    seeds=index.rank(ids,query,cfg['assembly_edit_seeds']);proposals={};attempts=0;censored=False
    search=dict(ctx['model_cfg'],candidate_ppm=cfg['candidate_ppm'],edit_attempts=cfg['assembly_max_joins'],
                edit_products=cfg['assembly_products_per_route']*2,
                switch_attempts=cfg['assembly_max_joins'],switch_products=cfg['assembly_products_per_route']*2)
    for i in seeds:
        remaining=cfg['assembly_search_seconds']-(time.perf_counter()-start)
        if remaining<=0 or attempts>=cfg['assembly_max_joins']:censored=True;break
        search['edit_seconds']=remaining;search['edit_attempts']=cfg['assembly_max_joins']-attempts
        values,diag=ws.edits(ctx['pool'].smiles[i],target,search)
        attempts+=diag['attempts'];censored |= diag['censored']
        for smi,op in values:
            identity=smiles_to_inchikey14(smi)
            proposals.setdefault(identity,dict(key=identity,smiles=smi,generated=True,parents=[],route='direct',
                assembly_route='local-edit',operator=op,source_parents=[ctx['pool'].keys[i]],
                library_score=0.,sources=['local-edit']))
    values=[proposals[k] for k in sorted(proposals)[:cfg['assembly_products_per_route']*2]]
    return values,dict(seconds=time.perf_counter()-start,attempts=attempts,retained=len(values),censored=bool(censored),
        scope='Same configured wall-time/attempt ceilings; operations differ, actual work and censoring reported.')


def proposals(ctx,cases,bank,label,progress):
    cfg=ctx['cfg'];arms={route:copy.deepcopy(cases) for route in ('assembly','local_edit')}
    for proxy,case in cases.items():
        excluded=set(ctx['manifest']['calibration_keys'] if label=='calibration' else ctx['manifest']['report_keys']) if proxy=='C3' else set()
        # A C2 answer absent from the external pool must also be absent from edit seeds.
        if proxy=='C2':excluded=set(case['answers'])-ctx['parent']['external_keys']
        for key in progress(sorted(case['queries']),desc=label+'/'+proxy+' reassembly vs edits'):
            query=case['queries'][key]
            for route in arms:
                path=Path(ctx['out'])/'generation'/label/proxy/route/(key+'.json')
                if path.exists():saved=json.loads(path.read_text())
                else:
                    values,diag=(generate(bank,query,key,cfg) if route=='assembly' else edit_control(ctx,query,key,excluded))
                    existing={r['key'] for r in case['nodes'][key]['states']}
                    values=[r for r in values if r['key'] not in existing]
                    graphs=[wm.graph(r['smiles']) for r in values]
                    kept=[(r,g) for r,g in zip(values,graphs) if g is not None and len(g['atoms'])<=ctx['model_cfg']['max_atoms']]
                    if kept:
                        scores=ctx['scorer'].score(key,wm.spectrum(query,ctx['model_cfg']),[g for _,g in kept])
                        for (row,_),score in zip(kept,scores):row['scores']=score.tolist()
                    saved=dict(rows=[r for r,_ in kept],stats=diag)
                    n72.atomic_json(saved,path)
                arms[route][proxy]['generation'][key]=saved
    return arms


def _policy(fusion,offset=0.,enabled=False):
    return dict(scorer='ensemble',fusion=fusion,generation='direct' if enabled else 'off',
                network_weight=0.,generated_offset=offset)


def calibrate(ctx,cases,arms,progress):
    cfg=ctx['cfg'];choices=[]
    for fusion in cfg['assembly_fusion_grid']:
        baseline,_,_=wr.evaluate(cases,_policy(fusion),cfg)
        choices.append(dict(arm='off',policy=_policy(fusion),metrics=baseline,eligible=True))
        for route,offset in itertools.product(arms,cfg['assembly_generated_offsets']):
            policy=_policy(fusion,offset,True)
            metrics,table,_=wr.evaluate(arms[route],policy,cfg)
            safe=all(metrics[k]['mrr']>=baseline[k]['mrr']-cfg['assembly_max_regret'] for k in ('C1','C2'))
            enough=int(table.loc[table.proxy=='C3','top25'].sum())>=cfg['assembly_min_calibration_hits']
            choices.append(dict(arm=route,policy=policy,metrics=metrics,eligible=bool(safe and enough)))
    usable=sorted([r for r in choices if r['eligible']],key=lambda r:(-r['metrics']['macro_proxy_mrr'],r['arm']!='off',r['arm']))
    selected=usable[0]
    n72.atomic_json(dict(selected=selected,grid=choices,scope='Calibration only; generation-off available; no hidden-share estimate.'),Path(ctx['out'])/'assembly_policy.json')
    return selected


def oracle_diagnostic(ctx,bank,keys,label,progress):
    """Truth-assisted fragment roundtrip/support only; never returns deployable candidates."""
    cfg=ctx['cfg'];lookup={r['smiles'] for r in bank['rows']};rows=[]
    for key in progress(sorted(keys),desc=label+' / TRUTH-ASSISTED grammar diagnostic'):
        query=ctx['frame'].iloc[ctx['indices'][key]]
        answer=n72.canonical_smiles(str(query.normalized_smiles.iloc[0]))
        groups=pieces(answer,cfg,key)
        roundtrip=False;support=False
        for group in groups:
            terminals=[p for p in group if p['sites']==1];centres=[p for p in group if p['sites']==2]
            ordered=terminals if len(terminals)==2 and not centres else [terminals[0],centres[0],terminals[1]] if len(terminals)==2 and len(centres)==1 else []
            if not ordered:continue
            rebuilt=join(ordered)
            if rebuilt and smiles_to_inchikey14(rebuilt)==key:
                roundtrip=True
                support |= all(p['smiles'] in lookup for p in ordered)
        rows.append(dict(canonical_key=key,eligible_decompositions=len(groups),truth_piece_roundtrip=roundtrip,
                         bank_piece_support=bool(support),scope='TRUTH-ASSISTED; not operational proposal recall.'))
    table=pd.DataFrame(rows);n72.save_frame(table,Path(ctx['out'])/(label+'_oracle_grammar.parquet'))
    return dict(n=len(table),decomposable=float((table.eligible_decompositions>0).mean()),
        truth_piece_roundtrip=float(table.truth_piece_roundtrip.mean()),bank_piece_support=float(table.bank_piece_support.mean()),
        caveat='Support ignores operational seed ordering/mass-search caps; diagnostic only; no true formula supplied to deployment.')


def report(ctx,cases,arms,selected,oracle):
    cfg=ctx['cfg'];pol=selected['policy'];tables={};metrics={};predictions={}
    definitions={'database_only':(cases,_policy(pol['fusion'])),
                 'selected':(cases if selected['arm']=='off' else arms[selected['arm']],pol)}
    for name,arm in arms.items():definitions['forced_'+name]=(arm,_policy(pol['fusion'],pol['generated_offset'],True))
    for name,(data,policy) in definitions.items():
        metrics[name],tables[name],predictions[name]=wr.evaluate(data,policy,cfg)
        for proxy,part in tables[name].groupby('proxy'):
            metrics[name][proxy]['top3']=float((part['rank'].fillna(10**9)<=3).mean())
        n72.save_frame(tables[name],Path(ctx['out'])/(name+'_report.parquet'))
    paired={}
    for name,table in tables.items():
        merged=table.merge(tables['database_only'][['proxy','canonical_key','rr']],on=['proxy','canonical_key'],suffixes=('','_base'))
        paired[name]={proxy:n72.interval(part.rr,part.rr_base,cfg['seed'],cfg['bootstrap_draws']) for proxy,part in merged.groupby('proxy')}
    generation={}
    for name,arm in arms.items():
        generation[name]={proxy:dict(queries=len(case['generation']),
            actual_search_seconds=sum(r['stats'].get('seconds',0.) for r in case['generation'].values()),
            censored=sum(bool(r['stats'].get('censored')) for r in case['generation'].values()),
            generated_candidates=sum(len(r['rows']) for r in case['generation'].values())) for proxy,case in arm.items()}
    scenarios={}
    for name,shares in cfg['scenario_shares'].items():
        m=metrics['selected'];scenarios[name]=dict(proxy_arithmetic=sum(shares[k]*m[k]['mrr'] for k in shares),
            assembly_candidate_oracle=sum(shares[k]*metrics['forced_assembly'][k]['candidate_recall'] for k in shares),
            required_c3=(cfg['target_mrr']-shares['C1']*m['C1']['mrr']-shares['C2']*m['C2']['mrr'])/shares['C3'],
            caveat='Unverified shares and artificial deletion; not a leaderboard forecast.')
    result=dict(verdict='GENERATION_OFF' if selected['arm']=='off' else 'REVIEW_ASSEMBLY_GAIN',
        selected_policy=selected,arms=metrics,paired_vs_database=paired,search_diagnostics=generation,
        truth_assisted_oracle=oracle,scenarios=scenarios,hidden_score=None,trained=False,
        scope='NP report already informed project direction: iterative development, not a fresh holdout. No submission export.')
    n72.atomic_json(predictions,Path(ctx['out'])/'prediction_keys.json')
    n72.atomic_json(result,Path(ctx['out'])/'assembly_metrics.json')
    return result
