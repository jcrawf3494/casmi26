"""Own competition-only graph -> fragment-intensity model (exp_050).

Fragment labels are weak candidate-derived mass assignments, not supplied annotations.
The mass likelihood contains a background term so unexplained observations count.
No external weights, external spectra or spectrum-generation API are used.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from functools import lru_cache
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from . import wildcard_model as wm, wildcard_training as wt, next72 as n72, ranker_prod as rp
from .metric import smiles_to_inchikey14


def _descriptor(mol, mass, parent_mass, cuts, cfg):
    counts=[sum(a.GetAtomicNum()==z for a in mol.GetAtoms()) for z in (6,7,8,16,15,9,17,35,53)]
    n=max(mol.GetNumAtoms(),1)
    return [mass/cfg['forward_mass_scale'],mass/max(parent_mass,1.),n/cfg['max_atoms'],
            *[c/cfg['forward_count_scale'] for c in counts],
            sum(a.GetIsAromatic() for a in mol.GetAtoms())/n,
            sum(a.IsInRing() for a in mol.GetAtoms())/n,cuts/2.]


@lru_cache(maxsize=4096)
def neutral_fragments(smiles,max_fragments,ring_pair_cap,mass_scale,count_scale,max_atoms):
    """Bounded one-bond cleavage plus ring-opening two-cuts; full molecule included.

    Removing bonds and capping valences does not model every fragmentation reaction.
    A small hydrogen-transfer family below permits some capped/charged alternatives.
    """
    graph=wm.graph(smiles)
    if graph is None:return None
    mol=Chem.MolFromSmiles(graph['smiles'])
    if mol is None:return None
    parent_mass=rdMolDescriptors.CalcExactMolWt(mol)
    cfg=dict(forward_mass_scale=mass_scale,forward_count_scale=count_scale,max_atoms=max_atoms)
    entries={graph['smiles']:(parent_mass,_descriptor(mol,parent_mass,parent_mass,0,cfg))}
    bonds=list(mol.GetBonds())
    singles=[(b.GetIdx(),) for b in bonds if not b.IsInRing()]
    ring=[b.GetIdx() for b in bonds if b.IsInRing()]
    # Seeded identity-specific ordering spreads the bounded ring-pair budget over the graph.
    import hashlib
    rng=np.random.default_rng(int(hashlib.sha256(graph['smiles'].encode()).hexdigest()[:16],16))
    pairs=list(itertools.combinations(ring,2))
    if pairs:pairs=[pairs[int(i)] for i in rng.permutation(len(pairs))[:ring_pair_cap]]
    for cut in singles+pairs:
        editable=Chem.RWMol(mol)
        for idx in cut:
            b=mol.GetBondWithIdx(idx);editable.RemoveBond(b.GetBeginAtomIdx(),b.GetEndAtomIdx())
        try:
            fragments=Chem.GetMolFrags(editable.GetMol(),asMols=True,sanitizeFrags=False)
        except (RuntimeError,ValueError):continue
        if len(fragments)<2:continue
        for fragment in fragments:
            try:
                Chem.SanitizeMol(fragment)
                if not fragment.GetNumAtoms():continue
                value=Chem.MolToSmiles(fragment,canonical=True,isomericSmiles=False)
                mass=float(rdMolDescriptors.CalcExactMolWt(fragment))
                if mass<=0 or not np.isfinite(mass):continue
                entries.setdefault(value,(mass,_descriptor(fragment,mass,parent_mass,len(cut),cfg)))
            except (RuntimeError,ValueError):continue
        if len(entries)>=max_fragments:break
    # Deterministic but censored fragment vocabulary; count the raw/retained totals.
    order=[graph['smiles']]+sorted(k for k in entries if k!=graph['smiles'])
    kept=order[:max_fragments]
    return (np.array([entries[k][0] for k in kept],np.float32),
            np.array([entries[k][1] for k in kept],np.float32),
            dict(retained=len(kept),raw=len(entries),censored=len(entries)>max_fragments,
                 ring_pairs_examined=min(len(list(itertools.combinations(ring,2))),ring_pair_cap)))


class FragmentBank:
    def __init__(self,ctx):
        self.cfg=ctx['cfg'];self.folder=Path(ctx['out'])/'forward_fragments'
        self.folder.mkdir(parents=True,exist_ok=True)
        self.memory=OrderedDict();self.hits=0;self.misses=0

    def base(self,smiles):
        cfg=self.cfg;key=smiles_to_inchikey14(smiles)
        if key is None:raise ValueError('Invalid candidate passed to forward model')
        if key in self.memory:
            self.memory.move_to_end(key);self.hits+=1;return self.memory[key]
        path=self.folder/(key+'.npz')
        if path.exists():
            with np.load(path) as value:
                result=(value['mass'],value['features'],dict(raw=int(value['raw']),retained=len(value['mass']),censored=bool(value['censored'])))
        else:
            result=neutral_fragments(smiles,cfg['forward_max_fragments'],cfg['forward_ring_pair_cap'],
                                    cfg['forward_mass_scale'],cfg['forward_count_scale'],cfg['max_atoms'])
            if result is None:raise ValueError('Could not enumerate candidate fragments')
            temporary=path.with_name(path.stem+'.partial.npz')
            np.savez_compressed(temporary,mass=result[0],features=result[1],raw=result[2]['raw'],censored=result[2]['censored'])
            temporary.replace(path)
        self.memory[key]=result;self.misses+=1
        while len(self.memory)>cfg['forward_memory_cache']:self.memory.popitem(last=False)
        return result

    def peaks(self,smiles,adduct):
        cfg=self.cfg;base,features,diag=self.base(smiles)
        shift,parent_charge=rp.ADDUCT_SHIFTS.get(str(adduct),(None,None))
        if shift is None:return None
        proton=-cfg['forward_proton_mass'] if str(adduct).endswith('-') else cfg['forward_proton_mass']
        shifts=list(dict.fromkeys([proton,shift/parent_charge]))
        charges=[1] if parent_charge==1 else [1,parent_charge]
        masses=[];desc=[]
        for transfer,charge,ion in itertools.product(cfg['forward_hydrogen_transfers'],charges,range(len(shifts))):
            values=(base+transfer*cfg['forward_hydrogen_mass']+shifts[ion]*charge)/charge
            valid=values>0
            for pos in np.flatnonzero(valid):
                masses.append(float(values[pos]))
                desc.append([*features[pos],transfer/2.,float(charge),float(ion),0.])
        if not masses:return None
        # Coalescing exact mass hypotheses prevents duplicate graph paths buying probability.
        at={}
        for mass,feature in zip(masses,desc):
            at.setdefault(round(mass,cfg['forward_mass_decimals']),(mass,feature))
        values=[at[k] for k in sorted(at)]
        return np.array([v[0] for v in values],np.float32),np.array([v[1] for v in values],np.float32),diag


def metadata(row,cfg):
    result=np.zeros(len(cfg['forward_adducts'])+1+5,np.float32)
    adduct=str(row.adduct);at=cfg['forward_adducts'].index(adduct) if adduct in cfg['forward_adducts'] else len(cfg['forward_adducts'])
    result[at]=1.
    energy=getattr(row,'collision_energy_ev',None)
    values=np.asarray([] if energy is None else energy,dtype=float).reshape(-1)
    values=values[np.isfinite(values)]
    if len(values):result[-5:-2]=np.clip([values.mean(),values.min(),values.max()],0,cfg['forward_ce_clip'])/cfg['forward_ce_scale']
    else:result[-2]=1.
    result[-1]=-1. if str(getattr(row,'ionization_mode','')).lower().startswith('neg') else 1.
    return result


def observations(row,cfg):
    mz=np.asarray(row.ms2_mzs,dtype=float);intensity=np.asarray(row.ms2_normalized_intensities,dtype=float)
    if mz.shape!=intensity.shape:raise ValueError('Unaligned observed spectrum')
    valid=np.isfinite(mz)&np.isfinite(intensity)&(mz>0)&(intensity>0)
    mz,intensity=mz[valid],intensity[valid]
    take=np.argsort(-intensity,kind='stable')[:cfg['forward_observed_peaks']]
    mz,intensity=mz[take],np.sqrt(intensity[take])
    if not len(mz):return None
    return mz.astype(np.float32),(intensity/max(float(intensity.sum()),1e-12)).astype(np.float32)


def make_model(cfg):
    import torch
    from torch import nn
    import torch.nn.functional as F
    class Forward(nn.Module):
        def __init__(self):
            super().__init__();d=cfg['forward_width']
            self.atom=nn.ModuleList(nn.Embedding(n,d) for n in wm.ATOM_SIZES)
            self.bond=nn.ModuleList(nn.Embedding(n,d) for n in [5,2,2])
            self.messages=nn.ModuleList(nn.Linear(d*2,d) for _ in range(cfg['forward_layers']))
            self.updates=nn.ModuleList(nn.GRUCell(d,d) for _ in range(cfg['forward_layers']))
            self.norm=nn.LayerNorm(d)
            self.intensity=nn.Sequential(nn.Linear(d+19+len(cfg['forward_adducts'])+6,d*2),nn.GELU(),nn.Linear(d*2,1))
        def encode(self,batch):
            h=sum(layer(batch['atoms'][:,i]) for i,layer in enumerate(self.atom))
            edge=sum(layer(batch['bonds'][:,i]) for i,layer in enumerate(self.bond));src,dst=batch['edges']
            for message,update in zip(self.messages,self.updates):
                values=F.silu(message(torch.cat([h[src],edge],dim=-1)))
                aggregate=torch.zeros_like(h).index_add(0,dst,values.to(h.dtype))
                h=update(aggregate,h)
            h=self.norm(h);out=torch.zeros(len(batch['counts']),h.shape[1],dtype=h.dtype,device=h.device)
            out.index_add_(0,batch['which'],h)
            return out/batch['counts'][:,None]
        def forward(self,graphs,features,meta,mask):
            graph=self.encode(graphs)
            count=features.shape[1]
            values=torch.cat([graph[:,None].expand(-1,count,-1),features,meta[:,None].expand(-1,count,-1)],dim=-1)
            logits=self.intensity(values).squeeze(-1).float().masked_fill(mask,float('-inf'))
            return logits.softmax(-1)
    return Forward()


def collate(examples,bank,cfg,device):
    """Examples are (graph,SMILES,one measured spectrum); the last component is background."""
    import torch
    retained=[]
    for graph,smiles,row in examples:
        observation=observations(row,cfg);peaks=bank.peaks(smiles,row.adduct)
        if observation is None or peaks is None:continue
        retained.append((graph,peaks,observation,row))
    if not retained:raise ValueError('No supported adduct/nonempty spectrum in forward batch')
    n=len(retained);nf=max(len(v[1][0])+1 for v in retained);no=max(len(v[2][0]) for v in retained)
    feature=np.zeros((n,nf,19),np.float32);mass=np.zeros((n,nf),np.float32)
    mask=np.ones((n,nf),bool);observed=np.zeros((n,no),np.float32);weights=np.zeros((n,no),np.float32)
    meta=[];bg=np.zeros(n,np.int64);ranges=np.zeros(n,np.float32)
    for i,(_,peaks,obs,row) in enumerate(retained):
        m,f,_=peaks;count=len(m);feature[i,:count]=f;mass[i,:count]=m
        feature[i,count,-1]=1.;bg[i]=count;mask[i,:count+1]=False
        observed[i,:len(obs[0])]=obs[0];weights[i,:len(obs[1])]=obs[1]
        ranges[i]=max(float(row.precursor_mz),float(obs[0].max()),cfg['forward_background_min_range'])+cfg['forward_background_margin']
        meta.append(metadata(row,cfg))
    tensors={name:torch.as_tensor(value,device=device) for name,value in
             dict(features=feature,mass=mass,mask=mask,observed=observed,weights=weights,
                  metadata=np.stack(meta),background_index=bg,ranges=ranges).items()}
    tensors['graphs']=wm.collate_graphs([v[0] for v in retained],device)
    return tensors


def likelihood(probabilities,batch,cfg):
    import torch
    mass=batch['mass'].float();observed=batch['observed'].float()
    sigma=torch.maximum(mass*cfg['forward_fragment_ppm']*1e-6,torch.full_like(mass,cfg['forward_fragment_da']))
    distance=(observed[:,:,None]-mass[:,None,:])/sigma[:,None,:]
    kernel=torch.exp(-.5*distance.square())/(math.sqrt(2*math.pi)*sigma[:,None,:])
    positions=torch.arange(mass.shape[1],device=mass.device)[None,:]
    is_background=positions==batch['background_index'][:,None]
    kernel=kernel.masked_fill(batch['mask'][:,None,:]|is_background[:,None,:],0.)
    density=(kernel*probabilities[:,None,:]).sum(-1)
    background=probabilities.gather(1,batch['background_index'][:,None]).squeeze(1)
    density=density+background[:,None]/batch['ranges'][:,None]
    score=(batch['weights']*density.clamp_min(cfg['forward_density_floor']).log()).sum(-1)
    explained=((abs(distance)<=cfg['forward_match_sigma'])&~(batch['mask']|is_background)[:,None,:]).any(-1)
    coverage=(explained*batch['weights']).sum(-1)
    return score,coverage,background


class Scorer:
    def __init__(self,ctx,model,bank=None):
        self.ctx=ctx;self.cfg=ctx['cfg'];self.model=model;self.bank=bank or FragmentBank(ctx)
        self.last_diagnostics={}

    def __call__(self,key,rows,candidates):
        import torch
        if not candidates:return np.empty(0,np.float32)
        self.model.eval();cfg=self.cfg;device=self.ctx['device']
        total=np.zeros(len(candidates),np.float64);used=0;cover=[];background=[]
        for row in rows:
            if str(row.adduct) not in rp.ADDUCT_SHIFTS or observations(row,cfg) is None:continue
            values=[]
            for start in range(0,len(candidates),cfg['forward_score_batch']):
                part=candidates[start:start+cfg['forward_score_batch']]
                examples=[]
                for candidate in part:
                    index=self.ctx['pool'].at.get(candidate['key'])
                    graph=self.ctx['store'][index] if index is not None and self.ctx['store'].valid[index] else wm.graph(candidate['smiles'])
                    if graph is None:raise ValueError('Invalid graph survived candidate preparation')
                    examples.append((graph,candidate['smiles'],row))
                batch=collate(examples,self.bank,cfg,device)
                with torch.inference_mode():
                    p=self.model(batch['graphs'],batch['features'],batch['metadata'],batch['mask'])
                    score,coverage,bg=likelihood(p,batch,cfg)
                values.extend(score.cpu().numpy());cover.extend(coverage.cpu().numpy());background.extend(bg.cpu().numpy())
            total+=np.asarray(values);used+=1
        if not used:
            # Equal score = no forward evidence, never a dropped query or label-derived fallback.
            total[:]=0.
        else:total/=used
        self.last_diagnostics=dict(spectra_used=used,mean_candidate_explained_intensity=float(np.mean(cover)) if cover else 0.,
                                   mean_candidate_background=float(np.mean(background)) if background else 1.)
        if not np.isfinite(total).all():raise ValueError('Nonfinite forward scores')
        return total.astype(np.float32)


def _selection_mrr(ctx,scorer,cases):
    case=cases['C2'];values=[]
    iterator=ctx.get('progress',lambda it,**kw:it)(case['nodes'].items(),desc='Forward checkpoint C2')
    for key,node in iterator:
        score=scorer(key,case['queries'][key],node['states'])
        order=[r['key'] for r,_ in sorted(zip(node['states'],score),key=lambda x:(-float(x[1]),x[0]['key']))]
        order=list(dict.fromkeys(order+[r['key'] for r in node['tail']]))[:ctx['cfg']['slots']]
        values.append(n72.key_rr(order,case['answers'][key]))
    return float(np.mean(values)) if values else 0.


def train(ctx,calibration,progress):
    import torch
    from . import large_gain_common as lg
    cfg=ctx['cfg'];device=ctx['device'];folder=Path(ctx['out'])/'forward_training';folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(cfg['forward_seed']);torch.cuda.manual_seed_all(cfg['forward_seed'])
    rng=np.random.default_rng(cfg['forward_seed']);model=make_model(cfg).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['forward_lr'],weight_decay=cfg['forward_weight_decay'])
    bank=FragmentBank(ctx);scorer=Scorer(ctx,model,bank)
    keys=ctx['train_keys'];np_set=set(ctx['frame'].loc[ctx['frame'].ingest_lib.isin(cfg['forward_np_libraries']),'canonical_key'])
    np_keys=sorted(set(keys)&np_set)
    if not keys:raise ValueError('No permitted forward training identities')
    start=0;best=-np.inf;history=[]
    use_bf16=bool(device=='cuda' and cfg['forward_bf16'] and torch.cuda.is_bf16_supported())
    checkpoint=folder/'resume.pt';best_file=folder/'best.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        rng.bit_generator.state=state['numpy_rng'];torch.set_rng_state(state['torch_rng'])
        if device=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
        start=state['step'];best=state['best'];history=state['history'];use_bf16=state['use_bf16']
    started=time.perf_counter();saved_at=started;losses=[];coverage=[]
    def save(step):
        wt.save_torch(dict(step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),best=best,history=history,
            numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None,use_bf16=use_bf16),checkpoint)
    for step in progress(range(start,cfg['forward_steps']),desc='exp_050 forward intensity training'):
        model.train();examples=[];attempts=0
        while len(examples)<cfg['forward_batch_size'] and attempts<cfg['forward_batch_size']*cfg['forward_batch_retries']:
            attempts+=1;source=np_keys if np_keys and rng.random()<cfg['forward_np_share'] else keys
            key=source[int(rng.integers(len(source)))];rows=lg.rows(ctx,key,rng)
            supported=[r for r in rows if str(r.adduct) in rp.ADDUCT_SHIFTS and observations(r,cfg) is not None]
            if not supported:continue
            row=supported[int(rng.integers(len(supported)))];index=ctx['pool'].at[key]
            examples.append((ctx['store'][index],ctx['pool'].smiles[index],row))
        if not examples:raise ValueError('No eligible training spectra after adduct/peak checks')
        batch=collate(examples,bank,cfg,device);optimizer.zero_grad(set_to_none=True)
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16) if use_bf16 else nullcontext():
                probabilities=model(batch['graphs'],batch['features'],batch['metadata'],batch['mask'])
            score,explained,_=likelihood(probabilities,batch,cfg);loss=-score.mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite forward loss')
            loss.backward()
        except RuntimeError:
            if not use_bf16:raise
            # Optional mixed precision retries this same batch in FP32, without an update.
            use_bf16=False;optimizer.zero_grad(set_to_none=True)
            probabilities=model(batch['graphs'],batch['features'],batch['metadata'],batch['mask'])
            score,explained,_=likelihood(probabilities,batch,cfg);loss=-score.mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite forward loss in FP32')
            loss.backward();print('Forward training: BF16 unavailable for this path; using FP32.',flush=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['forward_grad_clip']);optimizer.step()
        losses.append(float(loss.detach().cpu()));coverage.append(float(explained.mean().detach().cpu()))
        if step+1==start+cfg['forward_timing_steps']:
            seconds=(time.perf_counter()-started)/cfg['forward_timing_steps']
            print(f'\nForward {seconds:.3f}s/update; train-only projection {seconds*cfg["forward_steps"]/3600:.2f}h; excludes calibration/I/O.',flush=True)
        validate=(step+1)%cfg['forward_validate_every']==0 or step+1==cfg['forward_steps']
        if validate:
            value=_selection_mrr(ctx,scorer,calibration)
            if value>best:
                best=value;wt.save_torch({k:v.detach().cpu() for k,v in model.state_dict().items()},best_file)
            record=dict(step=step+1,calibration_C2_mrr=value,best=best,
                        recent_loss=float(np.mean(losses[-cfg['forward_validate_every']:])),
                        recent_grammar_explained_intensity=float(np.mean(coverage[-cfg['forward_validate_every']:])))
            history.append(record);n72.atomic_json(record,folder/'progress.json');print(record,flush=True)
        if validate or time.perf_counter()-saved_at>=cfg['forward_checkpoint_minutes']*60:
            save(step+1);saved_at=time.perf_counter()
    if not best_file.exists():raise ValueError('No selected forward checkpoint; inspect training output')
    model.load_state_dict(torch.load(best_file,map_location=device,weights_only=True));model.eval()
    n72.atomic_json(dict(history=history,precision='bf16' if use_bf16 else 'fp32',
                        training_identities=len(keys),np_like_training_identities=len(np_keys),
                        excludes_all_np_report_identities=True),folder/'training_summary.json')
    return model


def _standardize(values,floor):
    values=np.asarray(values,dtype=float)
    return (values-values.mean())/max(float(values.std()),floor) if len(values) else values


def make_score(ctx,model,weight=1.,cache_name='forward_scores'):
    cfg=ctx['cfg'];forward=Scorer(ctx,model)
    cache=Path(ctx['out'])/cache_name;cache.mkdir(parents=True,exist_ok=True)
    import hashlib
    def score(key,rows,candidates):
        if not candidates:return np.empty(0,np.float32)
        # Query spectra AND ordered candidate identities define reuse, including C1 half-spectra.
        digest=hashlib.sha256()
        digest.update(key.encode());digest.update('|'.join(r['key'] for r in candidates).encode())
        for row in rows:
            digest.update(np.asarray(row.ms2_mzs,np.float64).tobytes())
            digest.update(np.asarray(row.ms2_normalized_intensities,np.float64).tobytes())
            digest.update(str(row.adduct).encode());digest.update(str(getattr(row,'collision_energy_ev',None)).encode())
        path=cache/(digest.hexdigest()+'.json')
        if path.exists():raw=np.asarray(json.loads(path.read_text())['scores'],np.float32)
        else:
            raw=forward(key,rows,candidates)
            n72.atomic_json(dict(scores=raw.tolist(),diagnostics=forward.last_diagnostics),path)
        inverse=np.asarray([np.mean(r['scores']) for r in candidates])
        return (1-weight)*_standardize(inverse,cfg['score_std_floor'])+weight*_standardize(raw,cfg['score_std_floor'])
    score.forward=forward
    return score


def select(ctx,model,calibration,progress):
    from . import large_gain_common as lg
    records=[];baseline={}
    policies=list(itertools.product(ctx['cfg']['forward_mix_grid'],ctx['cfg']['fusion_variants']))
    for weight,fusion in progress(policies,desc='Forward/inverse calibration mixtures'):
        policy=dict(fusion=fusion,generation='off',forward_weight=weight)
        metrics,_,_=lg.evaluate(ctx,calibration,make_score(ctx,model,weight),policy)
        if weight==0:baseline[fusion]=metrics
        if fusion not in baseline:raise ValueError('forward_mix_grid must begin with zero')
        eligible=metrics['C1']['mrr']>=baseline[fusion]['C1']['mrr']-ctx['cfg']['forward_max_c1_regret']
        records.append(dict(policy=policy,metrics=metrics,eligible=eligible))
    choices=[r for r in records if r['eligible']]
    choices.sort(key=lambda r:(-r['metrics']['macro_proxy_mrr'],r['policy']['forward_weight']))
    selected=choices[0]['policy']
    n72.atomic_json(dict(selected=selected,grid=records,note='Calibration only; NP report not used.'),Path(ctx['out'])/'forward_policy.json')
    return selected,records


def run_report(ctx,model,cases,policy):
    from . import large_gain_common as lg
    mixed=make_score(ctx,model,policy['forward_weight'])
    result=lg.compare(ctx,cases,mixed,policy)
    standalone,table,_=lg.evaluate(ctx,cases,make_score(ctx,model,1.),dict(policy,forward_weight=1.))
    n72.save_frame(table,Path(ctx['out'])/'forward_standalone_report.parquet')
    result['forward_standalone']=standalone
    result['selected_forward_weight']=policy['forward_weight']
    result['forward_limitations']=[
        'Bounded cleavage/H-transfer grammar omits many rearrangements and radical/ion pathways.',
        'Fragment targets are weak mass matches, not experimentally assigned fragment labels.',
        'Uniform background accounts for every unmatched retained observation; top-peak truncation remains explicit.',
        'No new candidate identities are created: deleted-C3 reach remains zero.',
        'The NP examples informed development; this is iterative development, not a fresh holdout.',
        'Published forward-model benchmarks do not predict CASMI performance; no external weights were used.']
    n72.atomic_json(result,Path(ctx['out'])/'forward_metrics.json')
    return result
