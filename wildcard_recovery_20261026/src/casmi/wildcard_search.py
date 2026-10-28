"""Molecular Sudoku: prediction-only virtual chemistry and bounded joint inference.

These are candidate proposals, not claimed biosynthetic reactions. Every retained
product is sanitized, connected, metric-deduped and mass checked. No answer/formula
argument is accepted anywhere in the deployment path.
"""
from __future__ import annotations
from functools import lru_cache
import itertools
import time
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from . import wildcard_model as wm, next72 as n72, repair_probe as repair
from . import ranker_prod as rp, layer_a
from .metric import smiles_to_inchikey14, dedupe_candidates


def neutral(rows):
    values=[m for m in (rp.query_mass(r,{}) for r in rows) if np.isfinite(m)]
    return float(np.median(values)) if values else float('nan')


def shifted_cosine(rows_a,rows_b,delta,cfg):
    """Small own greedy alignment; direct and neutral-mass-shifted fragment matches."""
    best=0.
    for a,b in itertools.product(rows_a[:cfg['network_spectra']],rows_b[:cfg['network_spectra']]):
        am,ai=layer_a.curate(a.ms2_mzs,a.ms2_normalized_intensities,top_n=cfg['network_peaks'])
        bm,bi=layer_a.curate(b.ms2_mzs,b.ms2_normalized_intensities,top_n=cfg['network_peaks'])
        if not len(am) or not len(bm):
            continue
        ai=np.sqrt(ai);bi=np.sqrt(bi)
        ai/=max(np.linalg.norm(ai),1e-9);bi/=max(np.linalg.norm(bi),1e-9)
        difference=bm[None,:]-am[:,None]
        ok=(abs(difference)<=cfg['fragment_tolerance']) | (abs(difference-delta)<=cfg['fragment_tolerance'])
        ix,jx=np.where(ok)
        pairs=sorted(zip(ix,jx),key=lambda p:(-ai[p[0]]*bi[p[1]],p[0],p[1]))
        used_a,used_b=set(),set();score=0.;matched=0
        for i,j in pairs:
            if i not in used_a and j not in used_b:
                used_a.add(i);used_b.add(j);score+=float(ai[i]*bi[j]);matched+=1
        if matched>=cfg['network_min_matches']:
            best=max(best,score)
    return best


def transformation_deltas(cfg):
    masses=[2.01565006446]
    for fragment in cfg['graft_fragments']:
        masses.append(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(fragment))-2.01565006446)
    return sorted(set(masses))


def query_network(queries,cfg):
    keys=sorted(queries)
    mass={k:neutral(queries[k]) for k in keys}
    deltas=transformation_deltas(cfg)
    edges=[]
    for i,j in itertools.combinations(keys,2):
        delta=mass[j]-mass[i]
        tol=cfg['edge_mass_da']+cfg['candidate_ppm']*max(mass[i],mass[j])*1e-6
        if not np.isfinite(delta) or not any(abs(abs(delta)-d)<=tol for d in deltas):
            continue
        sim=shifted_cosine(queries[i],queries[j],delta,cfg)
        if sim>=cfg['network_similarity']:
            edges.append(dict(a=i,b=j,similarity=float(sim),delta=float(delta)))
    # Mutual top-k, selected on INPUTS alone. No claim that edges prove a family.
    top={k:set() for k in keys}
    for k in keys:
        neighbours=sorted([e for e in edges if k in (e['a'],e['b'])],
                           key=lambda e:(-e['similarity'],e['a'],e['b']))[:cfg['network_degree']]
        top[k]={e['b'] if e['a']==k else e['a'] for e in neighbours}
    edges=[e for e in edges if e['b'] in top[e['a']] and e['a'] in top[e['b']]]
    return mass,edges


def edits(smiles,target,cfg):
    """Bounded grafting, terminal cleavage, redox and same-formula rewiring."""
    start=time.perf_counter(); source=wm.graph(smiles)
    if source is None or not np.isfinite(target):
        return [],dict(attempts=0,censored=False,seconds=0.)
    mol=Chem.MolFromSmiles(source['smiles'])
    initial=rdMolDescriptors.CalcExactMolWt(mol)
    tolerance=target*cfg['candidate_ppm']*1e-6
    output={};attempts=0;censored=False

    def keep(candidate,op):
        if candidate is None:
            return
        try:
            Chem.SanitizeMol(candidate)
            if len(Chem.GetMolFrags(candidate))!=1 or candidate.GetNumAtoms()>cfg['max_atoms']:
                return
            if abs(rdMolDescriptors.CalcExactMolWt(candidate)-target)>tolerance:
                return
            smi=n72.canonical_smiles(Chem.MolToSmiles(candidate,isomericSmiles=False))
            key=smiles_to_inchikey14(smi)
            if key and key!=smiles_to_inchikey14(smiles):
                output.setdefault(key,(smi,op))
        except (ValueError,RuntimeError):
            return

    for fragment in cfg['graft_fragments']:
        frag=Chem.MolFromSmiles(fragment)
        expected=rdMolDescriptors.CalcExactMolWt(frag)-2.01565006446
        if abs(initial+expected-target)>tolerance:
            continue
        for atom in mol.GetAtoms():
            if attempts>=cfg['edit_attempts'] or time.perf_counter()-start>=cfg['edit_seconds']:
                censored=True;break
            # The hand-written vocabulary permits C/O/N/S H substitution. It is
            # deliberately broader than enzyme chemistry; the spectrum scorer must reject decoys.
            if atom.GetAtomicNum() not in (6,7,8,16) or atom.GetTotalNumHs()<1:
                continue
            attempts+=1
            try:
                edit=Chem.RWMol(Chem.CombineMols(mol,frag))
                edit.AddBond(atom.GetIdx(),mol.GetNumAtoms(),Chem.BondType.SINGLE)
                keep(edit.GetMol(),'graft:'+fragment)
            except (ValueError,RuntimeError):
                pass
        if censored:
            break
    if not censored and target<initial+tolerance:
        for bond in mol.GetBonds():
            if attempts>=cfg['edit_attempts'] or time.perf_counter()-start>=cfg['edit_seconds']:
                censored=True;break
            if bond.IsInRing() or bond.GetBondType()!=Chem.BondType.SINGLE:
                continue
            attempts+=1
            try:
                edit=Chem.RWMol(mol)
                edit.RemoveBond(bond.GetBeginAtomIdx(),bond.GetEndAtomIdx())
                fragments=Chem.GetMolFrags(edit.GetMol(),asMols=True,sanitizeFrags=True)
                for product in fragments:
                    keep(product,'terminal-cleavage')
            except (ValueError,RuntimeError):
                pass
    if not censored and abs(abs(target-initial)-2.01565006446)<=tolerance:
        for bond in mol.GetBonds():
            if attempts>=cfg['edit_attempts'] or time.perf_counter()-start>=cfg['edit_seconds']:
                censored=True;break
            if bond.GetIsAromatic():
                continue
            old=bond.GetBondType()
            new=(Chem.BondType.DOUBLE if target<initial and old==Chem.BondType.SINGLE else
                 Chem.BondType.SINGLE if target>initial and old==Chem.BondType.DOUBLE else None)
            if new is not None:
                attempts+=1
                edit=Chem.RWMol(mol)
                edit.GetBondBetweenAtoms(bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()).SetBondType(new)
                keep(edit.GetMol(),'redox-bond-unit')
    if abs(target-initial)<=tolerance and cfg['switches']:
        values,diag=repair.switches(smiles,cfg['switch_attempts'],cfg['switch_products'],
                                    max(.01,cfg['edit_seconds']-(time.perf_counter()-start)),True)
        attempts+=diag['attempts'];censored |= diag['truncated']
        for smi in values:
            keep(Chem.MolFromSmiles(smi),'formula-preserving-switch')
    chosen=sorted(output)
    censored |= len(chosen)>cfg['edit_products']
    return [output[k] for k in chosen[:cfg['edit_products']]],dict(
        attempts=attempts,censored=bool(censored),seconds=time.perf_counter()-start,
        unique_before_cap=len(chosen))


def joint_scores(states,edges,policy,cfg):
    """Bounded max-sum messages: chemistry certificates supply compatibility, not truth."""
    unary={}
    for key,rows in states.items():
        values=np.array([r['unary']+policy['generated_offset']*int(r['generated'])+
                         policy['anchor_bonus']*int(r.get('library_score',0.)>=policy['anchor_tau'])
                         for r in rows],dtype=float)
        unary[key]=values
    messages={};matrices={};indices={k:{r['key']:i for i,r in enumerate(v)} for k,v in states.items()}
    for edge in edges:
        a,b=edge['a'],edge['b']
        matrix=np.zeros((len(states[a]),len(states[b])),np.float32)
        for i,row in enumerate(states[a]):
            for parent in row['parents']:
                if parent['query']==b and parent['key'] in indices[b]:
                    matrix[i,indices[b][parent['key']]]=1.
        for j,row in enumerate(states[b]):
            for parent in row['parents']:
                if parent['query']==a and parent['key'] in indices[a]:
                    matrix[indices[a][parent['key']],j]=1.
        weight=policy['network_weight']*edge['similarity']
        matrices[a,b]=matrix*weight;matrices[b,a]=matrix.T*weight
        messages[a,b]=np.zeros(len(states[b]));messages[b,a]=np.zeros(len(states[a]))
    for _ in range(cfg['message_rounds']):
        fresh={}
        for (a,b),matrix in matrices.items():
            belief=unary[a].copy()
            for (other,target),value in messages.items():
                if target==a and other!=b:
                    belief+=value
            proposal=(belief[:,None]+matrix).max(0)-belief.max()
            proposal=np.clip(proposal,0.,cfg['message_cap'])
            fresh[a,b]=cfg['message_damping']*messages[a,b]+(1-cfg['message_damping'])*proposal
        messages=fresh
    result={k:v.copy() for k,v in unary.items()}
    for (_,target),value in messages.items():
        result[target]+=value
    return result


class Engine:
    def __init__(self,models,vectors,pool,store,cfg,device='cpu'):
        self.models,self.vectors,self.pool,self.store,self.cfg,self.device=models,vectors,pool,store,cfg,device

    def query_vectors(self,tokens):
        import torch
        out=[]
        with torch.no_grad():
            for model in self.models:
                x,mask=wm.collate_spectra([tokens],self.device)
                _,q=model.encode_spectra(x,mask)
                out.append(q[0].float().cpu().numpy())
        return out

    def screen(self,mass,q,count,wide=False,exclude=None):
        exclude=set() if exclude is None else exclude
        if np.isfinite(mass):
            if wide:
                lo,hi=np.searchsorted(self.pool.mass,[mass-self.cfg['wide_mass_da'],mass+self.cfg['wide_mass_da']])
                ids=np.arange(lo,hi)
            else:
                ids=self.pool.window(mass,self.cfg['candidate_ppm'])
        else:
            ids=np.arange(min(len(self.pool.keys),self.cfg['invalid_mass_filler']))
        ids=np.array([i for i in ids if self.store.valid[i] and self.pool.keys[i] not in exclude],dtype=int)
        if not len(ids):
            return [],len(ids)
        value=sum(np.asarray(v[ids],np.float32)@z for v,z in zip(self.vectors,q))/len(q)
        order=sorted(zip(ids,value),key=lambda x:(-float(x[1]),self.pool.keys[int(x[0])]))
        return [int(i) for i,_ in order[:count]],len(ids)

    def prepare(self,queries,library=None,exclude=None,progress=lambda x:x,deadline=None):
        """One shared candidate universe; policy tuning later never adds a true answer."""
        cfg=self.cfg;exclude=set() if exclude is None else set(exclude)
        masses,edges=query_network(queries,cfg)
        states={};tokens={};wide_seeds={};timings=[];stats={};started=time.perf_counter()
        for key in progress(sorted(queries)):
            tic=time.perf_counter();tokens[key]=wm.spectrum(queries[key],cfg)
            expired=deadline is not None and time.perf_counter()>=deadline
            if expired:
                ids,wide,window=[],[],0
            else:
                q=self.query_vectors(tokens[key])
                ids,window=self.screen(masses[key],q,cfg['rerank_candidates'],False,exclude)
                wide,_=self.screen(masses[key],q,cfg['wide_seeds'],True,exclude)
            wide_seeds[key]=wide
            library_scores={}
            if library is not None and not expired:
                library_scores=layer_a.fuse_max([library.match(r.ms2_mzs,r.ms2_normalized_intensities,
                    r.ionization_mode,r.adduct,r.precursor_mz,same_adduct=True) for r in queries[key]])
                candidates=[self.pool.at[k] for k in layer_a.rank_keys(library_scores,cfg['library_candidates'])
                            if k in self.pool.at and self.store.valid[self.pool.at[k]] and k not in exclude]
                ids=list(dict.fromkeys(ids+candidates))
            if len(ids)<cfg['slots']:
                fallback_mass=masses[key] if np.isfinite(masses[key]) else float(np.median(self.pool.mass))
                fill=[int(i) for i in self.pool.nearest(fallback_mass,cfg['slots']*cfg['filler_multiplier'])
                      if self.store.valid[int(i)] and self.pool.keys[int(i)] not in exclude]
                ids=list(dict.fromkeys(ids+fill))
            if len(ids)<cfg['slots']:
                raise ValueError('pool cannot provide 25 valid metric-distinct fallback structures')
            score=(np.zeros(len(ids),np.float32) if expired else
                   wm.score_candidates(self.models,tokens[key],[self.store[i] for i in ids],cfg,self.device))
            centre=float(score.mean());spread=max(float(score.std()),cfg['score_std_floor'])
            order=sorted(zip(ids,score),key=lambda p:(-float(p[1]),self.pool.keys[p[0]]))
            states[key]=[dict(key=self.pool.keys[i],smiles=self.pool.smiles[i],
                unary=float((s-centre)/spread),raw_score=float(s),generated=False,
                library_score=float(library_scores.get(self.pool.keys[i],0.)),parents=[],path=[key],depth=0)
                for i,s in order]
            stats[key]=dict(window=window,screen_keys=[self.pool.keys[i] for i in ids],
                centre=centre,spread=spread,invalid_mass=not np.isfinite(masses[key]),
                edit_attempts=0,edit_censored=0,generated_unique=0,budget_fallback=bool(expired))
            timings.append(time.perf_counter()-tic)
            if len(timings)==cfg['timing_queries']:
                print(f'Wildcard unary: {np.mean(timings):.2f}s/query; '
                      f'400-query projection {np.mean(timings)*400/3600:.2f}h before search')
        # Proposals from the node's own wide database relatives work without any batch edge.
        # Cross-node proposals carry explicit graph transformation certificates.
        neighbours={k:[] for k in queries}
        for e in edges:
            neighbours[e['a']].append(e['b']);neighbours[e['b']].append(e['a'])
        for depth in range(1,cfg['generation_rounds']+1):
            snapshot={k:sorted(v,key=lambda r:(-r['unary'],r['key']))[:cfg['family_seeds']]
                      for k,v in states.items()}
            for key in progress(sorted(queries)):
                if deadline is not None and time.perf_counter()>=deadline:
                    stats[key]['search_skipped_on_budget']=True
                    continue
                proposed={}
                sources=[]
                if depth==1:
                    sources.extend((key,dict(key=self.pool.keys[i],smiles=self.pool.smiles[i],
                        path=[key],depth=0),False) for i in wide_seeds[key])
                sources.extend((key,row,False) for row in snapshot[key])
                for other in neighbours[key]:
                    sources.extend((other,row,True) for row in snapshot[other]
                                   if key not in row['path'])
                existing={r['key']:r for r in states[key]}
                for other,parent,is_cross in sources:
                    if deadline is not None and time.perf_counter()>=deadline:
                        stats[key]['search_skipped_on_budget']=True;break
                    values,diag=edits(parent['smiles'],masses[key],cfg)
                    stats[key]['edit_attempts']+=diag['attempts']
                    stats[key]['edit_censored']+=int(diag['censored'])
                    for smi,operator in values:
                        identity=smiles_to_inchikey14(smi)
                        if identity==parent['key']:
                            continue
                        # exclude removes targets from DATABASE access only. Generated identities
                        # are NEVER filtered against held-out answer keys: recovering one is the task.
                        certificate=dict(query=other,key=parent['key'],operator=operator)
                        if identity in existing:
                            if is_cross and certificate not in existing[identity]['parents']:
                                existing[identity]['parents'].append(certificate)
                        else:
                            row=proposed.setdefault(identity,dict(key=identity,smiles=smi,
                                generated=True,library_score=0.,parents=[],
                                path=list(parent['path'])+([key] if is_cross else []),depth=depth))
                            if is_cross and certificate not in row['parents']:
                                row['parents'].append(certificate)
                        if len(proposed)>=cfg['generated_candidates']:
                            stats[key]['proposal_cap_hit']=True;break
                    if len(proposed)>=cfg['generated_candidates']:
                        break
                rows=[proposed[k] for k in sorted(proposed)]
                rows=[r for r in rows if wm.graph(r['smiles']) is not None]
                if rows:
                    score=wm.score_candidates(self.models,tokens[key],[wm.graph(r['smiles']) for r in rows],
                                               cfg,self.device)
                    for row,value in zip(rows,score):
                        row['raw_score']=float(value)
                        row['unary']=float((value-stats[key]['centre'])/stats[key]['spread'])
                    states[key].extend(rows);stats[key]['generated_unique']+=len(rows)
                    # Keep all screened DB states so generation cannot hide a screening failure.
                    db=[r for r in states[key] if not r['generated']]
                    generated=sorted([r for r in states[key] if r['generated']],
                                     key=lambda r:(-r['unary'],r['key']))[:cfg['generated_candidates']]
                    states[key]=db+generated
        return dict(states=states,edges=edges,stats=stats,seconds=time.perf_counter()-started,
                    note='Prediction-only candidate universe. Database deletion is a proxy, not genuine C3 novelty.')

    def predict(self,prepared,policy):
        values=joint_scores(prepared['states'],prepared['edges'],policy,self.cfg)
        result={}
        for key,rows in prepared['states'].items():
            order=sorted(zip(rows,values[key]),key=lambda r:(-float(r[1]),r[0]['key']))
            result[key]=dedupe_candidates([r['smiles'] for r,_ in order],self.cfg['slots'])
            if len(result[key])!=self.cfg['slots']:
                raise ValueError('wildcard failed to fill all 25 distinct slots')
        return result
