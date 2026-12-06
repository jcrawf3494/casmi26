"""Offline CASMI retrieval with open five-fold spectra models and measured analogues."""
import importlib.util
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdChemReactions, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from tqdm.auto import tqdm

from casmi import chem, fpnet

TAUT = rdMolStandardize.TautomerEnumerator()
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
DELTAS = (0., 2.01565, 14.01565, 15.994915, 28.0313, 42.010565, 79.956815,
          132.042259, 146.057909, 162.052824, 176.032088)
EDITS = [(14.01565, '[O;H1:1]>>[O:1]C'), (-14.01565, '[O:1][CH3]>>[OH:1]'),
         (15.994915, '[cH:1]>>[c:1]O'), (15.994915, '[C;H1,H2,H3:1]>>[C:1]O'),
         (2.01565, '[C:1]=[C:2]>>[C:1][C:2]'), (-2.01565, '[CH:1]([OH:2])>>[C:1]=[O:2]'),
         (42.010565, '[O;H1:1]>>[O:1]C(=O)C'),
         (162.052824, '[O;H1:1]>>[O:1]C1OC(CO)C(O)C(O)C1O'),
         (146.057909, '[O;H1:1]>>[O:1]C1OC(C)C(O)C(O)C1O'),
         (132.042259, '[O;H1:1]>>[O:1]C1OCC(O)C(O)C1O')]
REACTIONS = [(d, rdChemReactions.ReactionFromSmarts(s)) for d, s in EDITS]


@lru_cache(maxsize=24000)
def canonical(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    mol = TAUT.Canonicalize(mol)
    key = Chem.MolToInchiKey(mol)[:14]
    if not key:
        return None
    return key, Chem.MolToSmiles(mol), rdMolDescriptors.CalcExactMolWt(mol), MORGAN.GetFingerprint(mol)


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def zscore(values):
    v = np.asarray(values, np.float64)
    return (v-v.mean()) / max(float(v.std()), 1e-5)


def near_indices(axis, center, ppm):
    radius = center * ppm * 1e-6
    return slice(np.searchsorted(axis, center-radius), np.searchsorted(axis, center+radius, side="right"))


def peaks(mz, intensity, prec):
    m, w = np.asarray(mz, float), np.asarray(intensity, float)
    keep = np.isfinite(m) & np.isfinite(w) & (m > 0) & (w > 0) & (m < prec-1.5)
    m, w = m[keep], w[keep]
    take = np.argsort(w, kind="stable")[-80:]
    take = take[np.argsort(m[take], kind="stable")]
    w = np.sqrt(w[take])
    return m[take], w / max(1e-12, np.linalg.norm(w))


def align(a, aw, b, bw):
    if min(len(a),len(b)) < 3:
        return 0.
    j = np.searchsorted(b, a)
    left, right = np.maximum(j-1, 0), np.minimum(j, len(b)-1)
    j = np.where(np.abs(b[left]-a) < np.abs(b[right]-a), left, right)
    ok = np.abs(a-b[j]) < np.maximum(.008, a*18e-6)
    if np.count_nonzero(ok) < 3:
        return 0.
    # One measured peak can support at most one matched pair.
    maxima = np.zeros(len(b))
    np.maximum.at(maxima, j[ok], (aw[ok]*bw[j[ok]]))
    return maxima.sum() * min(1., np.count_nonzero(maxima)/6.)


def make_query(frame):
    rows = list(frame.itertuples(index=False))
    masses = chem.neutral_mass(frame.precursor_mz, frame.adduct)
    corrected = masses - np.where(frame.adduct.eq('[M+H]+'), .000707,
                                  np.where(frame.adduct.eq('[M-H]-'), .000204, 0.))
    valid = corrected[np.isfinite(corrected) & (corrected > 0)]
    if not len(valid):
        # Unknown annotations: the dominant polarity supplies the proton-carrier hypothesis.
        sign = np.where(frame.ionization_mode.eq("positive"), 1., -1.)
        valid = (frame.precursor_mz - sign*chem.PROTON).to_numpy()
    votes = np.sum(abs(valid[:,None]-valid) <= np.maximum(.003,valid*15e-6), axis=1)
    seed = valid[np.argmax(votes)]
    center = np.median(valid[abs(valid-seed) <= max(.003,seed*15e-6)])
    spectra = [(r.adduct, str(r.ionization_mode), float(r.precursor_mz),
                *peaks(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz)) for r in rows]
    return dict(center=float(center),rows=rows,spectra=spectra)


def fp_item(mz, it, r, merged):
    m,w = fpnet.prep_peaks(mz, it, r.precursor_mz)
    ce = np.atleast_1d(np.asarray(r.collision_energy_ev, float))
    ce = ce[np.isfinite(ce)]
    return dict(mz=m,it=w,prec=float(r.precursor_mz),adduct_ix=chem.adduct_index(r.adduct),
                ce=float(ce.mean()) if len(ce) else 0., ce_known=float(bool(len(ce))),
                n_merged=min(8,merged),mode=1. if r.ionization_mode=="positive" else -1.)


def molecular_logits(q, bank):
    grouped = defaultdict(list)
    for r in q["rows"]:
        grouped[r.adduct].append(r)
    predictions = []
    for rows in grouped.values():
        items = [fp_item(r.ms2_mzs,r.ms2_normalized_intensities,r,1) for r in rows]
        items = [v for v in items if len(v['mz'])]
        if not items:
            continue
        mz = np.concatenate([np.asarray(r.ms2_mzs,float) for r in rows])
        w = np.concatenate([np.asarray(r.ms2_normalized_intensities,float) for r in rows])
        use = np.isfinite(mz) & np.isfinite(w) & (w > 0)
        if not use.any():
            continue
        bins, inverse = np.unique(np.rint(mz[use]*100).astype(int), return_inverse=True)
        merged = fp_item(bins/100,np.bincount(inverse,weights=w[use]),rows[0],len(rows))
        values = bank.logits(items+[merged])
        predictions.append(.5*(values[:-1].mean(0)+values[-1]))
    return np.mean(predictions,axis=0) if predictions else np.zeros(bank.nbits,np.float32)


class Contrastive:
    def __init__(self, bundle, device, kit=None):
        self.device = device
        kit = kit or bundle
        cfg = json.loads((kit/'config.json').read_text())
        used = bundle/'config_used.json'
        if used.exists():
            actual = json.loads(used.read_text())
            cfg.update({k:actual[k] for k in cfg if k in actual})
        self.cfg = cfg
        self.feat = load_source('exp188_features',kit/'features.py')
        self.model = load_source('exp188_model',kit/'model.py').SpectrumCandidateModel(cfg).to(device)
        state = torch.load(bundle/'final_model.pt',map_location='cpu',weights_only=True)
        self.model.load_state_dict(state['state_dict'])
        self.model.eval()

    @torch.inference_mode()
    def scores(self, q, fps):
        f = self.feat
        views = defaultdict(list)
        for r in q["rows"]:
            if not len(r.ms2_mzs):
                continue
            p,n = f.peaks(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz,self.cfg['max_peaks'])
            if n >= self.cfg['min_peaks']:
                meta,ad = f.metadata(r.precursor_mz,r.adduct,r.ionization_mode,r.collision_energy_ev)
                views[r.adduct].append((p,n,meta,ad))
        if not views:
            return np.zeros(len(fps))
        inputs = torch.as_tensor(fps,dtype=torch.float32,device=self.device)
        embeds = self.model.encode_molecules(inputs)
        output = []
        for rows in views.values():
            args = [torch.as_tensor(np.stack(x),device=self.device) for x in zip(*rows)]
            z,p = self.model.encode_spectra(*args)
            scores = (z @ embeds.T)/self.cfg['temperature'] + self.cfg['fp_score_weight']*(p @ inputs.T)/inputs.shape[1]
            output.append(scores.mean(0).cpu().numpy())
        return np.mean(output,axis=0)


def library(path, queries, cfg):
    # Index query mass and biochemical mass differences. Stream each reference spectrum once.
    windows = sorted((q['center']+shift,i,shift) for i,q in enumerate(queries)
                     for shift in sorted({0., *DELTAS, *[-d for d in DELTAS]}) if q['center']+shift>0)
    axis = np.asarray([a for a,_,_ in windows])
    hits = [dict() for _ in queries]
    cols = ['adduct','precursor_mz','ionization_mode','normalized_smiles','ms2_mzs','ms2_normalized_intensities']
    for batch in tqdm(pq.ParquetFile(path).iter_batches(columns=cols,batch_size=8192),desc="Measured library"):
        ad, prec = batch.column('adduct').to_numpy(zero_copy_only=False),batch.column('precursor_mz').to_numpy(zero_copy_only=False)
        mass = chem.neutral_mass(prec,ad)
        radius = np.maximum(.003, mass*cfg['reference_ppm']*1e-6)
        lo,hi = np.searchsorted(axis,mass-radius),np.searchsorted(axis,mass+radius,'right')
        for j in np.flatnonzero(np.isfinite(mass) & (hi>lo)):
            j = int(j)
            mz,w = peaks(batch.column('ms2_mzs')[j].as_py(),batch.column('ms2_normalized_intensities')[j].as_py(),prec[j])
            if len(mz)<3:
                continue
            smi = batch.column('normalized_smiles')[j].as_py()
            if not smi:
                continue
            mode = batch.column('ionization_mode')[j].as_py()
            for k in range(lo[j],hi[j]):
                _,i,shift = windows[k]
                best = 0.
                for qa,qmode,qp,qm,qw in queries[i]['spectra']:
                    if mode != qmode:
                        continue
                    direct = align(qm,qw,mz,w)
                    loss = align((qp-qm)[::-1],qw[::-1],(prec[j]-mz)[::-1],w[::-1])
                    sim = max(.82*direct+.18*loss,.70*loss+.30*direct)
                    if qa != ad[j]:
                        sim *= .90
                    best = max(best,sim)
                if best < (.40 if not shift else .55):
                    continue
                key = (smi,shift)
                hits[i][key] = max(best,hits[i].get(key,0.))
        for i,h in enumerate(hits):
            if len(h)>cfg['reference_cap']*2:
                hits[i] = trim_hits(h,cfg['reference_cap'])
    return [trim_hits(h,cfg['reference_cap']) for h in hits]


def trim_hits(h, cap):
    exact = sorted(((k,v) for k,v in h.items() if k[1]==0),key=lambda x:-x[1])[:cap]
    analog = sorted(((k,v) for k,v in h.items() if k[1]!=0),key=lambda x:-x[1])[:cap]
    return dict(exact+analog)


def propose(hits, center, limit):
    products = {}
    for (smi,shift),similarity in sorted(hits.items(),key=lambda x:-x[1]):
        if shift==0 or similarity < .66:
            continue
        parent=Chem.MolFromSmiles(smi)
        if parent is None:
            continue
        for delta,rx in REACTIONS:
            if abs(delta+shift)>.002:
                continue
            for (mol,) in rx.RunReactants((parent,),maxProducts=48):
                try:
                    Chem.SanitizeMol(mol)
                    if abs(rdMolDescriptors.CalcExactMolWt(mol)-center)>max(.002,center*16e-6):
                        continue
                    child=Chem.MolToSmiles(mol)
                    products[child]=max(similarity,products.get(child,0.))
                except (ValueError,RuntimeError):
                    continue
                if len(products)>=limit:
                    return products
    return products

def doc_values(window):
    def values(field):
        return np.ma.asarray(window[field]).filled(0).astype(float)
    return (.15*(np.clip(values('lsid'),0,10)+np.clip(values('lpmid'),0,8))
            +.30*(values('np')>0)+.09*np.log1p(np.minimum(values('lotus_refs'),100)))


def pool_smiles(view, origin, row):
    prefix, folder, axis = view.sources[int(origin)]
    if not hasattr(view,'strings'):
        view.strings = {}
    if origin not in view.strings:
        view.strings[origin] = tuple(np.load(folder/(prefix+n+'.npy'),mmap_mode='r')
                                     for n in ('off','smiles'))
    offsets,data = view.strings[origin]
    return data[int(offsets[row]):int(offsets[row+1])].tobytes().decode('ascii')


def linear_fp(smiles,bits,logits):
    fp = chem.raw_fingerprint(smiles)
    return float(fp[bits] @ logits) if fp is not None else np.nan


def top(v,k):
    if len(v)<=k:
        return np.arange(len(v))
    return np.argpartition(v,-k)[-k:]


def search_pc(view,index,center,logits,bits,cfg):
    win = view.window(center,cfg['ppm'],fields=('lsid','lpmid','np','lotus_refs'))
    origin,rows = win['origin'], win['source_row']
    raw = np.full(len(rows),np.nan)
    base = np.flatnonzero(origin==0)
    for batch in np.array_split(base,max(1,(len(base)+511)//512)):
        if not len(batch):
            continue
        packed,_,status = index.get(rows[batch],view='public')
        matrix = np.unpackbits(packed,axis=1,count=len(bits),bitorder=index.spec['views']['public']['bitorder'])
        score = matrix.astype(np.float32) @ logits
        raw[batch] = np.where(status==0,score,np.nan)
    for j in np.flatnonzero(origin!=0):
        raw[j] = linear_fp(pool_smiles(view,origin[j],rows[j]),bits,logits)
    valid = np.flatnonzero(np.isfinite(raw))
    if not len(valid):
        return [],None
    docs = doc_values(win)[valid]
    nr = zscore(raw[valid])
    ppm = abs(win['mass'][valid]-center)/center*1e6
    first = nr + docs - .08*np.minimum(ppm,12)
    pick = np.unique(np.r_[top(first,cfg['pc_keep']),top(nr,24),top(docs-.06*ppm,24)])
    records = []
    for t in pick:
        j=valid[t]
        records.append((pool_smiles(view,origin[j],rows[j]),raw[j],docs[t]))
    return records,(float(raw[valid].mean()),max(float(raw[valid].std()),1.))


def catalogue_file(path, mass, smi):
    df=pd.read_parquet(path,columns=[mass,smi]).dropna().sort_values(mass)
    return df[mass].to_numpy(float),df[smi].to_numpy()


@lru_cache(maxsize=2048)
def fragment_masses(smiles):
    mol=Chem.MolFromSmiles(smiles)
    masses=set()
    bonds=[b.GetIdx() for b in mol.GetBonds() if not b.IsInRing() and b.GetBondType()==Chem.BondType.SINGLE]
    for idx in bonds[:80]:
        parts=Chem.GetMolFrags(Chem.FragmentOnBonds(mol,[idx],addDummies=False),asMols=True,sanitizeFrags=False)
        for part in parts:
            part.UpdatePropertyCache(strict=False)
            masses.add(rdMolDescriptors.CalcExactMolWt(part))
    return np.array(sorted(masses))


def coverage(smi,q):
    frag=fragment_masses(smi)
    if not len(frag):
        return 0.
    vals=[]
    for ad,mode,prec,mz,w in q['spectra']:
        if not len(mz):
            continue
        carrier=chem.PROTON if mode=='positive' else -chem.PROTON
        offsets = [carrier, carrier-2.01565,carrier+2.01565]
        if ad in ('[M+Na]+','[M+K]+'):
            offsets.append(chem.ADDUCTS[ad][2])
        ions=np.sort(np.concatenate([frag+x for x in offsets]))
        def matched(m):
            j=np.searchsorted(ions,m)
            err=np.minimum(abs(ions[np.maximum(j-1,0)]-m),abs(ions[np.minimum(j,len(ions)-1)]-m))
            return float(w @ (err<=np.maximum(.008,20e-6*m)) / max(w.sum(),1e-6))
        vals.append(matched(mz)-.5*(matched(mz+.43)+matched(mz-.43)))
    return float(np.mean(vals)) if vals else 0.


def ranking(q,hits,view,index,catalogues,mods,bank,bits,cfg):
    center=q['center']
    logits=molecular_logits(q,bank).astype(np.float32)
    records,scaling=search_pc(view,index,center,logits,bits,cfg)
    local={}
    for axis,smiles in catalogues:
        for s in smiles[near_indices(axis,center,cfg['ppm'])]:
            local[str(s)]=max(local.get(str(s),0.),.42)
    exact={}
    analogue={}
    for (s,shift),sim in hits.items():
        if shift:
            analogue[s]=max(analogue.get(s,0.),sim)
        else:
            exact[s]=max(exact.get(s,0.),sim)
            local.setdefault(s,0.)
    generated=propose(hits,center,cfg['max_generated'])
    for s in generated:
        local.setdefault(s,0.)
    local_records=[(s,linear_fp(s,bits,logits),prior) for s,prior in local.items()]
    local_records=[x for x in local_records if np.isfinite(x[1])]
    keep=sorted(local_records,key=lambda x:-x[1])[:cfg['local_keep']]
    records.extend(keep)
    records.extend(x for x in local_records if x[0] in exact or x[0] in generated)
    if not records:
        scaling=None
    if scaling is None:
        values=[v for _,v,_ in records] or [0.]
        scaling=(np.mean(values),max(np.std(values),1.))
    merged={}
    for s,v,d in records:
        c=canonical(s)
        if not c:
            continue
        key,csm,mass,fp=c
        e=exact.get(s,0.)
        g=generated.get(s,0.)
        if key not in merged:
            merged[key]=[csm,v,d,mass,fp,e,g]
        else:
            z=merged[key]
            z[1],z[2],z[5],z[6]=max(z[1],v),max(z[2],d),max(z[5],e),max(z[6],g)
    # A sparse or unknown mass region still returns 25 real identities. Padding stays at the tail.
    pad=[]
    for axis,strings in catalogues:
        j=np.searchsorted(axis,center)
        ix=np.arange(max(0,j-100),min(len(axis),j+100))
        for k in ix[np.argsort(abs(axis[ix]-center),kind='stable')]:
            c=canonical(str(strings[k]))
            if c and c[0] not in merged and c[0] not in {p[0] for p in pad}:
                pad.append(c[:2])
            if len(merged)+len(pad)>=25:
                break
        if len(merged)+len(pad)>=25:
            break
    if not merged:
        return [s for _,s in pad][:25],dict(candidates=0,measured=0,generated=0)
    entries=list(merged.values())
    smi=[x[0] for x in entries]
    # Both contrastive models use the training kit's tautomer-canonical Morgan-2048 representation.
    fps=np.stack([np.asarray(x[4],dtype=np.float32) for x in entries])
    neural=np.mean([zscore(model.scores(q,fps)) for model in mods],axis=0)
    raw=np.asarray([x[1] for x in entries])
    fp_score=(raw-scaling[0])/scaling[1]
    doc=np.asarray([x[2] for x in entries])
    ppm=np.abs(np.asarray([x[3] for x in entries])-center)/center*1e6
    measured=np.asarray([x[5] for x in entries])
    relatives=np.zeros(len(entries))
    for s,sim in sorted(analogue.items(),key=lambda x:-x[1])[:10]:
        p=canonical(s)
        if p:
            similarities=np.asarray(DataStructs.BulkTanimotoSimilarity(p[3],[x[4] for x in entries]))
            relatives=np.maximum(relatives,np.maximum(0,similarities-.25)*max(0,sim-.5)*6)
    score=(fp_score+cfg['contrastive_weight']*neural+doc+relatives
           -.10*np.minimum(ppm,16)+8*np.maximum(0,measured-.53)
           +np.asarray([.35*max(0,x[6]-.65) for x in entries]))
    for j in top(score,32):
        score[j]+=cfg['fragment_weight']*coverage(smi[j],q)
    order=np.argsort(-score,kind='stable').tolist()
    # A near-identical independently measured spectrum can override a database popularity advantage.
    strongest=int(np.argmax(measured))
    second=float(np.partition(measured,-2)[-2]) if len(measured)>1 else 0.
    if measured[strongest]>=.94 and measured[strongest]-second>=.055 and ppm[strongest]<=15:
        order.remove(strongest)
        order.insert(0,strongest)
    ranked=([smi[j] for j in order]+[s for _,s in pad])[:25]
    return ranked,dict(candidates=len(entries),measured=len(exact),analogues=len(analogue),
                       generated=len(generated),winner_evidence=float(measured[order[0]]),
                       winner_ppm=float(ppm[order[0]]))


def run(comp, prior_dir, fold_dir, bundles, np_paths, work, cfg):
    torch.set_num_threads(2)
    torch.manual_seed(cfg['seed'])
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    prior=load_source('exp188_index',prior_dir/'fingerprint_index.py')
    index=prior.FingerprintIndex(prior_dir)
    view=prior.CandidateView(prior_dir)
    bits=np.load(fold_dir/'fp_bits.npy')
    checkpoints=[fold_dir/f'fpnet_fold{i}.pt' for i in range(5)]
    bank=fpnet.ModelBank([str(p) for p in checkpoints],device=dev)
    if len(bits)!=bank.nbits or len(index.get(np.array([0]),view='public')[0][0])*8 < len(bits):
        raise ValueError("Incompatible FPNet checkpoint or PubChem projection")
    mods=[Contrastive(bundle,dev,kit=bundles[0]) for bundle in bundles]
    if any(m.cfg['fp_bits']!=2048 for m in mods):
        raise ValueError("Contrastive fingerprint dimensions differ from the training kit")
    catalogues=[catalogue_file(path,mass,smi) for path,mass,smi in np_paths]
    te=pd.read_parquet(comp/'test.parquet')
    te.molecule_id=te.molecule_id.astype(str)
    ids,qs=[],[]
    for mid,frame in te.groupby('molecule_id',sort=True):
        ids.append(mid)
        qs.append(make_query(frame))
    refs=library(comp/'train.parquet',qs,cfg)
    out=[]
    audit=[]
    with torch.inference_mode():
        for mid,q,h in tqdm(zip(ids,qs,refs),total=len(ids),desc='Ranking molecules'):
            ranked,diag=ranking(q,h,view,index,catalogues,mods,bank,bits,cfg)
            keys=[canonical(s)[0] for s in ranked]
            if len(keys)!=25 or len(set(keys))!=25:
                raise ValueError(f'{mid}: invalid top 25 after metric canonicalization')
            out.append((mid,';'.join(ranked)))
            audit.append(dict(molecule_id=mid,neutral_mass=q['center'],**diag))
    expected=pd.read_csv(comp/'sample_submission.csv',dtype=str).molecule_id
    frame=pd.DataFrame(out,columns=['molecule_id','smiles'])
    if not expected.is_unique or set(expected)!=set(frame.molecule_id):
        raise ValueError('Test and sample-submission molecule IDs differ')
    pd.DataFrame(audit).to_csv(work/'exp188_evidence.csv',index=False)
    staged=work/'exp188_submission.tmp'
    frame.to_csv(staged,index=False)
    staged.replace(work/'submission.csv')
    print(f'Validated {len(frame)} molecules with 25 unique structures per molecule.')
    return dict(molecules=len(frame),device=dev,checkpoint_count=len(checkpoints)+len(mods))
