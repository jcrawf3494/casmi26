"""Float32 spectral cache, disjoint identities and truth-free mass retrieval.

Independent implementation; conceptual credit to sanpier's spectrum-candidate kit.
No imported competitor weights, training functions or preprocessing code.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import sprint_io as sio
from .metric import smiles_to_inchikey14

ADDUCTS = ['[M+H]+','[M-H]-','[M+Na]+','[M+K]+','[M+NH4]+','[M+Cl]-',
           '[M+CH2O2-H]-','[M+C2H4O2-H]-','[M-H2O+H]+','[M-H2O-H]-','[M-2H2O+H]+','[M+2H]2+']
SHIFTS = [1.007276,-1.007276,22.989218,38.963158,18.033823,34.969402,
          44.998201,59.013851,-17.003289,-19.017841,-35.013854,2.014552]


def encode(row, cfg):
    mz = np.asarray(row['ms2_mzs'], dtype=np.float32)
    it = np.asarray(row['ms2_normalized_intensities'], dtype=np.float32)
    if mz.shape != it.shape or mz.ndim != 1:
        raise ValueError('malformed peak arrays')
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) < cfg['min_peaks']:
        raise ValueError('too few peaks')
    ix = np.argsort(-it, kind='stable')[:cfg['max_peaks']]
    ix = ix[np.argsort(mz[ix], kind='stable')]; mz, it = mz[ix], it[ix]
    it = np.sqrt(it / it.max())
    prec = float(row['precursor_mz'])
    if not np.isfinite(prec) or prec <= 0:
        raise ValueError('invalid precursor')
    x = np.zeros((cfg['max_peaks'], 4), np.float32)
    x[:len(mz)] = np.stack([mz, it, prec-mz, np.ones_like(mz)], axis=-1)
    adduct = str(row.get('adduct', '')); ai = ADDUCTS.index(adduct)+1 if adduct in ADDUCTS else 0
    ce = row.get('collision_energy_ev', [])
    ce = np.asarray([] if ce is None else ce, dtype=float).reshape(-1); ce = ce[np.isfinite(ce)]
    instrument = str(row.get('instrument_type', '')).lower()
    meta = np.array([prec/1000, float(ce.mean())/100 if len(ce) else 0,
        float(len(ce)>0), -1 if adduct.endswith('-') else 1 if adduct.endswith('+') else 0,
        float('tims' in instrument), float('tof' in instrument), ai/len(ADDUCTS), 1], np.float32)
    mass = ((prec * (2 if adduct == '[M+2H]2+' else 1))-SHIFTS[ai-1]) if ai else None
    return x, meta, mass


@lru_cache(maxsize=400000)
def chemistry(smiles):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors, rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError('invalid smiles')
    Chem.RemoveStereochemistry(mol); mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    key = Chem.MolToInchiKey(mol)[:14]
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or key
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(mol)
    return (key, Chem.MolToSmiles(mol), rdMolDescriptors.CalcExactMolWt(mol),
            rdMolDescriptors.CalcMolFormula(mol), scaffold, np.packbits(fp))


def prepare(train_path, folder, cfg):
    """Committed chunks resume independently; labels never enter spectral tensors."""
    import pyarrow.parquet as pq
    from tqdm.auto import tqdm
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    contract = {k:cfg[k] for k in ('max_peaks','min_peaks','seed','split_mode','batch_rows','max_input_rows')}
    contract['train_path'] = str(Path(train_path).resolve())
    if (folder/'contract.json').exists() and sio.read_json(folder/'contract.json') != contract:
        raise ValueError('cache configuration changed; choose a new cache directory')
    sio.write_json(folder/'contract.json', contract)
    for part, batch in enumerate(tqdm(pq.ParquetFile(train_path).iter_batches(batch_size=cfg['batch_rows']),
                                     desc='Prepare float32 chunks', miniters=5, maxinterval=20)):
        if cfg['max_input_rows'] and part*cfg['batch_rows'] >= cfg['max_input_rows']:
            break
        target = folder/f'part_{part:05d}'; target.mkdir(exist_ok=True)
        if (target/'complete.json').exists():
            continue
        frame = batch.to_pandas(); xs=[]; ms=[]; records=[]; mols={}; rejected=0
        for row in frame.to_dict('records'):
            try:
                key, smi, mass, formula, scaffold, fp = chemistry(row['normalized_smiles'])
                x, meta, neutral = encode(row, cfg)
            except (ValueError, TypeError, OverflowError):
                rejected += 1; continue
            mols[key] = dict(key=key, smiles=smi, mass=mass, formula=formula, scaffold=scaffold)
            records.append(dict(key=key, row=len(xs), part=part, neutral_mass=neutral,
                                ingest_lib=str(row.get('ingest_lib','unknown'))))
            xs.append(x); ms.append(meta)
        np.save(target/'peaks.npy', np.asarray(xs, np.float32).reshape(-1,cfg['max_peaks'],4))
        np.save(target/'meta.npy', np.asarray(ms, np.float32).reshape(-1,8))
        sio.write_frame(target/'spectra.parquet', pd.DataFrame(records,
            columns=['key','row','part','neutral_mass','ingest_lib']))
        sio.write_frame(target/'molecules.parquet', pd.DataFrame(list(mols.values()),
            columns=['key','smiles','mass','formula','scaffold']))
        sio.write_json(target/'complete.json', dict(accepted=len(xs), rejected=rejected))
    chunks = sorted(folder.glob('part_*/complete.json'))
    if not chunks:
        raise ValueError('no prepared chunks')
    mol = pd.concat([pd.read_parquet(p.parent/'molecules.parquet') for p in chunks]).drop_duplicates('key').sort_values('key').reset_index(drop=True)
    group_col = 'scaffold' if cfg['split_mode']=='scaffold' else 'key'
    units = np.array(sorted(mol[group_col].unique())); rng=np.random.default_rng(cfg['seed']);rng.shuffle(units)
    n = len(units); a=int(n*0.8); b=int(n*0.9)
    roles={u:('train' if i<a else 'calibration' if i<b else 'report') for i,u in enumerate(units)}
    mol['role']=mol[group_col].map(roles)
    sio.write_frame(folder/'molecules.parquet',mol)
    sio.write_json(folder/'ready.json',dict(molecules=len(mol), spectra=sum(sio.read_json(p)['accepted'] for p in chunks),
        roles=mol.role.value_counts().to_dict(), split_mode=cfg['split_mode'], full_input=not bool(cfg['max_input_rows'])))
    return folder


class Cache:
    def __init__(self, folder):
        self.folder=Path(folder); self.info=sio.read_json(self.folder/'ready.json')
        self.mol=pd.read_parquet(self.folder/'molecules.parquet')
        self.spec=pd.concat([pd.read_parquet(p) for p in sorted(self.folder.glob('part_*/spectra.parquet'))],ignore_index=True)
        self.groups={k:g.index.to_numpy() for k,g in self.spec.groupby('key',sort=True)}
        self.by_key=self.mol.set_index('key'); self._parts={}
        self._part_ids=self.spec.part.to_numpy(dtype=np.int64)
        self._row_ids=self.spec.row.to_numpy(dtype=np.int64)
        self._resident=False

    def preload(self, max_gib=8):
        """Optional exact float32 RAM cache; otherwise retain bounded memory maps."""
        files=[p for part in sorted(set(self._part_ids)) for p in
               (self.folder/f'part_{part:05d}'/'peaks.npy',self.folder/f'part_{part:05d}'/'meta.npy')]
        size=sum(p.stat().st_size for p in files)
        try:import psutil
        except ImportError:
            print('RAM availability probe unavailable; using memory maps.',flush=True)
            return False
        if size > min(max_gib*1024**3,psutil.virtual_memory().available*.5):
            print('Spectrum cache uses memory maps; RAM preload budget insufficient.',flush=True)
            return False
        from tqdm.auto import tqdm
        loaded={}
        for part in tqdm(sorted(set(self._part_ids)),desc='Load float32 spectra into RAM',miniters=5,maxinterval=20):
            p=self.folder/f'part_{part:05d}'
            loaded[part]=(np.load(p/'peaks.npy'),np.load(p/'meta.npy'))
        self._parts=loaded;self._resident=True
        print(f'Spectrum RAM cache: {size/1024**3:.2f} GiB, unchanged float32 arrays.',flush=True)
        return True

    def spectra(self, ids):
        ids=np.asarray(ids,dtype=np.int64)
        if not len(ids):raise ValueError('no spectra requested')
        parts=self._part_ids[ids];rows=self._row_ids[ids];xs=ms=None
        for part in np.unique(parts):
            if part not in self._parts:
                p=self.folder/f'part_{part:05d}'
                self._parts[part]=(np.load(p/'peaks.npy',mmap_mode='r'),np.load(p/'meta.npy',mmap_mode='r'))
                if not self._resident and len(self._parts)>32:
                    self._parts.pop(next(iter(self._parts)))
            x,m=self._parts[part];positions=np.flatnonzero(parts==part)
            if xs is None:
                xs=np.empty((len(ids),*x.shape[1:]),np.float32)
                ms=np.empty((len(ids),*m.shape[1:]),np.float32)
            xs[positions]=x[rows[positions]];ms[positions]=m[rows[positions]]
        return xs,ms


def build_pool(cache, external, output):
    """External table supplies smiles; never append an evaluation answer by label."""
    from tqdm.auto import tqdm
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    contract=dict(cache=str(cache.folder),external=str(external) if external else None)
    if (output/'ready.json').exists():
        if sio.read_json(output/'ready.json')['inputs']!=contract:
            raise ValueError('pool inputs changed; use a new output directory')
        return Pool(output)
    frames=[cache.mol[['key','smiles','mass','formula']].assign(source='competition')]
    if external:
        raw=pd.read_parquet(external)
        if 'smiles' not in raw:
            raw=raw.rename(columns={'normalized_smiles':'smiles'})
        rows=[]
        for s in tqdm(raw.smiles,desc='Canonical external structures',miniters=10,maxinterval=20):
            try:k,s,m,f,_,_=chemistry(s)
            except ValueError:continue
            rows.append(dict(key=k,smiles=s,mass=m,formula=f,source='external'))
        frames.append(pd.DataFrame(rows))
    pool=pd.concat(frames).drop_duplicates('key').sort_values(['mass','key']).reset_index(drop=True)
    sio.write_frame(output/'pool.parquet',pool)
    fps=np.lib.format.open_memmap(output/'fingerprints.npy', mode='w+',dtype=np.uint8,shape=(len(pool),256))
    for i,s in enumerate(tqdm(pool.smiles,desc='Candidate Morgan features',miniters=10,maxinterval=20)):
        fps[i]=chemistry(s)[-1]
    fps.flush()
    sio.write_json(output/'ready.json',dict(inputs=contract,rows=len(pool)))
    return Pool(output)


class Pool:
    def __init__(self, folder):
        self.folder=Path(folder)
        self.frame=pd.read_parquet(self.folder/'pool.parquet')
        self.packed=np.load(self.folder/'fingerprints.npy',mmap_mode='r')
        if self.packed.shape!=(len(self.frame),256) or self.packed.dtype!=np.uint8:
            raise ValueError('candidate fingerprints do not align with the pool')
        if (self.folder/'ready.json').exists() and sio.read_json(self.folder/'ready.json')['rows']!=len(self.frame):
            raise ValueError('pool ready record has a different row count')
        self.mass=self.frame.mass.to_numpy();self.keys=self.frame.key.tolist();self.at={k:i for i,k in enumerate(self.keys)}
        if not np.isfinite(self.mass).all() or np.any(np.diff(self.mass)<0) or self.frame.key.duplicated().any():
            raise ValueError('pool must be unique and mass sorted')

    def window(self, mass, ppm):
        if not np.isfinite(mass):return np.array([],dtype=int)
        return np.arange(np.searchsorted(self.mass,mass*(1-ppm*1e-6),'left'),
                         np.searchsorted(self.mass,mass*(1+ppm*1e-6),'right'))

    def fps(self, ids):
        return np.unpackbits(np.asarray(self.packed[ids]),axis=-1).astype(np.float32)


def queries(cache, pool, cfg):
    """C1/2/3 here are explicitly source/reach proxies, never hidden class labels."""
    rows=[]
    for role in ['calibration','report']:
        keys=cache.mol.loc[cache.mol.role.eq(role),'key'].tolist()
        rng=np.random.default_rng(cfg['seed']);rng.shuffle(keys)
        if cfg['queries_per_role']:keys=keys[:cfg['queries_per_role']]
        for k in keys:
            vals=pd.to_numeric(cache.spec.loc[cache.groups[k],'neutral_mass'],errors='coerce').dropna()
            mass=float(vals.median()) if len(vals) else float('nan')
            ids=pool.window(mass,cfg['candidate_ppm']);present=k in pool.at
            rows.append(dict(molecule_id=k,answer_key=k,role=role,neutral_mass=mass,
                in_database=present,in_window=present and pool.at[k] in ids,
                novelty_proxy='C2' if present else 'C3',proxy_definition='structure_in_pool_without_reference_spectra'))
    return pd.DataFrame(rows)
