"""Input preflight and resumable local staging for the paired transformer run."""
from pathlib import Path
import os
import shutil
import numpy as np
from . import sprint_io as sio

REVISION = 2


def input_files(source, kind):
    source=Path(source)
    if kind=='pool':
        names=['ready.json','pool.parquet','fingerprints.npy']
    else:
        names=['ready.json','contract.json','molecules.parquet']
        parts=sorted(source.glob('part_*/complete.json'))
        if not parts:raise ValueError('No completed 074 cache chunks')
        for marker in parts:
            names.extend(str(marker.parent.relative_to(source)/name) for name in
                         ['complete.json','spectra.parquet','molecules.parquet','peaks.npy','meta.npy'])
    files=[source/name for name in names]
    missing=[str(p) for p in files if not p.is_file()]
    if missing:raise FileNotFoundError(f'Incomplete 074 {kind}: {missing[:5]}')
    return files


def stage(source, target, kind):
    """Copy only required completed inputs; reuse copies by path, size and mtime."""
    from tqdm.auto import tqdm
    source,target=Path(source),Path(target)
    files=input_files(source,kind);target.mkdir(parents=True,exist_ok=True)
    record=target/'staging.json';old=sio.read_json(record) if record.exists() else {}
    current={};pending=[]
    for p in files:
        rel=str(p.relative_to(source));stat=p.stat()
        entry=dict(source=str(p.resolve()),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
        dest=target/rel
        if old.get(rel)==entry and dest.is_file() and dest.stat().st_size==stat.st_size:
            current[rel]=entry
        else:pending.append((p,dest,rel,entry))
    required=sum(entry['bytes'] for _,_,_,entry in pending)
    if required > shutil.disk_usage(target).free:
        raise RuntimeError(f'Insufficient local disk for {kind}: need {required/1024**3:.1f} GiB')
    for p,dest,rel,entry in tqdm(pending,desc=f'Mirror {kind} to local disk',miniters=5,maxinterval=20):
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_name(dest.name+'.copying');shutil.copy2(p,tmp);os.replace(tmp,dest)
        current[rel]=entry;sio.write_json(record,current)
    print(f'{kind}: {len(pending)} files copied; {len(files)-len(pending)} reused; recovery backups excluded.',flush=True)
    return target


def preflight(cache,pool,queries,cfg,out):
    """Validate saved shapes and split roles without repeating expensive chemistry."""
    from tqdm.auto import tqdm
    input_files(cache.folder,'cache');input_files(pool.folder,'pool')
    if cfg.get('tier') in ('Best','Better') and not cache.info['full_input']:
        raise ValueError('Full-budget training requires the full 074 cache')
    if cache.mol.key.duplicated().any():raise ValueError('duplicate cache identities')
    if len(cache.spec)!=cache.info['spectra'] or len(cache.mol)!=cache.info['molecules']:
        raise ValueError('cache ready record does not match saved tables')
    if queries.molecule_id.duplicated().any():raise ValueError('duplicate evaluation identities')
    roles=cache.mol.set_index('key').role
    for q in queries.itertuples():
        if q.molecule_id not in cache.groups or roles.get(q.molecule_id)!=q.role:
            raise ValueError('evaluation identity/split does not match the cache')
        if q.role not in ('calibration','report'):raise ValueError('training query in evaluation')
    if not {'calibration','report'} <= set(queries.role):raise ValueError('both evaluation roles required')
    groups=cache.spec.groupby('part',sort=True)
    for part,group in tqdm(groups,total=groups.ngroups,desc='Check completed cache shapes',miniters=5,maxinterval=20):
        folder=cache.folder/f'part_{part:05d}'
        if not (folder/'complete.json').exists():raise ValueError(f'Incomplete cache part {part}')
        x=np.load(folder/'peaks.npy',mmap_mode='r');m=np.load(folder/'meta.npy',mmap_mode='r')
        rows=group.row.to_numpy()
        if x.dtype!=np.float32 or m.dtype!=np.float32 or x.shape[1:]!=(cfg['model']['max_peaks'],4):
            raise ValueError(f'Unexpected peak cache shape/dtype in {folder}')
        if m.shape!=(len(x),8) or rows.min()<0 or rows.max()>=len(x):
            raise ValueError(f'Cache row mismatch in {folder}')
    missing=set(cache.mol.key)-set(pool.keys)
    if missing:raise ValueError(f'{len(missing)} cached molecular identities missing from pool')
    record=dict(verdict='INPUTS_READY',spectra=len(cache.spec),molecules=len(cache.mol),
                pool_rows=len(pool.frame),queries=len(queries),roles=queries.role.value_counts().to_dict())
    sio.write_json(Path(out)/'input_preflight.json',record);print('Preflight:',record,flush=True)
    return record
