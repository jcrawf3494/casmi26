"""Score our archived exp_046 finals and exp_050 forward model on the common windows.

Reuses our frozen exp_052 deployment architecture under distinct module names;
those exp_046 models differ from the root experiment with the same identifier.
"""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from . import sprint_io as sio, sprint_data as sd


def raw_spectra(cache,key):
    rows=[]
    for i in cache.groups[key]:
        x,m=cache.spectra([i]);x=x[0];m=m[0];keep=x[:,3]>0
        ai=int(round(m[6]*len(sd.ADDUCTS)))
        rows.append(SimpleNamespace(ms2_mzs=x[keep,0],ms2_normalized_intensities=x[keep,1]**2,
            precursor_mz=float(m[0]*1000),adduct=sd.ADDUCTS[ai-1] if ai else 'unknown',
            collision_energy_ev=[float(m[1]*100)] if m[2] else [],
            ionization_mode='negative' if m[3]<0 else 'positive'))
    return rows


def forward_inverse(cache,pool,queries,package,out,seed=42,candidate_ids=None):
    import torch
    from tqdm.auto import tqdm
    from . import sprint_legacy_inverse as im, sprint_legacy_forward as fm
    from .sprint_legacy_fragments import DeploymentBank
    package=Path(package);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    meta=sio.read_json(package/'comparison_meta.json');mc=meta['model_config'];fc=meta['forward_config']
    if meta['rdkit']!='2026.03.3':raise ValueError('wrong metric version in old package')
    device='cuda' if torch.cuda.is_available() else 'cpu';models=[]
    for seed_id in meta['seeds']:
        m=im.make_model(mc);m.load_state_dict(torch.load(package/f'final_{seed_id}.pt',map_location='cpu',weights_only=True))
        models.append(m.to(device).eval())
    forward=fm.make_model(fc);forward.load_state_dict(torch.load(package/'forward.pt',map_location='cpu',weights_only=True));forward=forward.to(device).eval()
    fragment_path=package/'saved_fragments.zip'
    if not fragment_path.exists():fragment_path=package/'saved_fragments.zip.bank'
    bank=DeploymentBank(fragment_path,out/'new_fragments',fc,seed);result=[];unsupported=0
    try:
        for q in tqdm(queries.itertuples(index=False),total=len(queries),desc='046/050 common-window evidence',miniters=5,maxinterval=20):
            spectra=raw_spectra(cache,q.molecule_id)
            ids=candidate_ids[q.molecule_id] if candidate_ids is not None else pool.window(q.neutral_mass,fc['candidate_ppm'])
            tokens=im.spectrum(spectra,mc)
            with torch.inference_mode():
                peaks,mask=im.collate_spectra([tokens],device)
                encoded=[m.encode_spectra(peaks,mask) for m in models]
                for start in range(0,len(ids),16):
                    part=ids[start:start+16];smiles=pool.frame.smiles.iloc[part].tolist()
                    graphs=[im.graph(s) for s in smiles]
                    valid=[j for j,g in enumerate(graphs) if g is not None and len(g['atoms'])<=mc['max_atoms']]
                    unsupported+=len(part)-len(valid)
                    part=part[valid];smiles=[smiles[j] for j in valid];graphs=[graphs[j] for j in valid]
                    if not len(part):continue
                    graph_batch=im.collate_graphs(graphs,device);inverse=[]
                    for model,(pk,query) in zip(models,encoded):
                        graph,atoms,atom_mask=model.encode_graphs(graph_batch);n=len(part)
                        aligned,_=model.cross(atoms,pk.expand(n,-1,-1),pk.expand(n,-1,-1),key_padding_mask=mask.expand(n,-1),need_weights=False)
                        w=(~atom_mask).to(aligned.dtype);aligned=(aligned*w[:,:,None]).sum(1)/w.sum(1,keepdim=True).clamp_min(1)
                        z=query.expand(n,-1)
                        cross=model.readout(torch.cat([z,graph,aligned,z*graph,abs(z-graph)],-1)).flatten()
                        inverse.append((cross+mc['dual_score_weight']*(z*graph).sum(-1)/mc['contrastive_temperature']).cpu().numpy())
                    totals=np.zeros((len(part),2));used=0
                    for spec in spectra:
                        if fm.observations(spec,fc) is None or spec.adduct not in im.ADDUCT_SHIFTS:continue
                        batch=fm.collate([(g,s,spec) for g,s in zip(graphs,smiles)],bank,fc,device)
                        probs=forward(batch['graphs'],batch['features'],batch['metadata'],batch['mask'])
                        score,coverage,_=fm.likelihood(probs,batch,fc)
                        totals+=np.stack([score.cpu().numpy(),coverage.cpu().numpy()],axis=1);used+=1
                    if used:totals/=used
                    for index,i in enumerate(part):
                        result.append(dict(molecule_id=q.molecule_id,candidate_key=pool.keys[i],smiles=pool.frame.smiles.iloc[i],
                            inverse=float(np.mean(inverse,axis=0)[index]),forward=float(totals[index,0]),coverage=float(totals[index,1])))
            # Flush per molecule so an interrupted forward run preserves completed scores.
            sio.write_frame(out/'scores.partial.parquet',pd.DataFrame(result))
    finally:bank.archive.close()
    sio.write_json(out/'adapter_coverage.json',dict(unsupported_candidate_rows=unsupported))
    raw=pd.DataFrame(result,columns=['molecule_id','candidate_key','smiles','inverse','forward','coverage']);tables={}
    for name,column in [('final046','inverse'),('forward050','forward'),('fragment_coverage','coverage')]:
        tables[name]=raw[['molecule_id','candidate_key','smiles',column]].rename(columns={column:'score'})
    return tables
