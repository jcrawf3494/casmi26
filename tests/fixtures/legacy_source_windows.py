# Legacy v19/v20 helper retained only as a compatibility regression fixture.
def source_windows(scope,out):
    """Mass-indexed source witnesses and operational neighborhoods; truth rows are tagged."""
    from tqdm.auto import tqdm
    out=Path(out);cfg=io.read_json(out/'audit_config.json')
    labels=pd.read_parquet(out/'labels.parquet');queries=pd.read_parquet(out/'queries.parquet')
    sources={};unavailable=[];pool=scope.get('P')
    if pool is not None and hasattr(pool,'smiles') and hasattr(pool,'mass'):
        sources['main']=(np.asarray(pool.mass),np.asarray(pool.smiles))
    else:
        path=Path(scope.get('POOL_DIR','__missing__'))/'pool_meta.parquet'
        if path.exists():
            meta=pd.read_parquet(path)
            if {'mass','smiles'}<=set(meta):
                meta=meta.sort_values('mass',kind='stable');sources['main']=(meta.mass.to_numpy(),meta.smiles.to_numpy())
            else:unavailable.append('main')
        else:unavailable.append('main')
    pc=Path(scope.get('PC_DIR','__missing__'))
    try:sources['pubchem']=source_store(pc,'pc')
    except (FileNotFoundError,ValueError):unavailable.append('pubchem')
    for prefix in ['delta_pc','growth_pc']:
        try:sources[prefix]=source_store(scope.get('POP','__missing__'),prefix)
        except (FileNotFoundError,ValueError):unavailable.append(prefix)
    lotus=sorted(Path('/kaggle/input').rglob('candidates_lotus.parquet'))
    if lotus:
        frame=pd.read_parquet(lotus[0]).sort_values('monoisotopic_mass',kind='stable')
        sources['lotus']=(frame.monoisotopic_mass.to_numpy(),frame.smiles.to_numpy())
    else:unavailable.append('lotus')
    records=[];members=[]
    for q in tqdm(labels.itertuples(index=False),total=len(labels),desc='Audit source neighborhoods',miniters=5,maxinterval=20):
        spectra=queries[queries.molecule_id.eq(q.molecule_id)]
        centers=[]
        observed=[bd.neutral_mass(r.precursor_mz,r.adduct) for r in spectra.itertuples()]
        observed=[m for m in observed if np.isfinite(m) and m>0]
        if observed:centers.append(float(np.median(observed)))
        for r in spectra.itertuples():
            for adduct in list(dict.fromkeys([r.adduct]+cfg['alternative_adducts'])):
                if (adduct.endswith('+') and str(r.ionization_mode)!='positive') or (adduct.endswith('-') and str(r.ionization_mode)!='negative'):continue
                mass=bd.neutral_mass(r.precursor_mz,adduct)
                if np.isfinite(mass) and mass>0:centers.append(mass)
        for source,(masses,smiles) in sources.items():
            if len(masses)!=len(smiles):raise ValueError('Source mass/structure alignment differs')
            selected={};present=False;identity_complete=True;resolved={}
            budget=cfg.get('identity_budget_per_source_query',64)
            for center,truth in [(q.exact_mass,True)]+[(m,False) for m in sorted(set(centers))]:
                tol=center*cfg['capture_ppm']*1e-6
                lo=np.searchsorted(masses,center-tol,'left');hi=np.searchsorted(masses,center+tol,'right')
                for i in range(lo,hi):
                    value=smiles[i];text=value.decode('ascii') if isinstance(value,(bytes,np.bytes_)) else str(value);known=False
                    if text==q.answer_smiles:key=q.answer_key;known=True
                    elif text in resolved:key=resolved[text];known=True
                    elif len(resolved)<budget:
                        key=smiles_to_inchikey14(text);resolved[text]=key;known=True
                    else:key=None
                    if known and not key:continue
                    if truth and not known:identity_complete=False
                    if truth and key==q.answer_key:present=True
                    if i not in selected or not truth:
                        selected[i]=dict(molecule_id=q.molecule_id,source=source,source_row=int(i),candidate_key=key,
                            smiles=text,mass=float(masses[i]),truth_only=truth,identity_known=known)
            records.extend(selected.values());members.append(dict(molecule_id=q.molecule_id,source=source,
                available=identity_complete or present,answer_present=present if identity_complete or present else None))
        members.extend(dict(molecule_id=q.molecule_id,source=s,available=False,answer_present=None) for s in unavailable)
    io.write_frame(out/'source_windows.parquet',pd.DataFrame(records,columns=['molecule_id','source','source_row','candidate_key','smiles','mass','truth_only','identity_known']))
    io.write_frame(out/'source_membership.parquet',pd.DataFrame(members))
