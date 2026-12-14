"""Supplement the pinned fold-safe search with alternative adducts or a DreaMS pool."""
from pathlib import Path
import numpy as np
import pandas as pd


def mass_windows(mass, frame, chem, cfg):
    centers = [mass]
    def add(m):
        if len(centers) < cfg["centers"] and 80 < m < 2000 and all(abs(m/x-1)>1e-5 for x in centers):
            centers.append(float(m))
    for ad, g in frame.groupby("adduct",sort=True):
        values = chem.neutral_mass(g.precursor_mz, g.adduct)
        add(np.median(values))
    if frame.adduct.nunique()==1:
        pos = str(frame.ionization_mode.iloc[0]).lower().startswith("pos")
        for ad in (["[M+H]+","[M+Na]+","[M+NH4]+"] if pos else ["[M-H]-","[M+CH2O2-H]-","[M+Cl]-"]):
            add(np.median(chem.neutral_mass(frame.precursor_mz, [ad]*len(frame))))
    return centers


class PoolModel:
    """Özer's DreaMS fine-tune scored against the mass-indexed training/COCONUT pool."""
    def __init__(self, paths, device, bits):
        from casmi import fpnet6
        self.bank = fpnet6.ModelBank([str(paths["models"]/"fe_D.pt")],device=device)
        meta = pd.read_parquet(paths["pool"]/"pool_meta.parquet",columns=["mass","smiles"])
        self.mass = meta.mass.to_numpy()
        self.smiles = meta.smiles.to_numpy()
        self.fp = np.load(paths["pool"]/"pool_fp.npy",mmap_mode="r")
        if (self.bank.nbits != len(bits) or len(self.mass) != len(self.fp)
                or not np.all(np.diff(self.mass)>=0) or self.fp.shape[1]*8 < len(bits)):
            raise ValueError("DreaMS and candidate pool alignment failed")

    def rank(self, mass, logits, key, depth):
        lo,hi = np.searchsorted(self.mass,[mass*(1-1e-5),mass*(1+1e-5)])
        scores = np.empty(hi-lo)
        for a in range(lo,hi,512):
            b = min(a+512,hi)
            fp = np.unpackbits(self.fp[a:b],axis=1,count=len(logits))
            scores[a-lo:b-lo] = np.einsum("ij,j->i",fp,logits)
        if not np.isfinite(scores).all():
            raise ValueError("Invalid DreaMS score")
        found = {}
        for i in np.argsort(-scores, kind="stable"):
            s = self.smiles[lo+i]
            k = key(s)
            if k:
                found.setdefault(k, dict(key=k,smiles=s,logit=float(scores[i])))
            if len(found) >= depth:
                break
        return list(found.values())


def retrieve(catalogue, model, other, frame, chem, v1engine, make_spectra, encode, key, cfg):
    mass, spectra = make_spectra(frame, chem)
    centers = mass_windows(mass, frame, chem, cfg)
    logits = encode(model,spectra,v1engine,chem)
    if not np.isfinite(logits).all():
        raise ValueError("Invalid fingerprint predictions")
    lists, structures = [], {}
    for center in centers:
        found, smiles = catalogue.search(center, logits, key, cfg)
        lists.append(found)
        structures.update(smiles)
    dream = []
    if other is not None:
        dream = other.rank(mass,encode(other.bank,spectra,v1engine,chem),key,cfg["window_depth"])
    return dict(centers=centers, pubchem=lists, structures=structures, dreams=dream)
