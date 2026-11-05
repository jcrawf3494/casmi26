"""CASMI26 pseudo-C3 novel-structure proposal diagnostics (idea_069/070/097).

Generates modifications of *pool-only seed structures*. Query ground truth is NEVER an
input to proposal functions. Evaluators must exclude all query metric keys from the seed
pool before calling propose(). This is an exact-connectivity reach pilot, not a
competitive de novo model or calibrated ranking system.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from .metric import smiles_to_inchikey14

# Changes in composition when adding an OH (replacing C-H), or a CH3 (replacing X-H).
MASS_MOVES = {
    "add_O": 15.99491462,
    "drop_O": -15.99491462,
    "add_CH2": 14.01565006,
    "drop_CH2": -14.01565006,
}


def neutral_mass(rows, shifts):
    """Median neutral mass from precursor/adduct, only for singly-charged supported ions."""
    a = []
    for r in rows:
        adduct = str(r.adduct)
        pair = shifts.get(adduct)
        if pair is None:
            continue
        shift, charge = pair
        if int(charge) != 1:
            continue
        mz = float(r.precursor_mz)
        if np.isfinite(mz) and mz > 0:
            a.append(mz - float(shift))
    return float(np.median(a)) if a else float("nan")


def _mutations(smiles: str, operation: str, max_sites: int):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return
    Chem.RemoveStereochemistry(mol)
    for atom in list(mol.GetAtoms())[:max_sites]:
        a, idx = atom.GetSymbol(), atom.GetIdx()
        move = None
        if operation == "add_O" and a == "C" and atom.GetTotalNumHs() > 0:
            move = ("add", "O")
        elif operation == "add_CH2" and a in ("C", "N", "O", "S") and atom.GetTotalNumHs() > 0:
            move = ("add", "C")
        elif operation == "drop_O" and a == "O" and atom.GetDegree() == 1 and atom.GetTotalNumHs() > 0:
            move = ("drop", None)
        elif operation == "drop_CH2" and a == "C" and atom.GetDegree() == 1 and atom.GetTotalNumHs() == 3:
            move = ("drop", None)
        if move is None:
            continue
        rw = Chem.RWMol(mol)
        try:
            if move[0] == "add":
                # Preserve valence while replacing one implicit H with a new bond.
                # RDKit otherwise counts stale implicit H during sanitization and
                # rejects perfectly legal C-H -> C-OH / O-H -> O-CH3 edits.
                anchor = rw.GetAtomWithIdx(idx)
                anchor.SetNumExplicitHs(max(int(atom.GetTotalNumHs()) - 1, 0))
                anchor.SetNoImplicit(True)
                new_idx = rw.AddAtom(Chem.Atom(move[1]))
                rw.AddBond(idx, new_idx, Chem.BondType.SINGLE)
            else:
                rw.RemoveAtom(idx)
            new_mol = rw.GetMol()
            Chem.SanitizeMol(new_mol)
            smi = Chem.MolToSmiles(new_mol, isomericSmiles=False)
            if smi and smi != smiles:
                yield smi
        except (ValueError, RuntimeError):
            continue


def seed_index(frame: pd.DataFrame, blocked: set) -> pd.DataFrame:
    """Stable pool index; removes holdout exact identities before any proposal."""
    for field in ("mass", "smiles", "canonical_key"):
        if field not in frame:
            raise ValueError(f"pool missing required {field} column")
    z = frame.loc[~frame.canonical_key.isin(blocked),
                  ["mass", "smiles", "canonical_key"]].copy()
    z["mass"] = pd.to_numeric(z["mass"], errors="coerce")
    z = z[z.mass.between(50, 1500) & z.smiles.notna() & z.canonical_key.notna()]
    z = z.sort_values(["mass", "canonical_key"], kind="stable").drop_duplicates("canonical_key")
    if set(z.canonical_key) & set(blocked):
        raise RuntimeError("holdout structure survived source-pool exclusion")
    return z.reset_index(drop=True)


def propose(index: pd.DataFrame, query_mass: float, *,
            ppm: float, seeds_per_move: int, sites_per_seed: int,
            candidate_cap: int, shifts=None):
    """Enumerate valid single-step pool-relative changes near the query mass.

    No query identity, query formula or measured answer enters this function.
    Sort candidates by mass error, then metric key (a weak baseline only).
    """
    if not np.isfinite(query_mass) or query_mass <= 0:
        return []
    shifts = shifts or MASS_MOVES
    sorted_mass = index.mass.to_numpy(dtype=float)
    source_keys = set(index.canonical_key)
    found = {}
    for op, dm in shifts.items():
        target_seed_mass = query_mass - float(dm)
        delta = target_seed_mass * ppm * 1e-6 + 0.01
        lo, hi = np.searchsorted(sorted_mass, [target_seed_mass - delta,
                                                target_seed_mass + delta])
        if hi <= lo:
            continue
        seeds = index.iloc[lo:hi].copy()
        seeds["_offset"] = (seeds.mass - target_seed_mass).abs()
        seeds = seeds.sort_values(["_offset", "canonical_key"], kind="stable").head(seeds_per_move)
        for smi in seeds.smiles:
            for new_smi in _mutations(smi, op, sites_per_seed):
                cand_mol = Chem.MolFromSmiles(new_smi)
                if cand_mol is None:
                    continue
                m = Descriptors.ExactMolWt(cand_mol)
                err = abs(m - query_mass) / query_mass * 1e6
                if err > ppm:
                    continue
                key = smiles_to_inchikey14(new_smi)
                if not key or key in source_keys:
                    continue
                rec = (float(err), str(key), str(new_smi), op)
                if key not in found or rec < found[key]:
                    found[key] = rec
    return [dict(mass_error_ppm=e, canonical_key=k, smiles=s, move=op)
            for e, k, s, op in sorted(found.values())[:candidate_cap]]


def measure(query_key: str, candidates: list[dict], top_n: int = 25):
    """Compute exact-match reach; mass-error rank is diagnostic, not spectral MRR."""
    ranks = [i + 1 for i, c in enumerate(candidates) if c["canonical_key"] == query_key]
    rank = min(ranks) if ranks else None
    return dict(n_candidates=len(candidates),
                recall25=bool(rank is not None and rank <= 25),
                recall100=bool(rank is not None and rank <= 100),
                recall500=bool(rank is not None and rank <= 500),
                mass_only_rr25=1.0/rank if rank and rank <= top_n else 0.0,
                exact_rank=rank)


def summarize(results: pd.DataFrame):
    """Per-class and total exact-structure reach (proxy novelty classes, not true C3)."""
    if results.empty:
        return {}
    out = {}
    for label, group in [("all", results), *results.groupby("novelty", sort=True)]:
        out[str(label)] = dict(
            molecules=int(len(group)),
            eligible=int(group.usable_mass.sum()),
            n_candidate_mean=float(group.n_candidates.mean()),
            recall25=float(group.recall25.mean()),
            recall100=float(group.recall100.mean()),
            recall500=float(group.recall500.mean()),
            mass_only_mrr25=float(group.mass_only_rr25.mean()),
        )
    return out
