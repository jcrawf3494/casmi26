"""Compare only ions that distinguish competing structures, with one vote per acquisition."""
from collections import defaultdict
from itertools import combinations
import math

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd

H = 1.007276466812
WATER = 18.010564684
NA = 22.989218
# Neutral mass = (charge * precursor m/z - shift) / multiplicity.
ADDUCT = {
    "[M+H]+": (1,H,1), "[M-H]-": (1,-H,1), "[M+Na]+": (1,NA,1),
    "[M+NH4]+": (1,18.033823,1), "[M+K]+": (1,38.963158,1),
    "[M-H2O+H]+": (1,H-WATER,1), "[M-2H2O+H]+": (1,H-2*WATER,1),
    "[M+2H]2+": (2,2*H,1), "[M+Cl]-": (1,34.969402,1),
    "[M+CH2O2-H]-": (1,44.998201,1), "[M+C2H4O2-H]-": (1,59.013851,1),
    "[2M+H]+": (1,H,2), "[2M-H]-": (1,-H,2), "[2M+Na]+": (1,NA,2),
}


def views(frame, cfg):
    """Retain distinct adduct/energy conditions. Replicates share a single vote."""
    groups = defaultdict(list)
    masses = []
    for row in frame.itertuples(index=False):
        ad = str(row.adduct)
        if ad not in ADDUCT:
            continue
        charge, delta, n = ADDUCT[ad]
        mass = (float(row.precursor_mz)*charge-delta)/n
        if not 0 < mass < math.inf:
            continue
        masses.append(mass)
        ce = np.asarray(row.collision_energy_ev, float).reshape(-1)
        energies = tuple(sorted(set(ce[np.isfinite(ce)].tolist())))
        mz = np.asarray(row.ms2_mzs, float)
        it = np.asarray(row.ms2_normalized_intensities, float)
        valid = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 35)
        valid &= (mz < mass-3) & (np.abs(mz-row.precursor_mz) > 1.5)
        idx = np.flatnonzero(valid)
        if not len(idx):
            continue
        idx = idx[np.argsort(-it[idx], kind="stable")[:cfg["max_peaks"]]]
        weights = np.sqrt(it[idx])
        offset = -H if ad.endswith("-") else NA if "Na" in ad else 38.963158 if "K" in ad else H
        groups[(ad,energies)].append((mz[idx], weights/weights.sum(), offset))
    return groups, masses


def fragments(mol, budget):
    """Approximate capped fragments. Two cuts permit internal and cyclic fragments."""
    atoms = list(mol.GetAtoms())
    table = Chem.GetPeriodicTable()
    mass = [table.GetMostCommonIsotopeMass(a.GetAtomicNum()) +
            a.GetTotalNumHs()*1.007825032 for a in atoms]
    edges = []
    graph = [[] for _ in atoms]
    for b in mol.GetBonds():
        u,v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        graph[u].append((v,b.GetIdx()))
        graph[v].append((u,b.GetIdx()))
        if b.GetBondType() == Chem.BondType.SINGLE:
            hetero = {atoms[u].GetAtomicNum(),atoms[v].GetAtomicNum()} & {7,8,16}
            edges.append((not bool(hetero), b.IsInRing(), b.GetIdx(), u, v))
    edges.sort()
    predicted = {}
    def cut(edge, other=None):
        _,_,e,u,v = edge
        excluded = (e,) if other is None else (e,other[2])
        remaining = {u,v} if other is None else {u,v,other[3],other[4]}
        while remaining:
            start = remaining.pop()
            todo, seen = [start], {start}
            while todo:
                for j, bond in graph[todo.pop()]:
                    if bond not in excluded and j not in seen:
                        seen.add(j)
                        todo.append(j)
            remaining -= seen
            if len(seen) == len(atoms) or len(seen) < 3:
                continue
            if any((a in seen) == (b in seen) for _,_,_,a,b in ([edge,other] if other else [edge])):
                continue
            value = sum(mass[i] for i in seen) + len(excluded)*1.007825032
            # Only uncomplicated single heteroatom cuts qualify for an absence penalty.
            strength = 0.45 if other else 0.7 if edge[0] else 1.
            for shift, scale in [(0.,1.),(-2.015650064,.54)]:
                m = round(value + shift, 6)
                predicted[m] = max(predicted.get(m,0.), strength*scale)
    for edge in edges:
        if not edge[1]:
            cut(edge)
    if budget:
        pairs = ((a,b) for a,b in combinations(edges,2) if a[1] == b[1])
        for i,(a,b) in enumerate(pairs):
            if i >= budget:
                break
            cut(a,b)
    return np.array(sorted(predicted.items()),float).reshape(-1,2)


def matches(query, predicted, cfg):
    if not len(predicted):
        return np.zeros(len(query))
    idx = predicted[:,0].searchsorted(query)
    tolerance = np.maximum(cfg["fragment_floor"], query * cfg["fragment_ppm"] * 1e-6)
    scores = np.zeros(len(query))
    for k in [idx-1,idx]:
        m, strength = predicted[np.clip(k,0,len(predicted)-1)].T
        scores = np.maximum(scores,np.where(np.abs(query-m) <= tolerance, strength, 0.))
    return scores


def score_pair(left, right, groups, cfg):
    """Return challenger minus incumbent. Shared and unexplained peaks have zero vote."""
    margins, unique = [], set()
    predicted = [left, right]
    unmatched = []
    for p, q in ((left,right),(right,left)):
        major = p[p[:,1] == 1,0]
        unmatched.append(major[matches(major,q,cfg) == 0])
    for (ad,energy), repeats in groups.items():
        gains = []
        for mz,w,offset in repeats:
            a,b = [matches(mz-offset,p,cfg) for p in predicted]
            diff = np.where(a == 0,b,0.) - np.where(b == 0,a,0.)
            delta = float(w @ diff)
            if energy:
                unique.update(round(float(x-offset),2) for x in mz[diff > 0])
            # Weak, bounded proxy for missing evidence. Never let it create a
            # promotion without observed diagnostic peaks in distinct acquisitions.
            if len(mz) >= 12 and energy and max(energy) >= 15:
                observed = np.column_stack((np.sort(mz-offset),np.ones(len(mz))))
                missing = []
                for ions in unmatched:
                    inside = ions[(ions >= observed[0,0]) & (ions <= observed[-1,0])]
                    absent = (matches(inside, observed, cfg) == 0).sum()
                    missing.append(float(absent)/(len(inside)+4))
                delta += cfg["absence_weight"]*(missing[0]-missing[1])
            gains.append(delta)
        margins.append((float(np.mean(gains)), bool(energy)))
    return (float(np.mean([d for d,_ in margins])) if margins else 0.,
            sum(known and d > cfg["absence_weight"] for d,known in margins), len(unique))


def tournament(pool, groups, cfg):
    """Require a direct win over the leader as well as broad pairwise support."""
    profiles = [fragments(Chem.MolFromSmiles(s), cfg["max_pairs"]) for s in pool]
    edges = np.zeros((len(pool),len(pool)))
    direct = {}
    for i,j in combinations(range(len(pool)),2):
        margin, support, peaks = score_pair(profiles[i], profiles[j], groups, cfg)
        edges[j,i], edges[i,j] = margin, -margin
        if i == 0:
            direct[j] = dict(margin=margin, views=support, diagnostic_ions=peaks)
    viable = []
    for i,row in direct.items():
        row["wins"] = int((edges[i] > 0).sum())
        if (row["margin"] >= cfg["min_margin"] and row["views"] >= cfg["min_views"]
                and row["diagnostic_ions"] >= cfg["min_ions"]
                and row["wins"] >= math.ceil((len(pool)-1)/2)):
            viable.append(i)
    winner = max(viable, key=lambda i:(direct[i]["wins"],edges[i].sum(),-i), default=0)
    return winner, direct


def screen(smiles, groups, masses, cfg):
    m = Chem.MolFromSmiles(smiles)
    if not m or not masses or Chem.GetFormalCharge(m):
        return None
    exact = rd.CalcExactMolWt(m)
    ppm = min(abs(exact-mass)/mass*1e6 for mass in masses)
    if ppm > cfg["ppm"]:
        return None
    pred = fragments(m,0)
    ranks = [np.mean([w @ matches(mz-offset,pred,cfg) for mz,w,offset in scans])
             for scans in groups.values()]
    return float(np.mean(ranks)) if ranks else 0.
