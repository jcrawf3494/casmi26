"""Candidate-specific fragment evidence for Apex board experiments."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, islice

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFMCS, rdMolDescriptors


PROTON = 1.007276466812
HYDROGEN = 1.007825032
PRECURSOR_OFFSETS = {
    "[M+H]+": PROTON, "[M-H]-": -PROTON, "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158, "[M+NH4]+": 18.033823,
}


@dataclass(frozen=True)
class Spectrum:
    mz: np.ndarray
    weight: np.ndarray
    adduct: str
    energy: tuple
    precursor: float


def spectrum(row, cfg):
    adduct = row.adduct
    if adduct not in PRECURSOR_OFFSETS or row.precursor_mz is None:
        return None
    mz = np.asarray(row.ms2_mzs, dtype=float)
    weight = np.asarray(row.ms2_normalized_intensities, dtype=float)
    precursor = float(row.precursor_mz)
    if mz.ndim != 1 or mz.shape != weight.shape or not np.isfinite(precursor):
        return None
    keep = (np.isfinite(mz) & np.isfinite(weight) & (mz > 0)
            & (mz < precursor - cfg["precursor_gap"]) & (weight > 0))
    if not keep.any():
        return None
    mz, weight = mz[keep], weight[keep]
    strongest = np.argsort(-weight, kind="stable")[:cfg["max_peaks"]]
    order = strongest[np.argsort(mz[strongest], kind="stable")]
    energy = np.atleast_1d(np.asarray(row.collision_energy_ev, dtype=float))
    return Spectrum(mz[order], weight[order] / weight[order].sum(), adduct,
                    tuple(sorted(set(energy[np.isfinite(energy)]))), precursor)


def near(mz, available, cfg):
    if not len(available):
        return np.zeros(len(mz), dtype=bool)
    right = np.searchsorted(available, mz)
    lo = available[np.maximum(0, right - 1)]
    hi = available[np.minimum(right, len(available) - 1)]
    error = np.minimum(abs(lo - mz), abs(hi - mz))
    return error <= np.maximum(cfg["fragment_da"], abs(mz) * cfg["fragment_ppm"] * 1e-6)


@lru_cache(maxsize=512)
def fragments(smiles, max_pairs):
    """Enumerate connected products of one or two single-bond cuts."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ()
    bonds = [bond.GetIdx() for bond in mol.GetBonds() if bond.GetBondType() == Chem.BondType.SINGLE]
    cuts = [(bond,) for bond in bonds] + list(islice(combinations(bonds, 2), max_pairs))
    pieces = {}
    for cut in cuts:
        broken = Chem.FragmentOnBonds(mol, list(cut), addDummies=False)
        mapping = []
        parts = Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=False, fragsMolAtomMapping=mapping)
        if len(parts) < 2:
            continue
        for part, atoms in zip(parts, mapping):
            if atoms not in pieces:
                part.UpdatePropertyCache(strict=False)
                pieces[atoms] = rdMolDescriptors.CalcExactMolWt(part), frozenset(atoms), len(cut)
    return tuple(pieces.values())


def ion_masses(neutral_masses, adduct, cfg):
    carrier = [PRECURSOR_OFFSETS[adduct]]
    if adduct == "[M+NH4]+":
        carrier.append(PROTON)
    h_shifts = np.arange(-cfg["h_shifts"], cfg["h_shifts"] + 1) * HYDROGEN
    return np.unique((np.asarray(neutral_masses)[:, None, None]
                      + np.asarray(carrier)[None, :, None] + h_shifts).ravel())


def support(smiles, observed, cfg):
    pieces = fragments(smiles, cfg["max_cut_pairs"])
    direct = near(observed.mz, ion_masses([mass for mass, _, n in pieces if n == 1],
                                        observed.adduct, cfg), cfg)
    double = near(observed.mz, ion_masses([mass for mass, _, n in pieces if n == 2],
                                        observed.adduct, cfg), cfg)
    weight = cfg["double_cut_weight"]
    if observed.energy and np.mean(observed.energy) >= cfg["high_energy_ev"]:
        weight = 1.0
    return np.maximum(direct, double * weight)


def duel(leader, challenger, spectra, cfg):
    """Only fragments explained by exactly one of the two candidates can swing a duel."""
    by_view = defaultdict(list)
    for spec in spectra:
        lead, rival = support(leader, spec, cfg), support(challenger, spec, cfg)
        lead_only, rival_only = (lead > 0) & (rival == 0), (rival > 0) & (lead == 0)
        margin = float(spec.weight @ (rival * rival_only - lead * lead_only))
        by_view[(spec.adduct, spec.energy)].append((margin, int(rival_only.sum())))
    if not by_view:
        return None
    views = np.array([np.mean(measurements, axis=0) for measurements in by_view.values()])
    positive = (views[:, 0] >= cfg["min_view_margin"]) & (views[:, 1] >= cfg["min_unique_peaks"])
    needed = min(cfg["min_confirming_views"], len(views))
    margin = float(views[:, 0].mean())
    if positive.sum() < needed or np.any(views[:, 0] <= -cfg["max_opposing_margin"]):
        return None
    return margin if margin >= cfg["min_mean_margin"] else None


def fragment_pairs(parent, product, delta, cfg):
    """Use the common scaffold to distinguish unchanged fragments from edit-bearing fragments."""
    first, second = Chem.MolFromSmiles(parent), Chem.MolFromSmiles(product)
    match = rdFMCS.FindMCS([first, second], timeout=cfg["mcs_timeout"],
                         bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                         ringMatchesRingOnly=True, completeRingsOnly=True)
    if match.canceled or match.numAtoms < cfg["min_context_atoms"]:
        return (), ()
    if match.numAtoms < min(first.GetNumHeavyAtoms(), second.GetNumHeavyAtoms()) - cfg["max_sub_atoms"]:
        return (), ()
    pattern = Chem.MolFromSmarts(match.smartsString)
    # Ambiguous scaffold mappings cannot localize an edit.
    maps = [mol.GetSubstructMatches(pattern, maxMatches=2) for mol in (first, second)]
    if any(len(mapping) != 1 for mapping in maps):
        return (), ()
    parent_map, product_map = [dict(zip(mapping[0], range(len(mapping[0])))) for mapping in maps]
    joined = defaultdict(set)
    for mass, atoms, _ in fragments(product, cfg["max_cut_pairs"]):
        joined[frozenset(product_map[i] for i in atoms if i in product_map)].add(mass)
    shifted, stable = set(), set()
    for mass, atoms, _ in fragments(parent, cfg["max_cut_pairs"]):
        shared = frozenset(parent_map[i] for i in atoms if i in parent_map)
        if not shared:
            continue
        for changed in joined[shared]:
            if abs(changed - mass - delta) <= cfg["fragment_da"]:
                shifted.add((mass, changed))
            elif abs(changed - mass) <= cfg["fragment_da"]:
                stable.add((mass, changed))
    return tuple(sorted(shifted)), tuple(sorted(stable))


def localization(query, reference, shifted, stable, cfg):
    """Count peaks supported in both measured spectra by each kind of predicted fragment."""
    def matched(pairs):
        ions = []
        for first, second in pairs:
            expected = ion_masses([first], reference.adduct, cfg)
            ions.extend(expected[near(expected, reference.mz, cfg)] + second - first)
        return near(query.mz, np.sort(ions), cfg)

    shift, same = matched(shifted), matched(stable)
    # A query peak explained both ways supplies no evidence for the edit site.
    shift_only, same_only = shift & ~same, same & ~shift
    if shift_only.sum() < cfg["min_shifted_peaks"] or same_only.sum() < cfg["min_stable_peaks"]:
        return 0.0
    return float(query.weight[shift_only].sum() + query.weight[same_only].sum())
