"""Competition-only candidate edits, compact analog search, and fragment explanations.

These helpers use RDKit and the competition's training structures only. Papers motivate
the experiments; no external database, code, or pretrained artifact is imported.
"""
from __future__ import annotations

from itertools import combinations
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from . import ownweights as ow
from .metric import smiles_to_inchikey14


HYDROGEN_MASS = 1.00782503223
PROTON_MASS = 1.00727646662
ATOM_CHOICES = (6, 7, 8, 9, 16, 17)


def compact_signature(group, cfg):
    """A small, normalized spectrum signature for CPU analog search."""
    sub = group.sort_values(["instrument_type", "precursor_mz"], kind="stable")
    sub = sub.iloc[: cfg["max_spectra"]]
    vectors = [
        ow.histogram(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz,
                     cfg["n_bins"], cfg["bin_da"], cfg["max_peaks"])
        for _, r in sub.iterrows()
    ]
    if not vectors:
        return np.zeros(2 * cfg["n_bins"], dtype=np.float32)
    result = np.mean(vectors, axis=0).astype(np.float32)
    return result / max(float(np.linalg.norm(result)), 1e-10)


def top_analogs(query, reference, masses, target_mass, max_gap, count, block_size=4096):
    """Stable top-k cosine search with a neutral-mass-gap bound and bounded RAM."""
    query = np.asarray(query, dtype=np.float32)
    masses = np.asarray(masses, dtype=float)
    best = []
    for start in range(0, len(reference), block_size):
        stop = min(start + block_size, len(reference))
        ok = np.flatnonzero(np.isfinite(masses[start:stop]) &
                            (np.abs(masses[start:stop] - target_mass) <= max_gap))
        if not len(ok):
            continue
        scores = np.asarray(reference[start:stop][ok], dtype=np.float32) @ query
        best.extend((float(score), int(start + index)) for score, index in zip(scores, ok))
        best.sort(key=lambda x: (-x[0], x[1]))
        del best[count:]
    return best


def _sanitized_smiles(edit):
    try:
        mol = edit.GetMol()
        Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        return Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    except (ValueError, RuntimeError, Chem.rdchem.KekulizeException):
        return None


def one_edit_smiles(smiles, atom_choices=ATOM_CHOICES, max_raw=None, diagnostics=None):
    """Deterministic local graph edits; explicit mass filtering happens afterward.

    Operations: pendant-atom addition/removal, atom substitution, and single/double
    bond-order exchange. These are intentionally conservative: no target is inserted.
    """
    if max_raw is not None:
        raise ValueError('Raw edit caps can starve edit types; cap after mass filtering instead')
    counts = dict(substitution=0, addition=0, removal=0, bond_order=0)
    if diagnostics is not None:
        diagnostics.update(counts)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    seen = {Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)}
    output = []

    def keep(edit, operation):
        candidate = _sanitized_smiles(edit)
        if candidate and candidate not in seen:
            seen.add(candidate)
            output.append(candidate)
            counts[operation] += 1

    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        if atom.GetAtomicNum() in atom_choices:
            for element in atom_choices:
                if element == atom.GetAtomicNum():
                    continue
                edit = Chem.RWMol(mol)
                edit.GetAtomWithIdx(i).SetAtomicNum(element)
                keep(edit, 'substitution')
        for element in atom_choices:
            edit = Chem.RWMol(mol)
            j = edit.AddAtom(Chem.Atom(element))
            edit.AddBond(i, j, Chem.BondType.SINGLE)
            keep(edit, 'addition')
        if atom.GetDegree() == 1 and mol.GetNumAtoms() > 1:
            edit = Chem.RWMol(mol)
            edit.RemoveAtom(i)
            keep(edit, 'removal')

    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            continue
        if bond.GetBondType() not in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE):
            continue
        edit = Chem.RWMol(mol)
        b = edit.GetBondBetweenAtoms(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        b.SetBondType(Chem.BondType.DOUBLE if bond.GetBondType() == Chem.BondType.SINGLE
                      else Chem.BondType.SINGLE)
        keep(edit, 'bond_order')
    if diagnostics is not None:
        diagnostics.update(counts)
    return output


def mass_filtered_edits(analogs, target_mass, ppm, limit, target_formula=None,
                        atom_choices=ATOM_CHOICES, max_raw_per_analog=None,
                        return_diagnostics=False):
    """Enumerate every local edit, mass-filter, dedupe, then cap globally.

    No report answer is accepted. Stable ordering uses mass error, analog rank,
    then identity; pre-cap keys allow a separate coverage diagnosis afterward.
    """
    if max_raw_per_analog is not None:
        raise ValueError('Use complete edits and a post-mass-filter proposal limit')
    diag = dict(raw_edits=0, mass_survivors=0, unique_before_cap=0,
                operations=dict(substitution=0, addition=0, removal=0, bond_order=0),
                reachable_keys=[], proposal_truncated=False, invalid_mass=False)
    if not np.isfinite(target_mass) or target_mass <= 0:
        diag['invalid_mass'] = True
        return ([], diag) if return_diagnostics else []
    tolerance = target_mass * ppm * 1e-6
    candidates = {}
    for analog_rank, analog_smiles in enumerate(analogs):
        operations = {}
        edits = one_edit_smiles(analog_smiles, atom_choices, diagnostics=operations)
        diag['raw_edits'] += len(edits)
        for operation, count in operations.items():
            diag['operations'][operation] += count
        for smiles in edits:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            error = abs(rdMolDescriptors.CalcExactMolWt(mol) - target_mass)
            if error > tolerance:
                continue
            if target_formula and rdMolDescriptors.CalcMolFormula(mol) != target_formula:
                continue
            key = smiles_to_inchikey14(smiles)
            if key:
                diag['mass_survivors'] += 1
                score = (error, analog_rank, key, smiles)
                if key not in candidates or score < candidates[key]:
                    candidates[key] = score
    ordered = sorted(candidates.values())
    diag['reachable_keys'] = [row[2] for row in ordered]
    diag['unique_before_cap'] = len(ordered)
    diag['proposal_truncated'] = len(ordered) > limit
    result = [(row[2], row[3]) for row in ordered[:limit]]
    return (result, diag) if return_diagnostics else result


def fragment_masses(smiles, max_cuts=1, max_bonds=64, max_components=4096,
                    hydrogen_transfer=2):
    """Approximate neutral fragment masses from one/two bond removals.

    Atom masses retain the source molecule's hydrogen count; ±H transfers are added
    explicitly. This is a cheap diagnostic, not a physical fragmentation simulator.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.empty(0, dtype=np.float64)
    atoms = list(mol.GetAtoms())
    if not atoms:
        return np.empty(0, dtype=np.float64)
    # Use exact isotope masses; averaged atomic masses miss high-resolution peaks.
    periodic = Chem.GetPeriodicTable()
    base = np.array([periodic.GetMostCommonIsotopeMass(a.GetAtomicNum()) +
                     a.GetTotalNumHs() * HYDROGEN_MASS for a in atoms], dtype=float)
    bonds = list(mol.GetBonds())[:max_bonds]
    adj = [[] for _ in atoms]
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adj[a].append((b, bond.GetIdx()))
        adj[b].append((a, bond.GetIdx()))
    masses = set()
    cut_sets = ((b.GetIdx(),) for b in bonds)
    if max_cuts >= 2:
        cut_sets = list(cut_sets) + list(combinations((b.GetIdx() for b in bonds), 2))
    for cut in cut_sets:
        blocked = set(cut)
        visited = set()
        for root in range(len(atoms)):
            if root in visited:
                continue
            stack = [root]
            visited.add(root)
            members = []
            while stack:
                u = stack.pop()
                members.append(u)
                for v, edge in adj[u]:
                    if edge not in blocked and v not in visited:
                        visited.add(v)
                        stack.append(v)
            if len(members) == len(atoms):
                continue
            neutral = float(base[members].sum())
            for h in range(-hydrogen_transfer, hydrogen_transfer + 1):
                value = neutral + h * HYDROGEN_MASS
                if value > 0:
                    masses.add(round(value, 6))
            if len(masses) >= max_components:
                return np.array(sorted(masses), dtype=np.float64)
    return np.array(sorted(masses), dtype=np.float64)


def fragment_explanation_score(smiles, spectra, cfg):
    """Fraction of observed intensity explained by approximate bond-cut fragments."""
    neutral = fragment_masses(smiles, cfg["max_cuts"], cfg["max_bonds"],
                              cfg["max_fragments"], cfg["hydrogen_transfer"])
    if not len(neutral):
        return 0.0
    values = []
    for row in spectra:
        if str(row.adduct) not in cfg["supported_adducts"]:
            continue
        sign = -1.0 if str(row.ionization_mode).lower().startswith("neg") else 1.0
        ions = np.sort(neutral + sign * PROTON_MASS)
        mz = np.asarray(row.ms2_mzs, dtype=float)
        intensity = np.asarray(row.ms2_normalized_intensities, dtype=float)
        good = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
        mz, intensity = mz[good], intensity[good]
        if not len(mz):
            continue
        top = np.argsort(-intensity, kind="stable")[: cfg["score_peaks"]]
        mz, intensity = mz[top], np.sqrt(intensity[top])
        position = np.searchsorted(ions, mz)
        left = np.abs(mz - ions[np.clip(position - 1, 0, len(ions) - 1)])
        right = np.abs(mz - ions[np.clip(position, 0, len(ions) - 1)])
        tolerance = np.maximum(cfg["fragment_da"], mz * cfg["fragment_ppm"] * 1e-6)
        explained = np.minimum(left, right) <= tolerance
        values.append(float(intensity[explained].sum() / intensity.sum()))
    return float(np.mean(values)) if values else 0.0
