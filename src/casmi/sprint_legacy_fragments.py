"""Saved 050 fragments plus explicit, hash-free enumeration for unseen structures.

Saved vocabularies are authoritative. New structures use the original feature grammar,
with a fixed seeded ring-pair order instead of the historical SMILES digest seed.
This extension is reported, not represented as exact historical feature parity.
"""
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import itertools
import io
import zipfile
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from . import sprint_legacy_inverse as im, sprint_legacy_forward as fm
from .metric import smiles_to_inchikey14


def descriptor(mol, mass, parent_mass, cuts, cfg):
    counts = [sum(a.GetAtomicNum() == z for a in mol.GetAtoms()) for z in (6, 7, 8, 16, 15, 9, 17, 35, 53)]
    n = max(mol.GetNumAtoms(), 1)
    return [mass / cfg['forward_mass_scale'], mass / max(parent_mass, 1.), n / cfg['max_atoms'],
            *[c / cfg['forward_count_scale'] for c in counts],
            sum(a.GetIsAromatic() for a in mol.GetAtoms()) / n,
            sum(a.IsInRing() for a in mol.GetAtoms()) / n, cuts / 2.]


def enumerate_fragments(smiles, cfg, seed):
    graph = im.graph(smiles)
    if graph is None:
        raise ValueError('Invalid structure in deployment fragment enumeration')
    mol = Chem.MolFromSmiles(graph['smiles'])
    parent = float(rdMolDescriptors.CalcExactMolWt(mol))
    entries = {graph['smiles']: (parent, descriptor(mol, parent, parent, 0, cfg))}
    singles = [(b.GetIdx(),) for b in mol.GetBonds() if not b.IsInRing()]
    pairs = list(itertools.combinations([b.GetIdx() for b in mol.GetBonds() if b.IsInRing()], 2))
    if pairs:
        pairs = [pairs[int(i)] for i in np.random.default_rng(seed).permutation(len(pairs))[:cfg['forward_ring_pair_cap']]]
    for cut in singles + pairs:
        edited = Chem.RWMol(mol)
        for index in cut:
            bond = mol.GetBondWithIdx(index)
            edited.RemoveBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        try:
            fragments = Chem.GetMolFrags(edited.GetMol(), asMols=True, sanitizeFrags=False)
        except (RuntimeError, ValueError):
            continue
        if len(fragments) < 2:
            continue
        for fragment in fragments:
            try:
                Chem.SanitizeMol(fragment)
                if not fragment.GetNumAtoms():
                    continue
                text = Chem.MolToSmiles(fragment, canonical=True, isomericSmiles=False)
                mass = float(rdMolDescriptors.CalcExactMolWt(fragment))
                if mass > 0 and np.isfinite(mass):
                    entries.setdefault(text, (mass, descriptor(fragment, mass, parent, len(cut), cfg)))
            except (RuntimeError, ValueError):
                continue
        if len(entries) >= cfg['forward_max_fragments']:
            break
    order = [graph['smiles']] + sorted(k for k in entries if k != graph['smiles'])
    order = order[:cfg['forward_max_fragments']]
    return (np.asarray([entries[k][0] for k in order], np.float32),
            np.asarray([entries[k][1] for k in order], np.float32),
            dict(raw=len(entries), retained=len(order), censored=len(entries) > len(order)))


class DeploymentBank(fm.FragmentBank):
    def __init__(self, archive, folder, cfg, seed):
        super().__init__(folder, cfg)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.archive = zipfile.ZipFile(archive)
        self.names = set(self.archive.namelist())
        self.seed = seed
        self.saved_keys, self.new_keys = set(), set()

    def base(self, smiles):
        key = smiles_to_inchikey14(smiles)
        if key is None:
            raise ValueError('Invalid candidate key')
        if key in self.memory:
            self.memory.move_to_end(key)
            return self.memory[key]
        name = key + '.npz'
        path = self.folder / name
        if name in self.names or path.exists():
            source = io.BytesIO(self.archive.read(name)) if name in self.names else path
            with np.load(source, allow_pickle=False) as data:
                value = (data['mass'], data['features'], dict(raw=int(data['raw']),
                         retained=len(data['mass']), censored=bool(data['censored'])))
            (self.saved_keys if name in self.names else self.new_keys).add(key)
        else:
            value = enumerate_fragments(smiles, self.cfg, self.seed)
            temporary = path.with_suffix('.partial.npz')
            np.savez_compressed(temporary, mass=value[0], features=value[1],
                                raw=value[2]['raw'], censored=value[2]['censored'])
            temporary.replace(path)
            self.new_keys.add(key)
        if value[1].shape != (len(value[0]), 15) or not np.isfinite(value[1]).all():
            raise ValueError('Invalid 050 fragment feature schema')
        self.memory[key] = value
        while len(self.memory) > self.cfg['forward_memory_cache']:
            self.memory.popitem(last=False)
        return value
