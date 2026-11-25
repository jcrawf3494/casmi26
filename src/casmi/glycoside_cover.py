"""exp_149: cover every attachment site of a glycoside instead of picking one (idea_112, Author: J).

The metric key is the InChIKey first block after stereo is stripped, so glucose, galactose and
mannose give the same key, as do rhamnose and fucose. A new glycoside of a known aglycone is then
pinned down, as far as the metric cares, by which aglycone, which sugar block and which site
carries it. Sites are few (a flavonol has five OH groups), so the whole set of site isomers fits
in a handful of slots: the expected reciprocal rank of an uncommitted cover of k keys is H_k / k
(0.52 at k = 4), against about 0.09 for our single best class 3 pick (exp_136). idea_112 was
shelved because MS/MS rarely fixes the site; with 25 slots it does not have to.

This module measures, on the 250 ``enveda-np-examples`` structures:

1. **Share.** Which answers are glycosides: sugar rings (5- or 6-membered, one ring oxygen,
   sp3 carbons, not fused, enough exocyclic oxygens) joined to the rest through the anomeric
   carbon. Cutting those glycosidic bonds leaves one aglycone and one or more sugar blocks (a
   block keeps its internal chain and acyl groups as they are).
2. **Database aglycone.** Whether the aglycone's metric key is in the candidate pool, and how
   many pool structures share its formula (how hard picking the aglycone is).
3. **Cover size.** The distinct keys made by placing the true blocks on every eligible site of
   the aglycone (OH for O-glycosides, aromatic CH for C-glycosides, NH for N-glycosides), each
   block on its own site; ``k`` and whether the answer is among them (it must be: a check).
4. **Spectra.** Whether the aglycone ion (precursor minus the block masses) is visible in the
   molecule's own spectra, and how often non-glycosides show a common sugar loss anyway (the
   label-free flag's false-positive rate).
5. **Scenario.** 0.39 x share with a database aglycone, k <= ``max_k`` and a visible sugar loss x
   P(aglycone picked) x E[RR] for a cover placed from slot 2.

Optimistic where stated: blocks keep their true internal structure (a disaccharide's linkage is
not enumerated) and the ring form is taken as given.
"""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import sprint_io as io
from .set_families import DELTAS, H, expected_rr, load_cohort, mol_key, _quiet

REVISION = 1
COLUMNS = ['key', 'proxy', 'glycoside', 'sugar_flag', 'blocks', 'sugars', 'site_types', 'aglycone_key', 'aglycone_in_pool',
           'aglycone_formula', 'aglycone_formula_in_pool', 'block_mass', 'eligible_sites', 'k', 'capped', 'answer_in_cover',
           'own_loss_visible']
FLAGS = ('aglycone_in_pool', 'capped', 'answer_in_cover', 'own_loss_visible')
SUGAR_LOSSES = {'hexose': DELTAS['hexose'], 'deoxyhexose': DELTAS['deoxyhexose'], 'pentose': DELTAS['pentose'],
                'hexuronic': DELTAS['hexuronic'], 'dihexose': 2 * DELTAS['hexose'],
                'hexose_deoxyhexose': DELTAS['hexose'] + DELTAS['deoxyhexose'], 'hexose_pentose': DELTAS['hexose'] + DELTAS['pentose']}


def sugar_rings(mol):
    """Ring atom tuples that look like pyranose or furanose sugars."""
    rings = []
    info = mol.GetRingInfo()
    for ring in info.AtomRings():
        if len(ring) not in (5, 6):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        oxygens = [a for a in atoms if a.GetSymbol() == 'O']
        carbons = [a for a in atoms if a.GetSymbol() == 'C']
        if len(oxygens) != 1 or len(carbons) != len(ring) - 1:
            continue
        if any(a.GetIsAromatic() or info.NumAtomRings(a.GetIdx()) != 1 for a in atoms):
            continue
        if any(b.GetBondType().name != 'SINGLE' for b in mol.GetBonds()
               if b.GetBeginAtomIdx() in ring and b.GetEndAtomIdx() in ring):
            continue
        ring_set = set(ring)
        oxygenated = sum(any(n.GetSymbol() == 'O' and n.GetIdx() not in ring_set for n in c.GetNeighbors()) for c in carbons)
        if oxygenated >= len(ring) - 3:
            rings.append(tuple(ring))
    return rings


def sugar_atoms(mol, rings):
    """Ring atoms of the sugars plus their own exocyclic carbons (C6 CH2, a deoxy CH3, a uronic COOH).

    An exocyclic carbon counts as the sugar's when it is acyclic, not aromatic and bonded to no carbon
    other than its ring carbon, so a 1->6 linked sugar's oxygen is seen as interglycosidic and the
    CH2 of C5 is never cut as if it were a C-glycoside."""
    ring_atoms = {i for r in rings for i in r}
    out = set(ring_atoms)
    for i in ring_atoms:
        atom = mol.GetAtomWithIdx(i)
        if atom.GetSymbol() != 'C':
            continue
        for x in atom.GetNeighbors():
            if x.GetIdx() in ring_atoms or x.GetSymbol() != 'C' or x.IsInRing() or x.GetIsAromatic():
                continue
            if all(n.GetIdx() == i or n.GetSymbol() != 'C' for n in x.GetNeighbors()):
                out.add(x.GetIdx())
    return out


def glycosidic_bonds(mol, rings):
    """(anomeric carbon, aglycone-side atom) bonds that join a sugar block to the rest."""
    in_sugar = sugar_atoms(mol, rings)
    out = []
    for ring in rings:
        ring_o = next(i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == 'O')
        for i in ring:
            atom = mol.GetAtomWithIdx(i)
            if atom.GetSymbol() != 'C' or ring_o not in [n.GetIdx() for n in atom.GetNeighbors()]:
                continue
            for x in atom.GetNeighbors():
                xi = x.GetIdx()
                if xi in ring or xi in in_sugar:
                    continue
                if x.GetSymbol() == 'O':
                    others = [n.GetIdx() for n in x.GetNeighbors() if n.GetIdx() != i]
                    if not others or any(o in in_sugar for o in others):
                        continue  # free anomeric OH, or an interglycosidic oxygen
                    out.append((i, xi))
                elif x.GetSymbol() in ('C', 'N', 'S') and not _small_substituent(mol, i, xi):
                    out.append((i, xi))
    return out


def _small_substituent(mol, anomeric, x):
    """True when x starts a small group of the sugar itself (CH2OH, CH3, COOH), not an aglycone."""
    from .set_families import _side
    side = _side(mol, x, anomeric)
    return len(side) <= 3 and all(mol.GetAtomWithIdx(i).GetSymbol() in ('C', 'O') for i in side)


def split(mol):
    """Aglycone (with H at each cut), the sugar blocks (with a dummy at the anomeric carbon), and the cut site types.

    Returns None for non-glycosides and for structures whose cuts leave more than one aglycone part."""
    from rdkit import Chem
    rings = sugar_rings(mol)
    if not rings:
        return None
    bonds = glycosidic_bonds(mol, rings)
    if not bonds:
        return None
    m = Chem.Mol(mol)
    for a in m.GetAtoms():
        a.SetAtomMapNum(a.GetIdx() + 1)
    idx = [m.GetBondBetweenAtoms(a, x).GetIdx() for a, x in bonds]
    frags = Chem.GetMolFrags(Chem.FragmentOnBonds(m, idx, addDummies=True), asMols=True, sanitizeFrags=False)
    in_sugar = {i for r in rings for i in r}
    aglycones, blocks = [], []
    for f in frags:
        original = {a.GetAtomMapNum() - 1 for a in f.GetAtoms() if a.GetAtomMapNum()}
        (blocks if original & in_sugar else aglycones).append(f)
    if len(aglycones) != 1:
        return None
    site_type = {x: mol.GetAtomWithIdx(x).GetSymbol() + ('ar' if mol.GetAtomWithIdx(x).GetIsAromatic() else '') for _, x in bonds}
    aglycone = _cap(aglycones[0])
    if aglycone is None:
        return None
    return dict(aglycone=aglycone, blocks=blocks, bonds=bonds, site_types=sorted(set(site_type.values())), n_blocks=len(blocks),
                sugars=len(rings))


def _cap(frag):
    """Replace cut dummies by hydrogens and keep atom map numbers (original indices + 1)."""
    from rdkit import Chem
    rw = Chem.RWMol(frag)
    for a in sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0], reverse=True):
        nb = rw.GetAtomWithIdx(a).GetNeighbors()[0]
        if nb.GetNoImplicit() or nb.GetIsAromatic():
            nb.SetNumExplicitHs(nb.GetNumExplicitHs() + 1)
        rw.RemoveAtom(a)
    try:
        m = rw.GetMol(); Chem.SanitizeMol(m)
        return m
    except Exception:
        return None


def eligible_sites(aglycone, site_types):
    """Aglycone atoms that can carry a block of the given site types: OH, aromatic CH, NH."""
    sites = []
    for a in aglycone.GetAtoms():
        h = a.GetTotalNumHs()
        if h < 1:
            continue
        sym = a.GetSymbol() + ('ar' if a.GetIsAromatic() else '')
        if sym == 'O' and 'O' in site_types and a.GetDegree() == 1:
            sites.append(a.GetIdx())
        elif sym == 'Car' and 'Car' in site_types:
            sites.append(a.GetIdx())
        elif sym in ('N', 'Nar') and sym in site_types:
            sites.append(a.GetIdx())
        elif sym == 'C' and 'C' in site_types:
            sites.append(a.GetIdx())
    return sites


def _attach(aglycone, placements):
    """Bond each block's dummy neighbour to its aglycone site; return the metric key."""
    from rdkit import Chem
    rw = Chem.RWMol(aglycone)
    for site, block in placements:
        start = rw.GetNumAtoms()
        rw.InsertMol(block)
        dummy = next(a.GetIdx() for a in rw.GetAtoms() if a.GetIdx() >= start and a.GetAtomicNum() == 0)
        anomeric = rw.GetAtomWithIdx(dummy).GetNeighbors()[0].GetIdx()
        s = rw.GetAtomWithIdx(site)
        if s.GetNumExplicitHs():
            s.SetNumExplicitHs(s.GetNumExplicitHs() - 1)
        rw.AddBond(site, anomeric, Chem.BondType.SINGLE)
        rw.RemoveAtom(dummy)
    return mol_key(rw.GetMol())


def cover(parts, limit=2000):
    """Distinct keys from placing the true blocks on distinct eligible sites (each block on one site)."""
    sites = eligible_sites(parts['aglycone'], parts['site_types'])
    blocks = parts['blocks']
    keys, tried = set(), 0
    for chosen in itertools.permutations(sites, len(blocks)):
        tried += 1
        if tried > limit:
            return keys, len(sites), True
        k = _attach(parts['aglycone'], list(zip(chosen, blocks)))
        if k:
            keys.add(k)
    return keys, len(sites), False


def sugar_loss_visible(spectra, losses, tol, min_intensity):
    """Any spectrum with a peak at precursor minus one of ``losses`` (H adducts; neutral loss)."""
    for _, (mz, w, precursor) in spectra:
        if not len(mz):
            continue
        rel = (w ** 2) / max(float((w ** 2).max()), 1e-12)   # sqrt weights back to the base-fragment scale
        for loss in losses:
            hit = np.abs(mz - (precursor - loss)) <= tol
            if np.any(hit & (rel >= min_intensity)):
                return True
    return False


def _cover_job(job):
    """Split one structure and enumerate its cover; plain values only, so it runs in a worker."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from .set_families import plain
    smiles, limit = job
    _quiet()
    parts = split(plain(smiles))
    if parts is None:
        return None
    agly = parts['aglycone']
    keys, sites, capped = cover(parts, limit)
    return dict(blocks=parts['n_blocks'], sugars=parts['sugars'], site_types='|'.join(parts['site_types']),
                aglycone_key=mol_key(agly), aglycone_formula=CalcMolFormula(agly), aglycone_mass=ExactMolWt(agly),
                aglycone_smiles=Chem.MolToSmiles(agly), keys=keys, eligible_sites=sites, capped=capped)


def analyse(cohort, pool_frame, cfg):
    """Per-structure glycoside record: blocks, aglycone, database membership, cover size, spectra."""
    _quiet()
    pool_keys = set(pool_frame.key)
    formula_counts = pool_frame.formula.value_counts()
    all_losses = list(SUGAR_LOSSES.values())
    from .set_families import parallel_map
    records = parallel_map(_cover_job, [(s, cfg['enumeration_limit']) for s in cohort.smiles], cfg.get('workers', 1),
                           'Glycosides: split and cover')
    rows = []
    for r, rec in zip(cohort.itertuples(index=False), records):
        flag = sugar_loss_visible(r.spectra, all_losses, cfg['fragment_tol_da'], cfg['min_intensity'])
        row = dict(key=r.key, proxy=r.proxy, glycoside=rec is not None, sugar_flag=flag)
        if rec is not None:
            loss = r.exact_mass - rec['aglycone_mass']
            row.update(blocks=rec['blocks'], sugars=rec['sugars'], site_types=rec['site_types'],
                       aglycone_key=rec['aglycone_key'], aglycone_in_pool=rec['aglycone_key'] in pool_keys,
                       aglycone_formula=rec['aglycone_formula'],
                       aglycone_formula_in_pool=int(formula_counts.get(rec['aglycone_formula'], 0)), block_mass=loss,
                       eligible_sites=rec['eligible_sites'], k=len(rec['keys']), capped=rec['capped'],
                       answer_in_cover=r.metric_key in rec['keys'],
                       own_loss_visible=sugar_loss_visible(r.spectra, [loss], cfg['fragment_tol_da'], cfg['min_intensity']))
        rows.append(row)
    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    for c in FLAGS:
        table[c] = table[c].astype('boolean').fillna(False).astype(bool)
    return table


def summarize(table, cfg):
    g = table[table.glycoside]
    usable = g[g.aglycone_in_pool & g.answer_in_cover & g.k.le(cfg['max_k']) & ~g.capped]
    seen = usable[usable.own_loss_visible]
    rr1 = [expected_rr(int(k)) for k in usable.k]; rr2 = [expected_rr(int(k), 1) for k in usable.k]
    groups = {}
    for name, part in [('all', table)] + list(table.groupby('proxy', sort=True)):
        pg = part[part.glycoside]
        groups[name] = dict(n=int(len(part)), glycoside_share=float(part.glycoside.mean()) if len(part) else None,
                            glycoside_with_pool_aglycone_share=float((part.glycoside & part.aglycone_in_pool).mean()) if len(part) else None,
                            mono_block_share_of_glycosides=float(pg.blocks.eq(1).mean()) if len(pg) else None)
    k_bins = pd.cut(g.k.astype(float), [0, 1, 3, 6, 12, 24, np.inf], labels=['1', '2-3', '4-6', '7-12', '13-24', '>24']).value_counts().sort_index()
    flag = dict(tpr=float(table.loc[table.glycoside, 'sugar_flag'].mean()) if table.glycoside.any() else None,
                fpr=float(table.loc[~table.glycoside, 'sugar_flag'].mean()) if (~table.glycoside).any() else None)
    n = max(len(table), 1)
    share = len(seen) / n; rr = float(np.mean([expected_rr(int(k), 1) for k in seen.k])) if len(seen) else 0.
    scenario = {str(p): cfg['hidden_c3_share'] * share * p * rr for p in cfg['aglycone_pick_rates']}
    return dict(groups=groups, glycosides=int(len(g)), cover_check=float(g.answer_in_cover.mean()) if len(g) else None,
                k_distribution={str(k): int(v) for k, v in k_bins.items()}, median_k=float(g.k.median()) if len(g) else None,
                median_aglycone_formula_in_pool=float(g.aglycone_formula_in_pool.median()) if len(g) else None,
                usable=int(len(usable)), usable_share=len(usable) / n, usable_loss_visible=int(len(seen)),
                mean_rr_slot1_usable=float(np.mean(rr1)) if rr1 else None, mean_rr_slot2_usable=float(np.mean(rr2)) if rr2 else None,
                sugar_flag=flag, scenario=dict(share=share, rr_slot2=rr, gain_by_aglycone_pick_rate=scenario))


def run(cfg, paths, out, code):
    """exp_149 end to end."""
    from .class3_bench import finite, locate
    started = time.monotonic(); out = Path(out)
    train_path = locate(paths.WORK, cfg['train_path']) if cfg.get('train_path') else Path(paths.TRAIN_PARQUET)
    cohort = load_cohort(train_path, cfg['library'])
    pool_frame = pd.read_parquet(locate(paths.WORK, cfg['pool']) / 'pool.parquet', columns=['key', 'formula'])
    print(f"Cohort {cfg['library']}: {len(cohort)} structures; pool {len(pool_frame):,} structures", flush=True)
    table = analyse(cohort, pool_frame, cfg)
    io.write_frame(out / 'exp149_glycosides.parquet', table)
    summary = summarize(table, cfg)
    for name, entry in summary['groups'].items():
        print(f'GLYCOSIDES {name}: {entry}', flush=True)
    print(f"Cover: {summary['glycosides']} glycosides, answer in cover {summary['cover_check']}, k {summary['k_distribution']}, "
          f"median k {summary['median_k']}; aglycone formula shared by a median {summary['median_aglycone_formula_in_pool']} pool structures", flush=True)
    print(f"USABLE (database aglycone, k <= {cfg['max_k']}): {summary['usable']} ({summary['usable_share']:.3f} of the cohort), "
          f"{summary['usable_loss_visible']} with the aglycone ion visible; E[RR] slot 1 {summary['mean_rr_slot1_usable']}, "
          f"from slot 2 {summary['mean_rr_slot2_usable']}", flush=True)
    print('SUGAR-LOSS FLAG (label free):', summary['sugar_flag'], flush=True)
    print('SCENARIO (board gain if hidden class 3 is this glycosylated):', summary['scenario'], flush=True)
    share = summary['usable_share']
    verdict = 'COVER_WORTH_BUILDING' if share >= cfg['worth_bar'] else ('COVER_NARROW' if share >= cfg['narrow_bar'] else 'COVER_RARE')
    return finite(dict(verdict=verdict, revision=REVISION, library=cfg['library'], structures=len(cohort), **summary,
                       seconds=time.monotonic() - started,
                       validation='Structure analysis of enveda-np-examples; the hidden set is read only by a board run.'))
