"""exp_148: do test molecules come in families? (idea_096, Author: J).

The hidden test is about 400 natural products from Enveda's extracts. Natural products from one
organism come in biosynthetic families: an aglycone and its glycosides, a phenol and its methyl
ether, an acid and its acyl esters. If a class 3 molecule (absent from PubChem and COCONUT) has a
one-step relative *inside the test set* that the pipeline solves, that relative is a better seed
than any database relative, and the mass difference between the two names the edit exactly.

This module measures that on the 250 ``enveda-np-examples`` structures, the host's examples of the
test's own chemistry, instrument and pipeline:

1. **Structure.** For every ordered pair (seed Y, target X) whose exact masses differ by one of
   ``DELTAS`` (a sugar, a methyl, an oxygen, an acyl group ...), apply that one edit to Y at every
   eligible site (``ADD`` templates when X is heavier, a single-bond cut when X is lighter) and
   ask whether X's metric key is among the products. X is *seedable* when some Y in the set
   produces it. ``k`` is the number of distinct keys the edit makes from Y; ordering them
   uniformly gives an expected reciprocal rank H_k / k.
2. **Spectra, label free.** Each molecule's neutral mass from its own spectra (median over
   spectra, adduct shifts as everywhere else), pairs whose observed difference matches a delta
   within ``pair_ppm``, and the best modified cosine between their spectra. Recall: the share of
   true one-step pairs found at each cosine threshold. Precision: the share of found pairs that
   are one-step pairs (and the share that are at least related, Tanimoto >= ``related_tanimoto``).
3. **Scenario.** 0.39 (hidden class 3 share) x seedable-and-found share x partner solve rate x
   E[RR]: what the mechanism could add on the board if the hidden set is as related as this one.

Caveats: the examples may be curated for diversity (fewer families than a raw extract set); the
hidden set is larger (400), so it can only have more partners per molecule; the scenario assumes
class 3 molecules are as related as these mostly-database ones.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import sprint_io as io

REVISION = 1
ENVEDA = 'enveda-np-examples'
H = 1.00782503207
# Residue added by one biosynthetic step (exact monoisotopic mass) and the groups that make it.
# ADD templates attach the group at every matching site of the lighter structure.
DELTAS = {
    'hexose': 162.0528234315, 'deoxyhexose': 146.0579088094, 'pentose': 132.0422587452, 'hexuronic': 176.0320879894,
    'methyl': 14.0156500642, 'oxygen': 15.9949146221, 'acetyl': 42.0105646863, 'malonyl': 86.0003939305,
    'coumaroyl': 146.0367794368, 'caffeoyl': 162.0316940589, 'feruloyl': 176.0473441231, 'galloyl': 152.0109584748,
    'sulfate': 79.9568145563, 'prenyl': 68.0626003900, 'hydrogenation': 2.0156500642,
}
_HEX = 'C1OC(CO)C(O)C(O)C1O'
ADD = {
    'hexose': [f'[OX2H1:1]>>[O:1]{_HEX}', f'[cH1:1]>>[c:1]{_HEX}'],
    'deoxyhexose': ['[OX2H1:1]>>[O:1]C1OC(C)C(O)C(O)C1O', '[cH1:1]>>[c:1]C1OC(C)C(O)C(O)C1O'],
    'pentose': ['[OX2H1:1]>>[O:1]C1OCC(O)C(O)C1O', '[OX2H1:1]>>[O:1]C1OC(CO)C(O)C1O', '[cH1:1]>>[c:1]C1OCC(O)C(O)C1O'],
    'hexuronic': ['[OX2H1:1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O'],
    'methyl': ['[OX2H1:1]>>[O:1]C', '[NX3;H1,H2;!$(NC=O):1]>>[N:1]C'],
    'oxygen': ['[cH1:1]>>[c:1]O', '[CX4;H1,H2,H3:1]>>[C:1]O'],
    'acetyl': ['[OX2H1:1]>>[O:1]C(C)=O'],
    'malonyl': ['[OX2H1:1]>>[O:1]C(=O)CC(=O)O'],
    'coumaroyl': ['[OX2H1:1]>>[O:1]C(=O)C=Cc1ccc(O)cc1'],
    'caffeoyl': ['[OX2H1:1]>>[O:1]C(=O)C=Cc1ccc(O)c(O)c1'],
    'feruloyl': ['[OX2H1:1]>>[O:1]C(=O)C=Cc1ccc(O)c(OC)c1'],
    'galloyl': ['[OX2H1:1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1'],
    'sulfate': ['[OX2H1:1]>>[O:1]S(=O)(=O)O'],
    'prenyl': ['[OX2H1:1]>>[O:1]CC=C(C)C', '[cH1:1]>>[c:1]CC=C(C)C'],
    'hydrogenation': ['[C:1]=[C:2]>>[C:1][C:2]'],
}
_REACTIONS = {}


def _quiet():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')


def mol_key(mol):
    """Metric key of a molecule (stereo stripped, tautomer canonical); None when it will not parse."""
    from rdkit import Chem
    from .metric import smiles_to_inchikey14
    if mol is None:
        return None
    try:
        m = Chem.Mol(mol)
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        Chem.SanitizeMol(m)
        return smiles_to_inchikey14(Chem.MolToSmiles(m))
    except Exception:
        return None


def product_smiles(mol):
    """Sanitized SMILES of an edit product, atom maps cleared; None when it will not sanitize."""
    from rdkit import Chem
    try:
        m = Chem.Mol(mol)
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def reactions(name):
    from rdkit.Chem import AllChem
    if name not in _REACTIONS:
        _REACTIONS[name] = [AllChem.ReactionFromSmarts(s) for s in ADD[name]]
    return _REACTIONS[name]


def add_products(mol, name, limit=500, smiles=False):
    """Distinct metric keys of every single application of an ADD template to ``mol``
    (with ``smiles``: a dict key -> one product SMILES)."""
    from rdkit import Chem
    keys = {} if smiles else set()
    for rxn in reactions(name):
        for products in rxn.RunReactants((mol,), maxProducts=limit):
            p = Chem.Mol(products[0])
            try:
                Chem.SanitizeMol(p)
            except Exception:
                continue
            k = mol_key(p)
            if k and smiles:
                keys.setdefault(k, product_smiles(p))
            elif k:
                keys.add(k)
    return keys


def _radical_mass(mol, atoms):
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    total = 0.
    for i in atoms:
        a = mol.GetAtomWithIdx(i)
        total += pt.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H
    return total


def remove_products(mol, delta, tol=0.003, smiles=False):
    """Distinct metric keys after cutting one acyclic single bond and dropping a side whose
    radical mass is ``delta + H`` (the lighter structure gets an H at the cut). With ``smiles``:
    a dict key -> one product SMILES."""
    from rdkit import Chem
    keys = {} if smiles else set()
    n = mol.GetNumAtoms(); target = delta + H
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        side = _side(mol, j, i)
        for drop, keep_atom in ((side, i), (set(range(n)) - side, j)):
            if not drop or len(drop) == n or abs(_radical_mass(mol, drop) - target) > tol:
                continue
            rw = Chem.RWMol(mol)
            kept = rw.GetAtomWithIdx(keep_atom)
            if kept.GetNoImplicit() or kept.GetIsAromatic():
                kept.SetNumExplicitHs(kept.GetNumExplicitHs() + 1)
            for idx in sorted(drop, reverse=True):
                rw.RemoveAtom(idx)
            k = mol_key(rw.GetMol())
            if k and smiles:
                keys.setdefault(k, product_smiles(rw.GetMol()))
            elif k:
                keys.add(k)
    return keys


def _side(mol, start, blocked):
    """Atoms reachable from ``start`` without crossing to ``blocked`` (one side of a bond)."""
    seen, stack = {start}, [start]
    while stack:
        a = stack.pop()
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            b = nb.GetIdx()
            if b == blocked and a == start or b in seen:
                continue
            seen.add(b); stack.append(b)
    return seen


def plain(smiles):
    """A molecule without stereo and with implicit hydrogens, so edits can add a bond anywhere."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=False)) if mol is not None else None


def edit_keys(seed_mol, name, direction, smiles=False):
    """Keys one ``name`` step makes from the seed: 'add' (target heavier) or 'remove' (lighter)."""
    if direction == 'add':
        return add_products(seed_mol, name, smiles=smiles)
    if name == 'hydrogenation':
        return {} if smiles else set()  # dehydrogenation has no single-cut form
    return remove_products(seed_mol, DELTAS[name], smiles=smiles)


def expected_rr(k, offset=0):
    """Mean reciprocal rank when the answer is one of k keys in uniform order from slot 1 + offset."""
    return float(np.mean([1. / (j + offset) for j in range(1, k + 1)])) if k else 0.


# --------------------------------------------------------------------------- spectra

def clean_peaks(mzs, ints, precursor, top=60):
    mz = np.asarray(mzs, float); it = np.asarray(ints, float)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz < float(precursor) - 0.5)
    mz, it = mz[ok], it[ok]
    if len(mz) > top:
        keep = np.argsort(-it, kind='stable')[:top]; mz, it = mz[keep], it[keep]
    w = np.sqrt(it); norm = np.linalg.norm(w)
    return mz, (w / norm if norm > 0 else w)


def modified_cosine(a, b, tol=0.02):
    """Greedy modified cosine: peaks match directly or shifted by the precursor difference.

    ``a`` and ``b`` are (mz, weights, precursor) with unit-norm weights."""
    (m1, w1, p1), (m2, w2, p2) = a, b
    if not len(m1) or not len(m2):
        return 0.
    diff = m1[:, None] - m2[None, :]
    hit = (np.abs(diff) <= tol) | (np.abs(diff - (p1 - p2)) <= tol)
    ia, ib = np.nonzero(hit)
    if not len(ia):
        return 0.
    score = w1[ia] * w2[ib]
    used_a, used_b, total = set(), set(), 0.
    for t in np.argsort(-score, kind='stable'):
        x, y = int(ia[t]), int(ib[t])
        if x in used_a or y in used_b:
            continue
        used_a.add(x); used_b.add(y); total += float(score[t])
    return min(total, 1.)


def best_cosine(spectra_a, spectra_b, tol):
    """Best modified cosine over spectrum pairs of the same ionization mode."""
    best = 0.
    for mode_a, sa in spectra_a:
        for mode_b, sb in spectra_b:
            if mode_a == mode_b:
                best = max(best, modified_cosine(sa, sb, tol))
    return best


# --------------------------------------------------------------------------- the cohort

def load_cohort(train_path, library=ENVEDA, shifts=None):
    """One row per structure of ``library``: key, SMILES, exact mass, observed neutral mass, spectra."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from .analog import neutral_mass
    from .ranker_prod import ADDUCT_SHIFTS
    shifts = shifts or ADDUCT_SHIFTS
    cols = ['inchikey14', 'normalized_smiles', 'ingest_lib', 'precursor_mz', 'adduct', 'ionization_mode',
            'ms2_mzs', 'ms2_normalized_intensities']
    spec = pd.read_parquet(train_path, columns=cols, filters=[('ingest_lib', '==', library)])
    other = pd.read_parquet(train_path, columns=['inchikey14', 'ingest_lib'])
    other_keys = set(other.loc[other.ingest_lib.ne(library) & other.inchikey14.isin(set(spec.inchikey14)), 'inchikey14'])
    del other
    rows = []
    for key, g in spec.groupby('inchikey14', sort=True):
        mol = plain(g.normalized_smiles.iloc[0])
        if mol is None:
            continue
        observed = [neutral_mass(m, a, shifts) for m, a in zip(g.precursor_mz, g.adduct)]
        observed = [x for x in observed if np.isfinite(x)]
        spectra = [(str(mode), clean_peaks(mz, it, p) + (float(p),))
                   for mz, it, p, mode in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.ionization_mode)]
        rows.append(dict(key=str(key), smiles=str(g.normalized_smiles.iloc[0]), mol=mol, exact_mass=ExactMolWt(mol),
                         observed_mass=float(np.median(observed)) if observed else np.nan, spectra=spectra,
                         n_spectra=len(g), other_library_spectra=str(key) in other_keys))
    cohort = pd.DataFrame(rows)
    cohort['metric_key'] = [mol_key(m) for m in cohort.mol]
    cohort['proxy'] = np.where(cohort.other_library_spectra, 'C1_other_library', 'C2C3_enveda_only')
    return cohort


def delta_hits(masses, tol_da, deltas=DELTAS):
    """Ordered index pairs (seed, target, delta, direction) whose mass difference is one delta."""
    order = np.argsort(masses); m = np.asarray(masses)[order]; out = []
    for name, d in deltas.items():
        for a in range(len(m)):
            lo, hi = np.searchsorted(m, m[a] + d - tol_da), np.searchsorted(m, m[a] + d + tol_da, side='right')
            for b in range(lo, hi):
                light, heavy = int(order[a]), int(order[b])
                if light == heavy:
                    continue
                out.append((light, heavy, name, 'add'))      # seed light -> target heavy
                out.append((heavy, light, name, 'remove'))   # seed heavy -> target light
    return out


def parallel_map(fn, items, workers=1, desc='', context='fork'):
    """``fn`` over ``items`` in order, on ``workers`` processes (capped at the machine's cores), with a progress bar."""
    import multiprocessing as mp
    import os
    from tqdm.auto import tqdm
    items = list(items); workers = max(1, min(int(workers or 1), os.cpu_count() or 1))
    desc = f'{desc} ({workers} workers)'
    if workers == 1:
        return [fn(x) for x in tqdm(items, desc=desc, miniters=10, maxinterval=20)]
    with mp.get_context(context).Pool(workers) as pool:
        return list(tqdm(pool.imap(fn, items, chunksize=1), total=len(items), desc=desc, miniters=10, maxinterval=20))


def _edit_job(job):
    smiles, name, direction = job
    _quiet()
    return edit_keys(plain(smiles), name, direction)


def structure_pairs(cohort, tol_da, workers=1):
    """Every delta-matched ordered pair with the edit's key count and whether it makes the target.

    Each (seed, edit, direction) is enumerated once, since isomeric targets share it; products are
    keyed with tautomer canonicalization, 0.05-0.3 s each for a glycoside, so this runs on ``workers``."""
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    _quiet()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(m) for m in cohort.mol]
    hits = delta_hits(cohort.exact_mass.to_numpy(), tol_da)
    jobs = sorted({(s, name, direction) for s, _, name, direction in hits})
    made = dict(zip(jobs, parallel_map(_edit_job, [(cohort.smiles.iloc[s], name, d) for s, name, d in jobs], workers,
                                       'One-step edits (structures)')))
    rows = []
    for s, t, name, direction in hits:
        keys = made[(s, name, direction)]
        rows.append(dict(seed=cohort.key.iloc[s], target=cohort.key.iloc[t], delta=name, direction=direction, k=len(keys),
                         hit=cohort.metric_key.iloc[t] in keys,
                         tanimoto=DataStructs.TanimotoSimilarity(fps[s], fps[t])))
    return pd.DataFrame(rows, columns=['seed', 'target', 'delta', 'direction', 'k', 'hit', 'tanimoto'])


def spectral_pairs(cohort, pair_ppm, tol):
    """Label-free: pairs whose observed neutral masses differ by a delta, with their best modified cosine."""
    from tqdm.auto import tqdm
    m = cohort.observed_mass.to_numpy(float); ok = np.isfinite(m)
    idx = np.flatnonzero(ok); rows = []
    tol_da = pair_ppm * 1e-6 * float(np.nanmax(m[ok])) if ok.any() else 0.
    hits = [(idx[s], idx[t], name, d) for s, t, name, d in delta_hits(m[ok], tol_da)]
    for s, t, name, direction in tqdm(hits, desc='Spectral pairs (modified cosine)', miniters=10, maxinterval=20):
        if direction != 'add':
            continue  # cosine is symmetric; score each unordered pair once
        heavy = max(m[s], m[t])
        if abs(abs(m[t] - m[s]) - DELTAS[name]) > pair_ppm * 1e-6 * heavy:
            continue
        rows.append(dict(light=cohort.key.iloc[s], heavy=cohort.key.iloc[t], delta=name,
                         cosine=best_cosine(cohort.spectra.iloc[s], cohort.spectra.iloc[t], tol)))
    return pd.DataFrame(rows, columns=['light', 'heavy', 'delta', 'cosine'])


def summarize(cohort, pairs, spectral, cfg):
    """Seedable shares, k and E[RR], spectral recall and precision, and the board scenario."""
    true = pairs[pairs.hit]
    unordered = {frozenset((a, b)) for a, b in zip(true.seed, true.target)}
    related = {frozenset((a, b)) for a, b, tn in zip(pairs.seed, pairs.target, pairs.tanimoto) if tn >= cfg['related_tanimoto']}
    best_k = true.groupby('target', sort=True).k.min()
    per = cohort[['key', 'proxy']].copy()
    per['seedable'] = per.key.isin(best_k.index)
    per['best_k'] = per.key.map(best_k)
    per['rr_slot1'] = [expected_rr(int(k)) if k == k else 0. for k in per.best_k]
    per['rr_slot2'] = [expected_rr(int(k), 1) if k == k else 0. for k in per.best_k]
    seeds_of = true.groupby('target', sort=True).seed.apply(set).to_dict()
    found = {}
    for t in cfg['cosine_thresholds']:
        sp = spectral[spectral.cosine >= t]
        got = {frozenset((a, b)) for a, b in zip(sp.light, sp.heavy)}
        tp = len(got & unordered)
        found[str(t)] = dict(pairs_found=len(got), true_pairs=len(unordered), recall=tp / len(unordered) if unordered else None,
                             precision=tp / len(got) if got else None,
                             related_precision=len(got & (related | unordered)) / len(got) if got else None)
        per[f'seedable_found_{t}'] = [any(frozenset((x, y)) in got for y in seeds_of.get(x, ())) for x in per.key]
    groups = {}
    for name, g in [('all', per)] + list(per.groupby('proxy', sort=True)):
        groups[name] = dict(n=int(len(g)), seedable=float(g.seedable.mean()) if len(g) else None,
                            median_k=float(g.best_k.median()) if g.seedable.any() else None,
                            mean_rr_slot1_given_seedable=float(g.loc[g.seedable, 'rr_slot1'].mean()) if g.seedable.any() else None,
                            mean_rr_slot2_given_seedable=float(g.loc[g.seedable, 'rr_slot2'].mean()) if g.seedable.any() else None,
                            **{f'seedable_found_{t}': float(g[f'seedable_found_{t}'].mean()) if len(g) else None
                               for t in cfg['cosine_thresholds']})
    by_delta = (true.drop_duplicates(['target', 'delta']).delta.value_counts().to_dict())
    t0 = str(cfg['scenario_cosine'])
    share = groups['all'][f'seedable_found_{cfg["scenario_cosine"]}'] or 0.
    rr = groups['all']['mean_rr_slot2_given_seedable'] or 0.
    scenario = {str(s): cfg['hidden_c3_share'] * share * s * rr for s in cfg['partner_solve_rates']}
    return per, dict(groups=groups, spectral=found, true_pairs=len(unordered), related_not_one_step=len(related - unordered),
                     seedable_by_delta=by_delta,
                     scenario=dict(cosine=t0, seedable_found_share=share, rr_slot2=rr, gain_by_partner_solve_rate=scenario))


def run(cfg, paths, out, code):
    """exp_148 end to end."""
    from .class3_bench import finite, locate
    started = time.monotonic(); out = Path(out)
    train_path = locate(paths.WORK, cfg['train_path']) if cfg.get('train_path') else Path(paths.TRAIN_PARQUET)
    cohort = load_cohort(train_path, cfg['library'])
    print(f"Cohort {cfg['library']}: {len(cohort)} structures, {int(cohort.n_spectra.sum())} spectra; "
          f"proxies {cohort.proxy.value_counts().to_dict()}; observed mass for {int(cohort.observed_mass.notna().sum())}", flush=True)
    pairs = structure_pairs(cohort, cfg['structure_tol_da'], cfg.get('workers', 1))
    io.write_frame(out / 'exp148_structure_pairs.parquet', pairs)
    spectral = spectral_pairs(cohort, cfg['pair_ppm'], cfg['fragment_tol_da'])
    io.write_frame(out / 'exp148_spectral_pairs.parquet', spectral)
    per, summary = summarize(cohort, pairs, spectral, cfg)
    io.write_frame(out / 'exp148_per_molecule.parquet', per)
    g = summary['groups']['all']
    print(f"Delta-matched ordered pairs {len(pairs)}, one-step pairs (edit makes the target) {summary['true_pairs']}, "
          f"related (Tanimoto >= {cfg['related_tanimoto']}) but not one template step {summary['related_not_one_step']}", flush=True)
    for name, entry in summary['groups'].items():
        print(f'SEEDABLE {name}: {entry}', flush=True)
    print('Seedable targets by edit:', summary['seedable_by_delta'], flush=True)
    for t, entry in summary['spectral'].items():
        print(f'SPECTRAL cosine >= {t}: {entry}', flush=True)
    print('SCENARIO (board gain if the hidden set is this related):', summary['scenario'], flush=True)
    share = g['seedable'] or 0.
    verdict = 'FAMILIES_COMMON' if share >= cfg['common_bar'] else ('FAMILIES_SOME' if share >= cfg['some_bar'] else 'FAMILIES_RARE')
    return finite(dict(verdict=verdict, revision=REVISION, library=cfg['library'], structures=len(cohort), **summary,
                       seconds=time.monotonic() - started,
                       validation='Structure relations among enveda-np-examples; the hidden set is read only by a board run.'))
