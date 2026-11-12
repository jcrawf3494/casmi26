"""Model-free class 3 proposers: exp_101 edit baseline and exp_102 derivative proposer (Author: J).

Both start from the judge's relatives (allowed pool structures only, so an absent-cohort answer
is never a seed). exp_101 applies the exp_020 v2 one-edit operator unchanged
(``parallel_avenues.mass_filtered_edits``) to those seeds so the comparison isolates the proposer.
exp_102 applies natural-product derivative reactions at every matching site, to depth 2, keeping
only combinations whose summed mass shift matches the query-minus-seed mass difference.
"""
from __future__ import annotations
from itertools import combinations_with_replacement
import time
import numpy as np
import pandas as pd
from . import formula_model as fm

# name, reaction SMARTS (applied at every site), formula change ('+' adds, '-' removes)
TRANSFORMS = [
    ('glc', '[OX2H1:1]>>[O:1]C1OC(CO)C(O)C(O)C1O', '+C6H10O5'),
    ('pent', '[OX2H1:1]>>[O:1]C1OCC(O)C(O)C1O', '+C5H8O4'),
    ('dhex', '[OX2H1:1]>>[O:1]C1OC(C)C(O)C(O)C1O', '+C6H10O4'),
    ('glcA', '[OX2H1:1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O', '+C6H8O6'),
    ('o_me', '[OX2H1:1]>>[O:1]C', '+CH2'),
    ('n_me', '[NX3;H1,H2;!$(NC=O):1]>>[N:1]C', '+CH2'),
    ('ar_oh', '[cH:1]>>[c:1]O', '+O'),
    ('al_oh', '[CX4;H1,H2;!$(C[OX2]):1]>>[C:1]O', '+O'),
    ('ac', '[OX2H1:1]>>[O:1]C(C)=O', '+C2H2O'),
    ('prenyl', '[cH:1]>>[c:1]CC=C(C)C', '+C5H8'),
    ('o_prenyl', '[OX2H1:1]>>[O:1]CC=C(C)C', '+C5H8'),
    ('sulf', '[OX2H1:1]>>[O:1]S(=O)(=O)O', '+SO3'),
    ('malonyl', '[OX2H1:1]>>[O:1]C(=O)CC(=O)O', '+C3H2O3'),
    ('reduce_cc', '[C:1]=[C:2]>>[C:1]-[C:2]', '+H2'),
    ('reduce_co', '[CX3:1]=[OX1:2]>>[C:1]-[O:2]', '+H2'),
    ('dehydro', '[CX4;!H0:1]-[CX4;!H0:2]>>[C:1]=[C:2]', '-H2'),
    ('de_glc', '[O:1]C1OC(CO)C(O)C(O)C1O>>[O:1]', '-C6H10O5'),
    ('de_pent', '[O:1]C1OCC(O)C(O)C1O>>[O:1]', '-C5H8O4'),
    ('de_dhex', '[O:1]C1OC([CH3])C(O)C(O)C1O>>[O:1]', '-C6H10O4'),
    ('de_glcA', '[O:1]C1OC(C(=O)[OH])C(O)C(O)C1O>>[O:1]', '-C6H8O6'),
    ('o_deme', '[O:1][CH3]>>[O:1]', '-CH2'),
    ('n_deme', '[N:1][CH3]>>[N:1]', '-CH2'),
    ('de_oh', '[#6:1][OX2H1]>>[#6:1]', '-O'),
    ('de_ac', '[O:1]C(=O)[CH3]>>[O:1]', '-C2H2O'),
    ('de_sulf', '[O:1]S(=O)(=O)[OH]>>[O:1]', '-SO3'),
]


def shift(change):
    counts = fm.parse_formula(change[1:])
    return (1 if change[0] == '+' else -1) * float(counts @ fm.MASS)


SHIFTS = {name: shift(change) for name, _, change in TRANSFORMS}


def plans(delta, tolerance, depth):
    """Every multiset of <=depth transforms whose total shift matches delta (truth-free)."""
    names = sorted(SHIFTS)
    found = []
    for k in range(1, depth + 1):
        for combo in combinations_with_replacement(names, k):
            if abs(sum(SHIFTS[n] for n in combo) - delta) <= tolerance:
                found.append(combo)
    return found


def apply(smiles_set, name, reactions, max_products):
    from rdkit import Chem, rdBase
    out = set()
    for smiles in smiles_set:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        with rdBase.BlockLogs():
            products = reactions[name].RunReactants((mol,), maxProducts=max_products)
        for (p,) in products:
            try:
                Chem.SanitizeMol(p)
                if len(Chem.GetMolFrags(p)) == 1:
                    out.add(Chem.MolToSmiles(p))
            except Exception:
                continue
            if len(out) >= max_products:
                return out
    return out


def derivatives(seed, target_mass, cfg):
    """All positional variants of every matching plan, mass-checked, from one seed."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolDescriptors
    reactions = derivatives.cache = getattr(derivatives, 'cache', None) or {
        n: AllChem.ReactionFromSmarts(s) for n, s, _ in TRANSFORMS}
    mol = Chem.MolFromSmiles(seed)
    if mol is None:
        return {}
    seed_mass = rdMolDescriptors.CalcExactMolWt(mol); tol = target_mass * cfg['ppm'] * 1e-6
    results = {}
    for plan in plans(target_mass - seed_mass, tol, cfg['depth']):
        current = {Chem.MolToSmiles(mol)}
        for name in plan:
            current = apply(current, name, reactions, cfg['max_products'])
            if not current:
                break
        for s in current:
            m = Chem.MolFromSmiles(s)
            if m is not None and abs(rdMolDescriptors.CalcExactMolWt(m) - target_mass) <= tol:
                results.setdefault(s, '+'.join(plan))
    return results


def _relative_seeds(judge, mid, count):
    return judge.relatives(mid, limit=count).smiles.tolist()


def edit_baseline(cfg, paths, out):
    from tqdm.auto import tqdm
    from .class3_bench import Bench, upstream
    from .class3_judge import Judge
    from .class3_eval import stage_report
    from .parallel_avenues import mass_filtered_edits
    bench = Bench(upstream(cfg, paths, 'benchmark')); judge = Judge(upstream(cfg, paths, 'judge'))
    rows = []; started = time.monotonic()
    for mid, mass in tqdm(list(bench.mass.items()), desc='exp_020 v2 edits from judge relatives', miniters=5, maxinterval=20):
        edits = mass_filtered_edits(_relative_seeds(judge, mid, cfg['seeds']), mass, cfg['ppm'], cfg['limit'])
        rows += [dict(molecule_id=mid, smiles=s, proposer='edit020', proposer_rank=i + 1, proposer_score=-float(i)) for i, (_, s) in enumerate(edits)]
    seconds = time.monotonic() - started
    proposals = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'proposer', 'proposer_rank', 'proposer_score'])
    proposals = proposals[~proposals.smiles.isna()]
    info = dict(edit020=dict(kind='edit', deployable=True, uses_labels=False, seconds=seconds, molecules=len(bench.mass)))
    return stage_report(cfg, paths, out, 'edits', proposals, info)


def derivative_proposer(cfg, paths, out):
    from tqdm.auto import tqdm
    from .class3_bench import Bench, upstream
    from .class3_judge import Judge
    from .class3_eval import stage_report
    bench = Bench(upstream(cfg, paths, 'benchmark')); judge = Judge(upstream(cfg, paths, 'judge'))
    rows = []; started = time.monotonic()
    for mid, mass in tqdm(list(bench.mass.items()), desc='Derivative proposer', miniters=5, maxinterval=20):
        found = {}
        for rank, seed in enumerate(_relative_seeds(judge, mid, cfg['seeds'])):
            for s, plan in derivatives(seed, mass, cfg).items():
                found.setdefault(s, (rank, plan))
        if not found:
            continue
        smiles = sorted(found)
        score = judge.score(mid, smiles)
        order = np.argsort(-np.nan_to_num(score, nan=-1e9), kind='stable')[:cfg['limit']]
        rows += [dict(molecule_id=mid, smiles=smiles[j], proposer='derivative', proposer_rank=i + 1,
            proposer_score=float(score[j]), plan=found[smiles[j]][1], seed_rank=found[smiles[j]][0]) for i, j in enumerate(order)]
    seconds = time.monotonic() - started
    proposals = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'proposer', 'proposer_rank', 'proposer_score', 'plan', 'seed_rank'])
    info = dict(derivative=dict(kind='derivative', deployable=True, uses_labels=False, seconds=seconds, molecules=len(bench.mass)))
    return stage_report(cfg, paths, out, 'derivatives', proposals, info)
