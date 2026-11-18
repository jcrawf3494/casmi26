"""exp_121 (idea_188): a mined edit library as a class 3 proposer (Author: J).

exp_101 edits the judge's relatives with a fixed operator set. Here the edits are learned from the
database itself: every acyclic single bond of every allowed pool structure is cut once, giving a
(context, attachment atom, substituent) record. Structures that share a context differ by exactly
one substituent swap, so each pair of substituents seen on the same context is one real
transformation (``env, sub_a -> sub_b``). Hydrogen is a substituent too: when the context capped
with H is itself a pool structure, ``H -> sub`` (glycosylation, methylation, hydroxylation,
prenylation, ...) and its reverse are recorded. Support = number of distinct contexts.

Proposals apply one transformation, or two from the most frequent ones, to the judge's relatives,
keep products within ``ppm`` of the query neutral mass, and rank by support and relative rank. The
shared judge then scores them (class3_eval.stage_report), exactly as for exp_101-105.

Mining reads allowed pool structures only (benchmark structures and blocked rows removed), so no
benchmark answer can enter the library. The same library also writes ``virtual structures`` (random
one- and two-step products of random pool seeds) as extra training data for exp_123.
"""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
H_SUB = '[*:1][H]'
CUT_SMARTS = '[!#0;!#1]-;!@[!#0;!#1]'
LIBRARY_COLUMNS = ['env', 'sub_a', 'sub_b', 'support', 'delta']


def _rdkit():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    return Chem


def prepare(smiles):
    """Stereo-free RDKit molecule, or None."""
    Chem = _rdkit()
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return mol


def canonical(smiles):
    mol = prepare(smiles)
    return None if mol is None else _rdkit().MolToSmiles(mol)


def env_of(atom):
    return atom.GetSymbol().lower() if atom.GetIsAromatic() else atom.GetSymbol()


def _label(piece):
    """Turn the isotope-labelled dummy of FragmentOnBonds into map number 1; return its neighbour."""
    neighbour = None
    for atom in piece.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetIsotope(0); atom.SetAtomMapNum(1)
            neighbour = atom.GetNeighbors()[0]
    return neighbour


def cuts(mol, max_sub_atoms, min_context_atoms):
    """(context, env, sub) per acyclic single bond, in both orientations that respect the size limits.

    Either side can be the substituent: a sugar on a small aglycone is larger than the aglycone.
    """
    Chem = _rdkit()
    pattern = cuts.pattern = getattr(cuts, 'pattern', None) or Chem.MolFromSmarts(CUT_SMARTS)
    out, seen = [], set()
    for a, b in mol.GetSubstructMatches(pattern):
        bond = mol.GetBondBetweenAtoms(a, b).GetIdx()
        if bond in seen:
            continue
        seen.add(bond)
        frag = Chem.FragmentOnBonds(mol, [bond], addDummies=True, dummyLabels=[(1, 1)])
        pieces = Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False)
        if len(pieces) != 2:
            continue
        sizes = [p.GetNumHeavyAtoms() for p in pieces]
        envs = [_label(p) for p in pieces]
        text = [Chem.MolToSmiles(p) for p in pieces]
        for s, c in ((0, 1), (1, 0)):
            if sizes[s] > max_sub_atoms or sizes[c] < min_context_atoms:
                continue
            out.append((text[c], env_of(envs[c]), text[s]))
    return out


def h_sites(mol):
    """(context, env, H) for every heavy atom that carries a hydrogen."""
    Chem = _rdkit()
    out = set()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1 or atom.GetTotalNumHs() < 1:
            continue
        rw = Chem.RWMol(mol); i = atom.GetIdx()
        d = rw.AddAtom(Chem.Atom(0)); rw.GetAtomWithIdx(d).SetAtomMapNum(1)
        rw.AddBond(i, d, Chem.BondType.SINGLE)
        target = rw.GetAtomWithIdx(i)
        if target.GetNumExplicitHs():
            target.SetNumExplicitHs(target.GetNumExplicitHs() - 1)
        try:
            Chem.SanitizeMol(rw)
        except Exception:
            continue
        out.add((Chem.MolToSmiles(rw), env_of(atom), H_SUB))
    return sorted(out)


def cap(context):
    """Context with its attachment point capped by hydrogen, as canonical SMILES."""
    return join(context, H_SUB)


def join(context, sub):
    """Attach a substituent to a context at map number 1; canonical, stereo-free SMILES or None."""
    Chem = _rdkit()
    try:
        if sub == H_SUB:
            rw = Chem.RWMol(Chem.MolFromSmiles(context))
            for atom in rw.GetAtoms():
                if atom.GetAtomMapNum() == 1:
                    atom.SetAtomicNum(1); atom.SetAtomMapNum(0)
            mol = Chem.RemoveHs(rw.GetMol())
        else:
            mol = Chem.molzip(Chem.MolFromSmiles(context), Chem.MolFromSmiles(sub))
        Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def sub_mass(sub):
    from rdkit.Chem import rdMolDescriptors
    if sub == H_SUB:
        return 1.00782503207
    return float(rdMolDescriptors.CalcExactMolWt(_rdkit().MolFromSmiles(sub)))


def _mine_chunk(args):
    smiles, max_sub_atoms, min_context_atoms = args
    records = []
    for i, s in smiles:
        mol = prepare(s)
        if mol is None or mol.GetNumHeavyAtoms() > 120:
            continue
        records += [(i, c, e, x) for c, e, x in cuts(mol, max_sub_atoms, min_context_atoms)]
    return records


# The built Library, set before workers fork so it is shared instead of pickled with every job.
_SHARED = {}


def _map(function, jobs, workers, desc):
    from tqdm.auto import tqdm
    if workers <= 1:
        return [function(j) for j in tqdm(jobs, desc=desc, miniters=5, maxinterval=20)]
    import multiprocessing as mp
    with mp.get_context('fork').Pool(workers) as pool:
        return list(tqdm(pool.imap(function, jobs), total=len(jobs), desc=desc, miniters=5, maxinterval=20))


def mine(smiles, cfg):
    """Library of (env, sub_a, sub_b, support, delta) from a list of structures."""
    smiles = [canonical(s) for s in smiles]
    smiles = [s for s in smiles if s]
    known = set(smiles)
    chunk = cfg['chunk']
    jobs = [([(i, s) for i, s in enumerate(smiles[k:k + chunk], k)], cfg['max_sub_atoms'], cfg['min_context_atoms'])
            for k in range(0, len(smiles), chunk)]
    records = [r for part in _map(_mine_chunk, jobs, cfg['workers'], 'Mine single cuts') for r in part]
    table = pd.DataFrame(records, columns=['molecule', 'context', 'env', 'sub']).drop_duplicates(['context', 'env', 'sub'])
    env_of_context = table.drop_duplicates('context').set_index('context').env
    hydro = pd.DataFrame([dict(molecule=-1, context=c, env=e, sub=H_SUB) for c, e in env_of_context.items()
                          if (p := cap(c)) and p in known], columns=table.columns)
    contexts = env_of_context.index
    if len(hydro):
        table = pd.concat([table, hydro], ignore_index=True)
    sizes = table.groupby('context').sub.transform('size')
    shared = table[sizes.ge(2)]
    shared = shared.groupby('context', group_keys=False).head(cfg['max_subs_per_context'])
    pairs = shared.merge(shared, on=['context', 'env'], suffixes=('_a', '_b'))
    pairs = pairs[pairs.sub_a.ne(pairs.sub_b)]
    lib = pairs.groupby(['env', 'sub_a', 'sub_b'], sort=True).context.nunique().rename('support').reset_index()
    lib = lib[lib.support.ge(cfg['min_support'])].reset_index(drop=True)
    masses = {s: sub_mass(s) for s in pd.unique(pd.concat([lib.sub_a, lib.sub_b]))}
    lib['delta'] = lib.sub_b.map(masses) - lib.sub_a.map(masses)
    lib = lib.sort_values(['support', 'env', 'sub_a', 'sub_b'], ascending=[False, True, True, True], kind='stable').reset_index(drop=True)
    stats = dict(structures=len(smiles), cut_records=len(records), contexts=int(len(contexts)), shared_contexts=int(shared.context.nunique()),
                 hydrogen_records=int(len(hydro)), transformations=len(lib))
    return lib[LIBRARY_COLUMNS], stats


class Library:
    """Lookup by (env, sub_a) and by mass shift."""

    def __init__(self, lib, two_step_top):
        self.lib = lib.reset_index(drop=True)
        self.by_site = {}
        for (env, a), g in self.lib.groupby(['env', 'sub_a'], sort=False):
            g = g.sort_values('delta', kind='stable')
            self.by_site[(env, a)] = (g.delta.to_numpy(), g.sub_b.to_numpy(), g.support.to_numpy())
        self.deltas = np.sort(self.lib.delta.to_numpy())
        top = self.lib.head(two_step_top)
        self.top = {}
        for (env, a), g in top.groupby(['env', 'sub_a'], sort=False):
            self.top[(env, a)] = list(zip(g.delta, g.sub_b, g.support))

    def matching(self, env, sub_a, delta, tol):
        found = self.by_site.get((env, sub_a))
        if found is None:
            return []
        d, b, s = found
        lo, hi = np.searchsorted(d, delta - tol), np.searchsorted(d, delta + tol, 'right')
        return list(zip(d[lo:hi], b[lo:hi], s[lo:hi]))

    def any_delta(self, delta, tol):
        lo = np.searchsorted(self.deltas, delta - tol)
        return lo < len(self.deltas) and self.deltas[lo] <= delta + tol


def sites(mol, cfg):
    return cuts(mol, cfg['max_sub_atoms'], cfg['min_context_atoms']) + h_sites(mol)


def products(seed, target_mass, library, cfg, two_step=True):
    """{smiles: (score, plan)} for one seed: one step, plus two steps from frequent edits."""
    from rdkit.Chem import rdMolDescriptors
    mol = prepare(seed)
    if mol is None:
        return {}
    seed_mass = rdMolDescriptors.CalcExactMolWt(mol); tol = target_mass * cfg['ppm'] * 1e-6
    need = target_mass - seed_mass; found = {}

    def keep(smiles, score, plan):
        m = prepare(smiles)
        if m is not None and abs(rdMolDescriptors.CalcExactMolWt(m) - target_mass) <= tol:
            if smiles not in found or score > found[smiles][0]:
                found[smiles] = (score, plan)
    here = sites(mol, cfg)
    for context, env, sub in here:
        for d, b, s in library.matching(env, sub, need, tol):
            p = join(context, b)
            if p:
                keep(p, float(np.log(s)), f'{env}:{sub}>{b}')
    if two_step and cfg['two_step_top']:
        for context, env, sub in here:
            for d1, b1, s1 in library.top.get((env, sub), []):
                if not library.any_delta(need - d1, tol):
                    continue
                middle = join(context, b1)
                mid = prepare(middle) if middle else None
                if mid is None:
                    continue
                for c2, e2, x2 in sites(mid, cfg):
                    for d2, b2, s2 in library.matching(e2, x2, need - d1, tol):
                        p = join(c2, b2)
                        if p:
                            keep(p, float(np.log(s1) + np.log(s2)) - cfg['two_step_penalty'], f'{env}:{sub}>{b1} | {e2}:{x2}>{b2}')
                if len(found) >= cfg['max_products_per_seed']:
                    break
    return found


def propose(seeds, target_mass, library, cfg):
    """Ranked proposals for one molecule from its judge relatives (best relative first)."""
    pooled = {}
    for rank, seed in enumerate(seeds):
        for smiles, (score, plan) in products(seed, target_mass, library, cfg, two_step=rank < cfg['two_step_seeds']).items():
            value = score - cfg['seed_rank_weight'] * rank
            if smiles not in pooled or value > pooled[smiles][0]:
                pooled[smiles] = (value, plan, rank)
    order = sorted(pooled.items(), key=lambda kv: (-kv[1][0], kv[0]))[:cfg['limit']]
    return [dict(smiles=s, proposer_score=v, plan=p, seed_rank=r) for s, (v, p, r) in order]


def _virtual_chunk(args):
    """Products of one chunk of seeds as (key, smiles, mass, formula), in seed order (metric keys computed here, in the worker)."""
    from . import sprint_data as sd
    seeds, cfg, seed = args
    rng = np.random.default_rng(seed); by_key = _SHARED['library'].by_site; out = []
    for s in seeds:
        current = prepare(s)
        for _ in range(1 + int(rng.random() < cfg['virtual_two_step_rate'])):
            if current is None:
                break
            options = [(c, e, x) for c, e, x in sites(current, cfg) if (e, x) in by_key]
            if not options:
                break
            c, e, x = options[int(rng.integers(len(options)))]
            _, b, sup = by_key[(e, x)]
            made = join(c, b[int(rng.choice(len(b), p=sup / sup.sum()))])
            if not made:
                break
            try:
                key, smi, mass, formula, _, _ = sd.chemistry(made)
            except (ValueError, TypeError):
                break
            if len(smi) <= cfg['virtual_max_smiles_chars']:
                out.append((key, smi, mass, formula))
            current = prepare(made)
    return out


def virtual_structures(pool_smiles, lib, cfg, known_keys):
    """Random one/two-step products of random allowed pool seeds, deduped, never a pool structure.

    Seeds are drawn at random, so the first ``virtual_structures`` new keys in seed order are an
    unbiased sample of what the library makes."""
    columns = ['key', 'smiles', 'formula', 'mass']
    if not cfg['virtual_structures']:
        return pd.DataFrame(columns=columns), dict(requested=0)
    rng = np.random.default_rng(cfg['seed'])
    attempts = int(cfg['virtual_structures'] * cfg['virtual_oversample'])
    seeds = [pool_smiles[i] for i in rng.integers(len(pool_smiles), size=attempts)]
    chunk = cfg['chunk']
    _SHARED['library'] = lib if isinstance(lib, Library) else Library(lib, cfg['two_step_top'])
    jobs = [(seeds[k:k + chunk], cfg, cfg['seed'] + k) for k in range(0, len(seeds), chunk)]
    rows, seen, made = [], set(known_keys), 0
    for part in _map(_virtual_chunk, jobs, cfg['workers'], 'Virtual structures'):
        for key, smi, mass, formula in part:
            made += 1
            if key not in seen and len(rows) < cfg['virtual_structures']:
                seen.add(key); rows.append(dict(key=key, smiles=smi, formula=formula, mass=mass))
    return pd.DataFrame(rows, columns=columns), dict(requested=cfg['virtual_structures'], attempts=attempts,
                                                     products=made, written=len(rows))


def _propose_chunk(args):
    items, cfg = args
    library = _SHARED['library']; rows = []
    for mid, mass, seeds in items:
        started = time.monotonic()
        for i, p in enumerate(propose(seeds, mass, library, cfg)):
            rows.append(dict(molecule_id=mid, proposer='mined_edit', proposer_rank=i + 1, **p))
        rows.append(dict(molecule_id=mid, proposer='__timing__', proposer_rank=0, smiles=None,
                         proposer_score=time.monotonic() - started, plan='', seed_rank=-1))
    return rows


def run(cfg, paths, out):
    """Mine on allowed pool structures, propose for every benchmark molecule, judge-evaluate."""
    from .class3_bench import Bench, require_stages, BENCH_FILES, JUDGE_FILES
    from .class3_judge import Judge
    from .class3_eval import stage_report
    started = time.monotonic(); out = Path(out); t = cfg['exp_id'].replace('_', '')
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES + ('relatives.parquet',)})
    bench = Bench(runs['benchmark']); judge = Judge(runs['judge'])
    frame = bench.pool.frame
    allowed = ~bench.blocked & ~frame.key.isin(list(bench.benchmark_keys)).to_numpy()
    allowed &= frame.smiles.str.len().le(cfg['max_mining_smiles_chars']).to_numpy()
    candidates = np.flatnonzero(allowed)
    rng = np.random.default_rng(cfg['seed'])
    if cfg['mining_molecules'] and len(candidates) > cfg['mining_molecules']:
        candidates = np.sort(rng.choice(candidates, cfg['mining_molecules'], replace=False))
    mining_smiles = frame.smiles.to_numpy()[candidates].tolist()
    bench.assert_disjoint(frame.key.to_numpy()[candidates], 'mining structures')
    lib, stats = mine(mining_smiles, cfg)
    io.write_frame(out / f'{t}_edit_library.parquet', lib)
    print(f"Library: {stats['transformations']:,} transformations with support >= {cfg['min_support']} from "
          f"{stats['structures']:,} structures ({stats['shared_contexts']:,} shared contexts, {stats['hydrogen_records']:,} H-parent records)", flush=True)
    print(lib.head(cfg['print_top']).to_string(index=False), flush=True)
    items = [(mid, float(mass), judge.relatives(mid, limit=cfg['seeds']).smiles.tolist()) for mid, mass in bench.mass.items()]
    library = _SHARED['library'] = Library(lib, cfg['two_step_top'])
    jobs = [(items[k:k + cfg['propose_chunk']], cfg) for k in range(0, len(items), cfg['propose_chunk'])]
    rows = [r for part in _map(_propose_chunk, jobs, cfg['workers'], 'Mined-edit proposals') for r in part]
    table = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'proposer', 'proposer_rank', 'proposer_score', 'plan', 'seed_rank'])
    timing = table[table.proposer.eq('__timing__')]; proposals = table[table.proposer.ne('__timing__')].reset_index(drop=True)
    seconds = float(timing.proposer_score.sum())
    info = dict(mined_edit=dict(kind='edit', deployable=True, uses_labels=False, seconds=seconds, molecules=len(items),
                                library_transformations=len(lib)))
    virtual, vstats = virtual_structures(frame.smiles.to_numpy()[np.flatnonzero(allowed)].tolist(), library, cfg, set(bench.pool.keys))
    io.write_frame(out / f'{t}_virtual_structures.parquet', virtual)
    print(f"Virtual structures for exp_123: {vstats}", flush=True)
    metrics = stage_report(cfg, paths, out, 'mined_edits', proposals, info,
                           dict(library=stats, virtual=vstats, library_file=f'{t}_edit_library.parquet',
                                virtual_file=f'{t}_virtual_structures.parquet', seconds_total=time.monotonic() - started))
    print_comparison(cfg, paths, out)
    return metrics


def print_comparison(cfg, paths, out):
    """Mined edits next to exp_101's edit020 (if its stage exists), from the two evaluation files."""
    from .class3_bench import upstream
    rows = []
    sources = [('mined_edit', Path(out))]
    try:
        sources.append(('edit020', upstream(cfg, paths, 'edits')))
    except FileNotFoundError:
        pass
    for name, folder in sources:
        path = folder / 'evaluation.json'
        if not path.exists():
            continue
        r = io.read_json(path).get(name)
        if not r:
            continue
        rec = r['recall'].get(name, {})
        paired = r['paired_vs_baseline']; merged = r['report_merged']
        rows.append(dict(proposer=name, absent_any=rec.get('absent', {}).get('any'), absent_at25=rec.get('absent', {}).get('at25'),
                         present_any=rec.get('present', {}).get('any'), delta=paired.get('delta'), ci95=paired.get('ci95'),
                         c3_mrr=merged.get('novelty_proxy', {}).get('C3', {}).get('mrr25'),
                         c2_mrr=merged.get('novelty_proxy', {}).get('C2', {}).get('mrr25'),
                         rank1_lost=r['damage']['baseline_rank1_lost'], s_per_molecule=r['runtime'].get('seconds_per_molecule')))
    if rows:
        print('Exact-answer recall (all roles) and report MRR@25 after the calibrated merge:', flush=True)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
