"""exp_044: bounded independent 2-switch implementation and matched-budget searches.

Bond-unit switches include explicit H bonds. Formula, connectivity, valence and
metric identity are checked after every proposed move. Budget censoring is data.
"""
from __future__ import annotations
from itertools import combinations
import time
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from . import fp_ranker as fr, next72 as n72, parallel_avenues as pa
from .metric import smiles_to_inchikey14


def molecule_rng(smiles, seed):
    """Per-molecule RNG: reproducible across runs and machines, independent of call order.

    The SMILES goes into the seed sequence as its own code points, not as a checksum of them
    (rules.md §0.9). `SeedSequence` already mixes a variable-length entropy list, which is the
    job a crc32 was doing here, and two different SMILES give two different sequences because
    the strings themselves differ.
    """
    return np.random.default_rng([int(seed), len(str(smiles))]
                                 + [ord(ch) for ch in str(smiles)])


def switches(smiles, max_attempts, max_unique, max_seconds, include_h=True, seed=None):
    """Formula- and valence-preserving 2-switches of one structure.

    With `seed`, bond pairs are visited in a seeded random order. Without it they are visited in
    atom-index order, so a truncated expansion is a biased prefix that under-explores bonds on
    high-index atoms; every search caller passes a seed.
    """
    canonical = n72.canonical_smiles(smiles)
    if canonical is None:
        return [], dict(attempts=0, truncated=False, reason='invalid')
    mol = Chem.MolFromSmiles(canonical)
    Chem.RemoveStereochemistry(mol)
    if include_h:
        mol = Chem.AddHs(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    formula = rdMolDescriptors.CalcMolFormula(mol)
    original = smiles_to_inchikey14(smiles)
    seen, out = {original}, []
    start, attempts, stopped = time.perf_counter(), 0, None
    moves = [(pair, added) for pair in combinations(bonds, 2) if len({*pair[0], *pair[1]}) == 4
             for added in (((pair[0][0], pair[1][0]), (pair[0][1], pair[1][1])),
                           ((pair[0][0], pair[1][1]), (pair[0][1], pair[1][0])))]
    if seed is not None:
        moves = [moves[i] for i in molecule_rng(canonical, seed).permutation(len(moves))]
    for ((a, b), (c, d)), added in moves:
        if attempts >= max_attempts or len(out) >= max_unique or time.perf_counter()-start >= max_seconds:
            stopped = 'attempts' if attempts >= max_attempts else 'unique' if len(out) >= max_unique else 'time'
            break
        attempts += 1
        try:
            edit = Chem.RWMol(mol)
            for x, y in ((a, b), (c, d)):
                order = int(edit.GetBondBetweenAtoms(x, y).GetBondTypeAsDouble())
                if order == 1:
                    edit.RemoveBond(x, y)
                else:
                    edit.GetBondBetweenAtoms(x, y).SetBondType(
                        Chem.BondType.SINGLE if order == 2 else Chem.BondType.DOUBLE)
            for x, y in added:
                bond = edit.GetBondBetweenAtoms(x, y)
                if bond is None:
                    edit.AddBond(x, y, Chem.BondType.SINGLE)
                else:
                    order = int(bond.GetBondTypeAsDouble())
                    if order >= 3:
                        raise ValueError('bond order >3')
                    bond.SetBondType(Chem.BondType.DOUBLE if order == 1 else Chem.BondType.TRIPLE)
            candidate = edit.GetMol()
            Chem.SanitizeMol(candidate)
            if len(Chem.GetMolFrags(candidate)) != 1:
                continue
            candidate = Chem.RemoveHs(candidate)
            if rdMolDescriptors.CalcMolFormula(candidate) != formula:
                raise AssertionError('2-switch changed formula')
            smi = n72.canonical_smiles(Chem.MolToSmiles(candidate, isomericSmiles=False))
            key = smiles_to_inchikey14(smi)
            if key and key not in seen:
                seen.add(key)
                out.append(smi)
        except (ValueError, RuntimeError):
            continue
    return out, dict(attempts=attempts, unique=len(out), truncated=stopped is not None,
                     reason=stopped, seconds=time.perf_counter()-start, include_h=include_h)


def score_smiles(smiles, embedding, rcfg):
    if not len(smiles):
        return np.empty(0)
    fps = np.stack(fr.make_fps(smiles, rcfg['fp_bits'], rcfg['fp_radius']))
    # Uncentred raw logits: same within-slate ordering as two_view_scores, but
    # comparable across successive beam expansions. Per-slate centring would be wrong.
    return fps @ ((np.asarray(embedding[0]) + np.asarray(embedding[1])) / 2.)


def neighbours(smiles, operator, cfg):
    """One expansion. Both operators return candidates in a seeded per-molecule order, so a
    budget that takes a prefix takes a random sample, never the atom-index-ordered head."""
    if operator == 'switch':
        return switches(smiles, cfg['switch_attempts'], cfg['switch_unique'],
                        cfg['expansion_seconds'], cfg['include_h'], seed=cfg['seed'])
    started = time.perf_counter()
    values = pa.one_edit_smiles(smiles)
    values = [values[i] for i in molecule_rng(smiles, cfg['seed']).permutation(len(values))]
    return values, dict(attempts=len(values), unique=len(values), truncated=False,
                         seconds=time.perf_counter()-started, reason=None)


def beam(seeds, embedding, mass, operator, cfg, rcfg):
    """No truth argument. Mass/adduct and current scorer alone drive proposals.

    Formula-preserving search uses each seed's own formula. Legacy edits can
    traverse off-mass intermediates and are mass-filtered only at final output.

    Budget is split evenly over the depths still to run (evaluations and seconds), and within a
    depth candidates are taken round-robin across the frontier. Without that split a wide first
    expansion (16 seeds x up to 256 switches) spends the whole budget at depth 1, so a nominal
    depth-2 search never reaches depth 2 and the seeds late in the frontier are never expanded.
    """
    started = time.perf_counter()
    seen = {smiles_to_inchikey14(s): s for s in seeds}
    frontier, records, scored, diagnostics = list(seeds), [], 0, []
    proposal_cap_hit, reached = False, 0
    depth_total = cfg['search_depth']
    for depth in range(1, depth_total + 1):
        left = depth_total - depth + 1
        depth_budget = (cfg['search_evaluations'] - scored) // left
        depth_deadline = started + cfg['search_seconds'] - (
            cfg['search_seconds'] - (time.perf_counter() - started)) * (left - 1) / left
        lists = []
        for smi in frontier:
            if time.perf_counter() >= depth_deadline:
                proposal_cap_hit = True
                break
            candidates, diag = neighbours(smi, operator, cfg)
            diagnostics.append(diag)
            lists.append([(smiles_to_inchikey14(c), c) for c in candidates])
        fresh = {}
        for position in range(max((len(l) for l in lists), default=0)):
            for items in lists:
                if position < len(items):
                    key, candidate = items[position]
                    if key and key not in seen and key not in fresh:
                        fresh[key] = candidate
        selected = list(fresh)[:depth_budget]
        proposal_cap_hit |= len(selected) < len(fresh)
        values = [fresh[k] for k in selected]
        if not values:
            break
        scores = score_smiles(values, embedding, rcfg)
        scored += len(values)
        reached = depth
        for key, smi, score in zip(selected, values, scores):
            seen[key] = smi
            records.append(dict(key=key, smiles=smi, score=float(score), depth=depth))
        ranked = sorted(zip(selected, values, scores), key=lambda r: (-float(r[2]), r[0]))
        frontier = [s for _, s, _ in ranked[:cfg['beam_width']]]
        if time.perf_counter()-started >= cfg['search_seconds']:
            break
    valid = [r for r in records if abs(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(r['smiles']))
                                     -mass) <= mass*rcfg['candidate_ppm']*1e-6]
    valid.sort(key=lambda r: (-r['score'], r['key']))
    elapsed = time.perf_counter()-started
    return valid, dict(evaluations=scored, seconds=elapsed, depth_reached=reached,
                        truncated=(proposal_cap_hit or scored >= cfg['search_evaluations'] or
                                   elapsed >= cfg['search_seconds'] or any(d['truncated'] for d in diagnostics)),
                        expansions=len(diagnostics),
                        operator=operator, budget=cfg['search_evaluations'], diagnostics=diagnostics)


def budget_ladder(records, embeddings, pool, excluded, rcfg, cfg, progress=lambda x: x):
    """Recovery, top-3 quality and seconds per molecule as the switch budget grows.

    Runs each rung of `cfg['budget_ladder']` (depth, beam width, evaluations, seconds) on a
    seeded subsample of the NP queries, from the same prediction-selected seeds as the main
    comparison. This is the runtime-vs-budget curve the matched-budget arm cannot give.
    """
    keep = ~pool.frame.canonical_key.isin(excluded).to_numpy()
    from .ranker_prod import Pool
    seed_pool = Pool(pool.frame[keep].reset_index(drop=True), pool.packed[keep], pool.bits)
    usable = sorted((r for r in records if r['is_np'] and r['canonical_key'] + '_single' in embeddings
                     and r['mass'] is not None and np.isfinite(r['mass'])),
                    key=lambda r: r['canonical_key'])
    rng = np.random.default_rng(cfg['seed'])
    take = [usable[i] for i in sorted(rng.permutation(len(usable))[:cfg['ladder_queries']])]
    rows = []
    for record in progress(take):
        key, mass = record['canonical_key'], record['mass']
        embedding = (embeddings[key+'_single'], embeddings[key+'_merged'])
        ids = seed_pool.window(mass, rcfg['candidate_ppm'])
        scores = fr.two_view_scores(*embedding, seed_pool.fps(ids)) if len(ids) else np.empty(0)
        order = sorted(zip(ids, scores), key=lambda x: (-float(x[1]), seed_pool.keys[int(x[0])]))
        seeds = [seed_pool.smiles[int(i)] for i, _ in order[:cfg['repair_seeds']]]
        for depth, width, evaluations, seconds in cfg['budget_ladder']:
            rung = dict(cfg, search_depth=depth, beam_width=width,
                        search_evaluations=evaluations, search_seconds=seconds)
            candidates, diag = beam(seeds, embedding, mass, 'switch', rung, rcfg)
            proposed = [r['key'] for r in candidates]
            rows.append(dict(canonical_key=key, depth=depth, beam_width=width,
                             evaluations_budget=evaluations, seconds_budget=seconds,
                             reach=key in set(proposed), rr=n72.key_rr(proposed, key),
                             rr3=n72.key_rr(proposed, key, 3), seconds=diag['seconds'],
                             evaluations=diag['evaluations'], depth_reached=diag['depth_reached'],
                             censored=diag['truncated']))
    return pd.DataFrame(rows)


def summarize_ladder(ladder):
    """One row per rung: the recovery-vs-cost curve, with censoring shown, never hidden."""
    if not len(ladder):
        return []
    out = []
    for (depth, width, evaluations, seconds), g in ladder.groupby(
            ['depth', 'beam_width', 'evaluations_budget', 'seconds_budget'], sort=True):
        out.append(dict(depth=int(depth), beam_width=int(width), evaluations_budget=int(evaluations),
                        seconds_budget=float(seconds), n=len(g), recall=float(g.reach.mean()),
                        mrr25=float(g.rr.mean()), mrr3=float(g.rr3.mean()),
                        mean_seconds=float(g.seconds.mean()),
                        mean_depth_reached=float(g.depth_reached.mean()),
                        censored_share=float(g.censored.mean()),
                        projection_400_queries_h=float(g.seconds.mean()) * 400 / 3600))
    return out


def local_test(truth, embedding, cfg, rcfg):
    first, diag = neighbours(truth, 'switch', cfg)
    first = sorted(first, key=smiles_to_inchikey14)
    truth_score = float(score_smiles([truth], embedding, rcfg)[0])
    scores = score_smiles(first, embedding, rcfg)
    wins = (truth_score > scores).astype(float).tolist()
    closer, paths = [], []
    known = {smiles_to_inchikey14(truth)} | {smiles_to_inchikey14(s) for s in first}
    for mid, mid_score in zip(first[:cfg['local_paths']], scores[:cfg['local_paths']]):
        second, extra = neighbours(mid, 'switch', cfg)
        far = sorted((s for s in second if smiles_to_inchikey14(s) not in known),
                     key=smiles_to_inchikey14)[:cfg['local_endpoints']]
        far_scores = score_smiles(far, embedding, rcfg)
        closer.extend((mid_score > far_scores).astype(float).tolist())
        paths.append(dict(mid=mid, far=far, truncated=extra['truncated']))
    return dict(n_neighbours=len(first), truth_win_rate=float(np.mean(wins)) if wins else None,
                n_path_edges=len(closer), closer_win_rate=float(np.mean(closer)) if closer else None,
                depth1_truncated=diag['truncated'], paths=paths,
                scope='Truth-seeded oracle only; two-edge witness paths, not guaranteed shortest graph paths.')


def nearest_relative(pool, truth, excluded, bits, radius, block_size):
    """Oracle nearest relative by Morgan Tanimoto over the ENTIRE remaining pool.

    This is a seed diagnostic only, never passed to the deployable-input beam.
    Tanimoto is not graph-edit distance. Returns a reproducible tie-break.
    """
    target = np.asarray(fr.make_fps([truth], bits, radius)[0], dtype=np.uint8)
    packed = np.packbits(target)
    pop = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    best = None
    for start in range(0, len(pool.keys), block_size):
        end = min(start + block_size, len(pool.keys))
        block = pool.packed[start:end]
        inter = pop[np.bitwise_and(block, packed)].sum(1)
        union = pop[np.bitwise_or(block, packed)].sum(1)
        sim = inter / np.maximum(union, 1)
        eligible = [j for j in range(end-start) if pool.keys[start+j] not in excluded]
        if eligible:
            j = min(eligible, key=lambda j: (-float(sim[j]), pool.keys[start+j]))
            i = start + j
            row = (float(sim[j]), pool.keys[i], pool.smiles[i])
            if best is None or (-row[0], row[1]) < (-best[0], best[1]):
                best = row
    return best


def run(records, embeddings, pool, rcfg, cfg, out, progress=lambda x: x):
    excluded = {r['canonical_key'] for r in records}
    # Remove EVERY diagnostic identity from seed structures, not just the current answer.
    keep = ~pool.frame.canonical_key.isin(excluded).to_numpy()
    from .ranker_prod import Pool
    seed_pool = Pool(pool.frame[keep].reset_index(drop=True), pool.packed[keep], pool.bits)
    rows, cache = [], []
    for record in progress(records):
        key, mass = record['canonical_key'], record['mass']
        if key + '_single' not in embeddings or mass is None or not np.isfinite(mass):
            rows.append(dict(canonical_key=key, is_np=record['is_np'], status='no_mass_or_embedding'))
            continue
        embedding = (embeddings[key+'_single'], embeddings[key+'_merged'])
        ids = seed_pool.window(mass, rcfg['candidate_ppm'])
        scores = fr.two_view_scores(*embedding, seed_pool.fps(ids)) if len(ids) else np.empty(0)
        order = sorted(zip(ids, scores), key=lambda x: (-float(x[1]), seed_pool.keys[int(x[0])]))
        seeds = [seed_pool.smiles[int(i)] for i, _ in order[:cfg['repair_seeds']]]
        target_formula = n72.formula(record['answer'])
        base = dict(canonical_key=key, is_np=record['is_np'], status='ok', n_seeds=len(seeds),
                    predicted_formula_coverage=target_formula in {n72.formula(s) for s in seeds})
        proposals = {}
        for operator in cfg['operators']:
            candidates, diag = beam(seeds, embedding, mass, operator, cfg, rcfg)
            proposed_keys = [r['key'] for r in candidates]
            base[operator+'_reach'] = key in set(proposed_keys)
            base[operator+'_rr'] = n72.key_rr(proposed_keys, key)
            base[operator+'_rr3'] = n72.key_rr(proposed_keys, key, 3)
            base[operator+'_seconds'] = diag['seconds']
            base[operator+'_evaluations'] = diag['evaluations']
            base[operator+'_censored'] = diag['truncated']
            base[operator+'_depth_reached'] = diag['depth_reached']
            proposals[operator] = dict(candidates=candidates, diagnostics=diag)
        if record['is_np']:
            local = local_test(record['answer'], embedding, cfg, rcfg)
            base.update({k: v for k, v in local.items() if k not in ('paths', 'scope')})
            relative = nearest_relative(seed_pool, record['answer'], excluded, rcfg['fp_bits'],
                                        rcfg['fp_radius'], cfg['relative_block'])
            base['nearest_relative_tanimoto'] = relative[0] if relative else None
            base['nearest_relative_same_formula'] = bool(relative and n72.formula(relative[2]) == target_formula)
            # Search from the oracle relative with the SAME fixed budget. Finding depth d
            # proves an upper bound <=d, not minimal edit distance. No find is censored.
            if relative:
                path_candidates, witness = beam([relative[2]], embedding, mass, 'switch', cfg, rcfg)
                depths = [p['depth'] for p in path_candidates if p['key'] == key]
                base['oracle_relative_path_upper_bound'] = min(depths) if depths else None
                proposals['oracle_relative'] = dict(relative=relative, search=witness, local=local)
        rows.append(base)
        cache.append(dict(canonical_key=key, proposals=proposals))
        n72.atomic_json(rows, out / 'repair_progress.json')
        n72.atomic_json(cache, out / 'proposal_progress.json')
    result = pd.DataFrame(rows)
    n72.save_frame(result, out / 'repair_report.parquet')
    return result
