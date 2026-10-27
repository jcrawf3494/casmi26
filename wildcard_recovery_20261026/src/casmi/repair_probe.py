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


def switches(smiles, max_attempts, max_unique, max_seconds, include_h=True):
    canonical = n72.canonical_smiles(smiles)
    if canonical is None:
        return [], dict(attempts=0, truncated=False, reason='invalid')
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        return [], dict(attempts=0, truncated=False, reason='invalid_canonical_reparse')
    Chem.RemoveStereochemistry(mol)
    if include_h:
        mol = Chem.AddHs(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    formula = rdMolDescriptors.CalcMolFormula(mol)
    original = smiles_to_inchikey14(smiles)
    seen, out = {original}, []
    start, attempts, stopped = time.perf_counter(), 0, None
    for (a, b), (c, d) in combinations(bonds, 2):
        if len({a, b, c, d}) < 4:
            continue
        for added in (((a, c), (b, d)), ((a, d), (b, c))):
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
        if stopped:
            break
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
    if operator == 'switch':
        return switches(smiles, cfg['switch_attempts'], cfg['switch_unique'],
                        cfg['expansion_seconds'], cfg['include_h'])
    started = time.perf_counter()
    values = pa.one_edit_smiles(smiles)
    return values, dict(attempts=len(values), unique=len(values), truncated=False,
                         seconds=time.perf_counter()-started, reason=None)


def beam(seeds, embedding, mass, operator, cfg, rcfg):
    """No truth argument. Mass/adduct and current scorer alone drive proposals.

    Formula-preserving search uses each seed's own formula. Legacy edits can
    traverse off-mass intermediates and are mass-filtered only at final output.
    """
    started = time.perf_counter()
    seen = {smiles_to_inchikey14(s): s for s in seeds}
    frontier, records, scored, diagnostics = list(seeds), [], 0, []
    proposal_cap_hit = False
    for depth in range(1, cfg['search_depth'] + 1):
        fresh = {}
        for smi in frontier:
            if scored >= cfg['search_evaluations'] or time.perf_counter()-started >= cfg['search_seconds']:
                break
            candidates, diag = neighbours(smi, operator, cfg)
            diagnostics.append(diag)
            for candidate in candidates:
                key = smiles_to_inchikey14(candidate)
                if key not in seen and key not in fresh:
                    fresh[key] = candidate
            if len(fresh) >= cfg['search_evaluations'] - scored:
                break
        ordered = sorted(fresh)
        remaining = cfg['search_evaluations'] - scored
        selected = ordered[:remaining]
        proposal_cap_hit |= len(selected) < len(ordered)
        values = [fresh[k] for k in selected]
        if not values:
            break
        scores = score_smiles(values, embedding, rcfg)
        scored += len(values)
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
    return valid, dict(evaluations=scored, seconds=elapsed,
                        truncated=(proposal_cap_hit or scored >= cfg['search_evaluations'] or
                                   elapsed >= cfg['search_seconds'] or any(d['truncated'] for d in diagnostics)),
                        expansions=len(diagnostics),
                        operator=operator, budget=cfg['search_evaluations'], diagnostics=diagnostics)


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
