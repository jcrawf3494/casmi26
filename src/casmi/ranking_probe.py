"""exp_043: actual pool interventions, same-formula ranking and representation audit."""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from . import next72 as n72, fp_ranker as fr, pool_cv as pc, ranker_prod as rp
from . import layer_a
from .metric import reciprocal_rank, smiles_to_inchikey14


def spectrum_key(row):
    """Peak-only duplicate guard: altered CE/provenance cannot disguise a copied spectrum.

    The key is the sorted peak list itself, not a digest of it (rules.md §0.9). Exact equality
    is the whole requirement here — two rows are duplicates when their peak arrays are
    identical — so the arrays are compared directly and there is no collision to reason about.
    """
    mz = np.asarray(row.ms2_mzs, '<f8')
    intensity = np.asarray(row.ms2_normalized_intensities, '<f8')
    if mz.shape != intensity.shape:
        raise ValueError('unaligned peak arrays')
    order = np.lexsort((intensity, mz))
    return mz[order].tobytes() + b'|' + intensity[order].tobytes()


def split_spectra(group):
    unique = {}
    for idx, row in group.iterrows():
        unique.setdefault(spectrum_key(row), idx)
    ids = [unique[k] for k in sorted(unique)]
    # No near-duplicate claim: identical arrays are excluded; replicate spectra may remain.
    if len(ids) < 2:
        return None, None
    return group.loc[ids[0::2]], group.loc[ids[1::2]]


def prevalence_weights(pool, block=32768, smoothing=1.):
    """Spectrum-blind structure prior: per-bit log-odds of Morgan-bit prevalence over the pool's
    TRAIN-side structures (the honest pool already excludes the held-out fold, so no answer leaks).

    `fps @ weights` is the log-likelihood of a fingerprint under independent bit prevalence, up to a
    constant shared by every candidate, i.e. "how typical of known chemistry is this structure".
    It is the spectrum-blind baseline for same-formula ordering. Equal-formula isomers tie on exact
    mass, so a mass-then-key order is only a second random order and cannot serve as one.
    """
    rows = np.flatnonzero(pool.frame.source.to_numpy() == 'train')
    if not len(rows):
        raise ValueError('prevalence prior needs train-side structures in the pool')
    counts = np.zeros(pool.bits, dtype=np.float64)
    for start in range(0, len(rows), block):
        counts += pool.fps(rows[start:start + block]).sum(0)
    p = (counts + smoothing) / (len(rows) + 2 * smoothing)
    return np.log(p / (1 - p)).astype(np.float32)


def same_formula_row(key, truth, ids, scores, pool, bits, radius, prior_weights=None):
    target = n72.formula(truth)
    keep = [j for j, i in enumerate(ids) if n72.formula(pool.smiles[int(i)]) == target]
    same = np.asarray([int(ids[j]) for j in keep], dtype=int)
    answer = key in {pool.keys[i] for i in same}
    # Truth formula is allowed ONLY for this labelled oracle diagnostic.
    order = sorted(zip(same, scores[keep]), key=lambda p: (-float(p[1]), pool.keys[p[0]]))
    n = len(same)
    fingerprints = pool.fps(same)
    true_idx = pool.at.get(key)
    collisions = 0
    changed = None
    if true_idx is not None:
        target_fp = pool.fps([true_idx])[0]
        collisions = int(np.all(fingerprints == target_fp, axis=1).sum()) if n else 0
        canon_fp = fr.make_fps([n72.canonical_smiles(pool.smiles[true_idx])], bits, radius)[0]
        changed = bool(not np.array_equal(target_fp, canon_fp))
    # Equal-formula exact masses tie, so this falls through to canonical-key order: a fixed
    # arbitrary order, kept only as a second random control (v1 called it the blind baseline).
    keyorder = sorted(same, key=lambda i: pool.keys[i])
    if prior_weights is not None and n:
        prior = fingerprints @ prior_weights
        blind = [int(i) for i, _ in sorted(zip(same, prior), key=lambda p: (-float(p[1]), pool.keys[p[0]]))]
    else:
        blind = keyorder
    row = dict(canonical_key=key, formula=target, n_isomers=n, answer_present=answer,
               rr=n72.key_rr([pool.keys[i] for i, _ in order], key),
               random_rr=n72.random_mrr(n) if answer else 0.,
               blind_rr=n72.key_rr([pool.keys[i] for i in blind], key),
               keyorder_rr=n72.key_rr([pool.keys[i] for i in keyorder], key),
               fp_collision_count=collisions, true_fp_changes_after_canonicalization=changed)
    return row


def score_cohort(models, inflated, frame, cohort, held, external_keys, cfg, rcfg,
                 out, device='cpu', progress=lambda x: x):
    honest_frame, honest_packed = pc.restrict_pool(inflated.frame, inflated.packed, held, external_keys)
    honest = rp.Pool(honest_frame, honest_packed, inflated.bits)
    pc.assert_honest(honest.keys, held, external_keys)
    absent_frame = inflated.frame[~inflated.frame.canonical_key.isin(held)].reset_index(drop=True)
    absent_mask = ~inflated.frame.canonical_key.isin(held).to_numpy()
    absent = rp.Pool(absent_frame, inflated.packed[absent_mask], inflated.bits)
    keys = cohort.canonical_key.tolist()
    groups = rp.molecule_groups(frame, keys)
    # Test-like NP queries use that library's spectra, not cross-library copies
    # of the same identity measured on a different instrument.
    for key in cohort.loc[cohort.is_np, 'canonical_key']:
        selected = groups[key][groups[key].ingest_lib == cfg['np_library']]
        if len(selected):
            groups[key] = selected
    answers = {k: str(min(groups[k].normalized_smiles)) for k in keys}
    prior_weights = prevalence_weights(honest)
    arm_rows, formula_rows, cache, arrays = [], [], [], {}
    started = time.perf_counter()
    cohort_at = cohort.set_index('canonical_key')
    for key in progress(keys):
        group = groups[key]
        rows = list(rp.eval_spectra(group, rcfg).itertuples(index=False))
        masses = [m for m in (rp.query_mass(r, rcfg) for r in rows) if np.isfinite(m)]
        mass = float(np.median(masses)) if masses else float('nan')
        embedding = rp.embed(models, rows, mass, rcfg, device) if masses else None
        cache.append(dict(canonical_key=key, answer=answers[key], mass=mass,
                          is_np=bool(cohort_at.loc[key].is_np),
                          libraries=cohort_at.loc[key].libraries))
        if embedding is not None:
            arrays[key + '_single'], arrays[key + '_merged'] = embedding
        for arm, pool in [('C2_external_only', honest), ('C3_deleted_proxy', absent)]:
            preds, size = n72.rank_with_prior(models, rows, pool, rcfg, cfg['prior_lam'],
                                             device, embedding)
            for lam, values in sorted(preds.items()):
                arm_rows.append(dict(canonical_key=key, proxy=arm, lam=lam,
                                     rr=reciprocal_rank(values, answers[key]), window=size,
                                     reachable=key in pool.at, predictions=values))
        ids = honest.window(mass, rcfg['candidate_ppm']) if masses else np.empty(0, int)
        scores = fr.two_view_scores(*embedding, honest.fps(ids)) if len(ids) else np.empty(0)
        probe = same_formula_row(key, answers[key], ids, scores, honest, rcfg['fp_bits'], rcfg['fp_radius'],
                                 prior_weights)
        ordered = sorted(zip(ids, scores), key=lambda x: (-float(x[1]), honest.keys[int(x[0])]))
        seed_ids = [int(i) for i, _ in ordered[:cfg['repair_seeds']]]
        probe['start_formula_coverage'] = n72.formula(answers[key]) in {
            n72.formula(honest.smiles[i]) for i in seed_ids}
        formula_rows.append(probe)
        if len(cache) == cfg['timing_probe_queries']:
            per = (time.perf_counter() - started) / len(cache)
            print(f'probe {per:.2f}s/molecule; 400-query inference projection {per*400/3600:.2f}h')
        # Durable query-level checkpoint; full embeddings are committed after the loop.
        n72.atomic_json(dict(completed=cache, formula_rows=formula_rows, arm_rows=arm_rows),
                         out / 'ranking_progress.json')
    np.savez_compressed(out / 'query_embeddings.npz', **arrays)
    n72.atomic_json(cache, out / 'query_records.json')
    n72.save_frame(pd.DataFrame(formula_rows), out / 'same_formula.parquet')
    n72.save_frame(pd.DataFrame(arm_rows), out / 'retrieval_arms.parquet')
    return pd.DataFrame(arm_rows), pd.DataFrame(formula_rows), groups, honest


def library_present_control(models, inflated, train, groups, keys, cfg, rcfg, device='cpu',
                            progress=lambda x: x):
    """C1 intervention: query spectra withheld; structure and other spectra retained.

    Models already exclude these identities. Global exact-peak duplicates of ALL
    query spectra are removed from references. Near duplicates are not claimed removed.
    """
    query, reference, query_keys = {}, [], set()
    for key in keys:
        q, ref = split_spectra(groups[key])
        if q is not None:
            query[key] = q
            reference.append(ref)
            query_keys.update(spectrum_key(r) for r in q.itertuples(index=False))
    if not query:
        return pd.DataFrame(columns=['canonical_key', 'proxy', 'lam', 'rr'])
    # The reference background excludes all diagnostics identities, then adds only the
    # designated C1 reference halves. C2/C3 query spectra cannot leak through this arm.
    background = train[~train.canonical_key.isin(set(groups))]
    refs = pd.concat([background] + reference, ignore_index=True)
    keep = [spectrum_key(r) not in query_keys
            for r in progress(refs.itertuples(index=False))]
    refs = refs.loc[keep].reset_index(drop=True)
    key_map = refs.set_index('normalized_smiles').canonical_key.to_dict()
    index = layer_a.LibraryIndex(refs, key_map, ppm_window=cfg['library_ppm'],
                                similarity='entropy', curate_top_n=cfg['library_top_peaks'],
                                frag_tol_da=cfg['library_frag_tol'], cand_cap=None)
    reps = index.best_smiles
    reference_counts = refs.groupby('canonical_key', sort=True).size().to_dict()
    out = []
    for key in progress(sorted(query)):
        rows = list(rp.eval_spectra(query[key], rcfg).itertuples(index=False))
        scores = layer_a.fuse_max([index.match(r.ms2_mzs, r.ms2_normalized_intensities,
                                  r.ionization_mode, r.adduct, r.precursor_mz, same_adduct=True)
                                  for r in rows])
        library_keys = sorted(scores, key=lambda k: (-scores[k], k))
        library = [reps[k] for k in library_keys]
        top = max(scores.values()) if scores else None
        # Structure kept in train side, even though its query spectra were withheld.
        preds, _ = n72.rank_with_prior(models, rows, inflated, rcfg, cfg['prior_lam'], device)
        for lam, ranked in sorted(preds.items()):
            fused = rp.fuse(library, top, ranked, cfg)
            out.append(dict(canonical_key=key, proxy='C1_spectrum_holdout', lam=lam,
                            rr=reciprocal_rank(fused, str(min(groups[key].normalized_smiles))),
                            ranker_rr=reciprocal_rank(ranked, str(min(groups[key].normalized_smiles))),
                            n_query=len(query[key]), n_reference=int(reference_counts.get(key, 0)),
                            train_answer_source=inflated.frame.iloc[inflated.at[key]].source))
    return pd.DataFrame(out)


def summarize(arms, formula_rows, cohort, cfg):
    merged = arms.merge(cohort[['canonical_key', 'is_np']], on='canonical_key')
    metrics = dict(verdict='DIAGNOSTIC_ONLY', proxy_mrr={}, same_formula={})
    for subset, selected in [('all_queries', merged), ('np_report', merged[merged.is_np])]:
        metrics['proxy_mrr'][subset] = [dict(proxy=p, lam=float(l), n=len(g), mrr=float(g.rr.mean()))
              for (p, l), g in selected.groupby(['proxy', 'lam'], sort=True)]
    use = formula_rows[formula_rows.answer_present & (formula_rows.n_isomers > 1)]
    for name, selected in [('all', use), ('np_report', use[use.canonical_key.isin(
            set(cohort.loc[cohort.is_np, 'canonical_key']))])]:
        metrics['same_formula'][name] = dict(n=len(selected),
            vs_random=n72.interval(selected.rr, selected.random_rr, cfg['seed'], cfg['bootstrap_draws']),
            vs_blind=n72.interval(selected.rr, selected.blind_rr, cfg['seed'], cfg['bootstrap_draws']),
            blind_vs_random=n72.interval(selected.blind_rr, selected.random_rr, cfg['seed'],
                                         cfg['bootstrap_draws']))
    metrics['same_formula_size_groups'] = []
    for name, lo, hi in cfg['isomer_size_bins']:
        part = use[(use.n_isomers >= lo) & (use.n_isomers <= hi)]
        metrics['same_formula_size_groups'].append(dict(group=name, n=len(part),
            vs_random=n72.interval(part.rr, part.random_rr, cfg['seed'], cfg['bootstrap_draws']),
            vs_blind=n72.interval(part.rr, part.blind_rr, cfg['seed'], cfg['bootstrap_draws'])))
    metrics['np_count'] = int(cohort.is_np.sum())
    metrics['small_np'] = metrics['np_count'] < cfg['decision_min_np']
    metrics['generation_mrr'] = None
    metrics['notes'] = ('C3 is deletion-made absence, not genuine database novelty. Truth formula is an oracle '
                        'diagnostic. No mixed proxy mean is a hidden-test estimate; C1 may have fewer eligible '
                        'molecules. Full-NP clean comparison is exp_045. No score forecast.')
    return metrics
