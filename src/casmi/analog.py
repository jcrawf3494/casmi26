"""Experiment 014: train-only modified-cosine analog propagation (ideas 041, 043, 044)."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from .metric import dedupe_candidates

_RX = re.compile(r'(?:[A-Z][a-z]?\d*)+')
_ATOM = re.compile(r'([A-Z][a-z]?)(\d*)')


def formula_mass(formula):
    if not isinstance(formula, str) or not _RX.fullmatch(formula):
        return np.nan
    pt = Chem.GetPeriodicTable()
    try:
        return sum(pt.GetMostCommonIsotopeMass(pt.GetAtomicNumber(a)) * int(n or 1)
                   for a, n in _ATOM.findall(formula))
    except (ValueError, TypeError, RuntimeError):
        return np.nan


def neutral_mass(mz, adduct, shifts):
    try:
        v = float(mz)
        if not (np.isfinite(v) and v > 0):
            return np.nan
        if str(adduct) not in shifts:
            return np.nan  # unknown adduct: a guessed shift would put the query ~1 Da off its window
        shift, charge = shifts[str(adduct)]
        return v * charge - shift
    except (ValueError, TypeError):
        return np.nan


def mass_array(df, shifts=None):
    """Neutral mass per row: molecular formula, else the adduct-corrected precursor.

    `shifts` is CONFIG['adduct_shifts']. Without it the fallback is the raw precursor m/z,
    which is one adduct shift (~1 Da for [M+H]+) away from the neutral mass and so falls
    outside its own +-10 ppm candidate window; always pass the shifts.
    """
    f = np.fromiter((formula_mass(x) for x in df.molecular_formula), float, count=len(df))
    if shifts is None:
        p = pd.to_numeric(df.precursor_mz, errors='coerce').to_numpy(float)
    else:
        p = np.fromiter((neutral_mass(mz, ad, shifts)
                         for mz, ad in zip(df.precursor_mz, df.adduct)), float, count=len(df))
    return np.where(np.isfinite(f), f, p), int(np.isfinite(f).sum())


def choose_representatives(df, instrument='timsTOF'):
    """Exactly one ref spectrum/canonical key, instrument flag then richest spectrum."""
    d = df.copy()
    d['_match'] = d.instrument_type.fillna('').astype(str).str.strip().str.lower().eq(instrument.lower())
    d['_rich'] = pd.to_numeric(d.num_peaks, errors='coerce').fillna(0)
    d['_row'] = np.arange(len(d))
    d = d.sort_values(['ckey', '_match', '_rich', '_row'], ascending=[True, False, False, True], kind='stable')
    return d.drop_duplicates('ckey').drop(columns=['_match', '_rich', '_row']).reset_index(drop=True)


def make_pool(train, allowed):
    d = train[train.ckey.isin(set(allowed))].dropna(subset=['normalized_smiles', 'ckey']).copy()
    return d.sort_values(['ckey', 'normalized_smiles'], kind='stable').drop_duplicates('ckey').reset_index(drop=True)


def fp_vector(smiles, gen):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return gen.GetFingerprint(m) if m is not None else None


def fingerprints(pool, bits, radius, progress=lambda it: it):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    return [fp_vector(s, gen) for s in progress(pool.normalized_smiles)]


def shortlist(rep_masses, q_mass, limit):
    if not np.isfinite(q_mass):
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(np.isfinite(rep_masses) & (abs(rep_masses - q_mass) <= limit))


def peak_signature(mzs, ints, neutral, top, width, max_mz):
    """Simple fragment + neutral-loss feature map; both invariant to precursor shift."""
    m = np.asarray(mzs if mzs is not None else [], dtype=float).reshape(-1)
    v = np.asarray(ints if ints is not None else [], dtype=float).reshape(-1)
    size = min(len(m), len(v))
    m, v = m[:size], v[:size]
    ok = np.isfinite(m) & np.isfinite(v) & (m > 0) & (v > 0)
    m, v = m[ok], v[ok]
    if len(m) > top:
        take = np.argsort(-v, kind='stable')[:top]; m, v = m[take], v[take]
    bins = {}
    for offset, x in [(0, m), (1, neutral - m)]:
        for a, h in zip(x, v):
            if 0 <= a < max_mz:
                key = (offset, int(a / width))
                bins[key] = bins.get(key, 0.) + np.sqrt(h)
    norm = np.sqrt(sum(t * t for t in bins.values()))
    return {k: t / norm for k, t in bins.items()} if norm else {}


def signature_shortlist(reps, masses, query, qmass, indices, cfg, signatures):
    """Reproducible, inexpensive screening before exact modified cosine."""
    q = peak_signature(query.ms2_mzs, query.ms2_normalized_intensities, qmass,
                       cfg['screen_peaks'], cfg['screen_bin_da'], cfg['max_fragment_mz'])
    scores = [sum(w * signatures[int(i)].get(k, 0.) for k, w in q.items()) for i in indices]
    rank = np.lexsort((indices, -np.asarray(scores)))[:cfg['screen_k']]
    return indices[rank]


def modified_pair(query, ref, scorer):
    from matchms import Spectrum
    def spec(row):
        mz = np.asarray(row.ms2_mzs if row.ms2_mzs is not None else [], dtype=np.float64).reshape(-1)
        ints = np.asarray(row.ms2_normalized_intensities if row.ms2_normalized_intensities is not None else [], dtype=np.float64).reshape(-1)
        size = min(len(mz), len(ints)); mz, ints = mz[:size], ints[:size]
        valid = np.isfinite(mz) & np.isfinite(ints) & (mz > 0) & (ints >= 0)
        order = np.argsort(mz[valid], kind='stable')
        return Spectrum(mz=mz[valid][order], intensities=ints[valid][order],
                        metadata={'precursor_mz': float(row.precursor_mz)}, metadata_harmonization=False)
    if not (np.isfinite(query.precursor_mz) and np.isfinite(ref.precursor_mz)):
        return 0.
    try:
        value = float(scorer.pair(spec(query), spec(ref))['score'])
        return value if np.isfinite(value) else 0.
    except (ValueError, AssertionError, TypeError):
        return 0.


def analog_matches(query, reps, ids, scorer, n, progress=lambda it: it):
    matches = [(int(i), modified_pair(query, reps.iloc[int(i)], scorer)) for i in progress(ids)]
    return sorted(matches, key=lambda p: (-p[1], p[0]))[:n]


def candidate_ids(masses, qmass, ppm):
    if not np.isfinite(qmass) or qmass <= 0:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(np.isfinite(masses) & (abs(masses - qmass) <= ppm * 1e-6 * qmass))


def propagate(matches, reps, fp_reps, fp_pool, candidate_indices, power=3.0):
    """The requested max_a sim(a)^3 * Tanimoto(candidate,a)."""
    ids = [int(i) for i in candidate_indices if fp_pool[int(i)] is not None]
    if not ids:
        return {}
    scores = np.zeros(len(ids), dtype=float)
    valid_fp = [fp_pool[i] for i in ids]
    for ref_idx, sim in matches:
        fp = fp_reps[ref_idx]
        if sim > 0 and fp is not None:
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, valid_fp), dtype=float)
            scores = np.maximum(scores, float(sim) ** power * sims)
    return dict(zip(ids, scores))


def rank_scores(score_by_id, ids, pool, fallback_ids, n=25):
    ordered = sorted((int(i) for i in ids), key=lambda i: (-score_by_id.get(i, 0.), pool.iloc[i].ckey))
    ordered += [int(i) for i in fallback_ids if int(i) not in set(ordered)]
    return dedupe_candidates(pool.iloc[ordered].normalized_smiles.tolist(), max_n=n)


def combine_query_scores(all_results, candidate_ids, pool, fallback, n=25):
    score = {}
    for result in all_results:
        for idx, val in result.items():
            score[idx] = max(score.get(idx, 0.), val)
    return rank_scores(score, candidate_ids, pool, fallback, n=n)


def signature_csr(reps, masses, cfg, progress=lambda it: it):
    """Sparse cosine screening index, persisted as scipy .npz on Drive."""
    from scipy.sparse import csr_matrix
    nb = int(np.ceil(cfg['max_fragment_mz'] / cfg['screen_bin_da']))
    rows, cols, data = [], [], []
    for i in progress(range(len(reps))):
        r = reps.iloc[i]
        sig = peak_signature(r.ms2_mzs, r.ms2_normalized_intensities, masses[i],
                             cfg['screen_peaks'], cfg['screen_bin_da'], cfg['max_fragment_mz'])
        for (side, idx), value in sig.items():
            rows.append(i); cols.append(side * nb + idx); data.append(value)
    return csr_matrix((np.asarray(data, np.float32), (rows, cols)),
                      shape=(len(reps), nb * 2), dtype=np.float32)


def shortlist_csr(matrix, masses, query, qmass, cfg):
    """Formula neutral mass prefilter, shifted fragment/loss sparse cosine, exact top K."""
    from scipy.sparse import csr_matrix
    refs = shortlist(masses, qmass, cfg['analog_da'])
    if not len(refs):
        return refs
    nb = matrix.shape[1] // 2
    sig = peak_signature(query.ms2_mzs, query.ms2_normalized_intensities, qmass,
                         cfg['screen_peaks'], cfg['screen_bin_da'], cfg['max_fragment_mz'])
    ci = [side * nb + idx for (side, idx) in sig]
    vals = list(sig.values())
    query_vec = csr_matrix((vals, ([0] * len(ci), ci)), shape=(1, matrix.shape[1]))
    cosine = np.asarray((matrix[refs] @ query_vec.T).toarray()).reshape(-1)
    order = np.lexsort((refs, -cosine))[:cfg['screen_k']]
    return refs[order]


def screening_index_resume(reps, masses, cfg, output, progress=lambda it: it):
    """Drive-backed chunked sparse index, resumable after Colab crashes."""
    import os
    from pathlib import Path
    from scipy.sparse import load_npz, save_npz, vstack
    output = Path(output)
    full = output / 'screen.npz'
    if full.exists():
        matrix = load_npz(full)
        if matrix.shape[0] != len(reps):
            raise ValueError('screen index row count changed; archive the old exp cache')
        return matrix
    blocks = []
    for start in progress(range(0, len(reps), cfg['screen_chunk'])):
        stop = min(len(reps), start + cfg['screen_chunk'])
        path = output / f'screen_part_{start:08d}.npz'
        if path.exists():
            part = load_npz(path)
            if part.shape[0] != stop - start:
                raise ValueError('screen part row count changed; archive the old exp cache')
        else:
            part = signature_csr(reps.iloc[start:stop].reset_index(drop=True),
                                 masses[start:stop], cfg)
            tmp = Path(str(path) + '.tmp.npz')
            save_npz(tmp, part)
            os.replace(tmp, path)
            if hasattr(os, 'sync'):
                os.sync()
        blocks.append(part)
    matrix = vstack(blocks, format='csr')
    tmp = Path(str(full) + '.tmp.npz')
    save_npz(tmp, matrix)
    os.replace(tmp, full)
    if hasattr(os, 'sync'):
        os.sync()
    return matrix
