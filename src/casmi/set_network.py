"""exp_152 / exp_151: our own spectral-network layers on top of the 0.481 lists (Author: J).

Four layers, each a pure function of a molecule -> SMILES list dict plus spectra; ideas read from the
public 0.495-0.509 notebook line (N-1c, D-L1, dual-mode mass sync, linked-neighbour analogues), code ours.

* ``network`` (N-1c): test molecules whose spectra match (modified cosine >= tau on >= min_matches peaks,
  same adduct) vote for candidates similar (Morgan Tanimoto) to their own top 5; ranks re-sorted by
  z(-ln rank) + lam * z(vote). Rank 1 is locked unless CONFIG ``network_lock1`` is False, and then
  still locked when the baseline's library_max for the molecule is >= ``network_shield``.
* ``anchors`` (D-L1, library half): the k best train spectra (same adduct, [M+H]+/[M-H]-) that match a
  molecule vote with their structure; an edge whose precursor difference is not a known edit mass
  counts half. Rank 1 locked.
* ``mass_sync``: molecules seen as both [M+H]+ and [M-H]- get one neutral mass; ranks 2-25 whose exact
  mass is more than ``sync_ppm`` off move below the rest, in order.
* ``library``: adduct-aware match of the molecule's spectra to train.parquet (which already holds the
  GNPS, MassBank, MoNA, RIKEN and MS-DIAL releases, exp_055): best structure at modified cosine >=
  ``lib_tau_rank1`` on >= ``lib_min_matches`` peaks whose exact mass is within ``lib_ppm`` of the
  observed neutral mass goes to rank 1 (old leader to rank 2); ``lib_tau_rank2``..``lib_tau_rank1`` goes
  to rank 2 as a hedge.
* ``linked``: when two matched molecules differ by one biosynthetic step (set_families.DELTAS) and one
  side's leader is confident, one edit of that leader whose mass fits the other side is inserted at
  rank 3 (at most ``linked_max`` per molecule). Ranks 1 and 2 never change.

``network`` and ``linked`` read the other test molecules together (transductive, idea_185); the Kaggle
board refuses them without CONFIG ``host_ruling``.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import sprint_io as io

REVISION = 1
LAYERS = ('network', 'anchors', 'mass_sync', 'library', 'linked')
TRANSDUCTIVE = ('network', 'linked')
ANCHOR_ADDUCTS = ('[M+H]+', '[M-H]-')
LIBRARY_ADDUCTS = ('[M+H]+', '[M-H]-', '[M+Na]+', '[M+CH2O2-H]-')
PROTON = 1.007276466812
TIMSTOF_SCALE = 1.0 + 1.5e-6
EDIT_MASSES = (2.01565, 14.01565, 15.0109, 15.99491, 18.01056, 28.0313, 30.01056, 31.98983, 33.96103, 42.01056,
               43.98983, 68.0626, 79.95681, 86.00039, 104.02621, 132.04226, 146.03678, 146.05791, 152.01096,
               162.03169, 162.05282, 176.03209, 176.04734)


def _quiet():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')


# --------------------------------------------------------------------------- spectra

def merge_spectrum(rows, top=120):
    """One spectrum from several: each row max-normalized, peaks below precursor - 1.5 kept, 0.01 bins
    max-merged, top peaks by intensity, sqrt, unit norm. rows: [(mz, intensity, precursor)]."""
    precs = [float(p) for _, _, p in rows if np.isfinite(float(p))]
    if not precs:
        return None
    prec = float(np.median(precs)); mzs, its = [], []
    for mz, it, _ in rows:
        mz = np.asarray(mz, float); it = np.asarray(it, float)
        if not len(mz) or len(mz) != len(it) or not (np.isfinite(mz).all() and np.isfinite(it).all()) or (it < 0).any():
            continue
        mx = it.max()
        mzs.append(mz); its.append(it / mx if mx > 0 else it)
    if not mzs:
        return None
    mz = np.concatenate(mzs); it = np.concatenate(its); keep = mz < prec - 1.5
    mz, it = mz[keep], it[keep]
    if not len(mz):
        return None
    u, inv = np.unique(np.round(mz, 2), return_inverse=True)
    w = np.zeros(len(u)); np.maximum.at(w, inv, it)
    o = np.argsort(-w, kind='stable')[:top]; u, w = u[o], np.sqrt(w[o])
    oo = np.argsort(u); n = float(np.linalg.norm(w))
    return u[oo], (w / max(n, 1e-12))[oo], prec


def query_spectra(frame, id_col, adducts=None, top=120):
    """{id: {adduct: spectrum}} from a spectra frame (test, or train rows of a cohort)."""
    f = frame if adducts is None else frame[frame.adduct.isin(adducts)]
    out = {}
    for (m, ad), g in f.groupby([f[id_col].astype(str), f.adduct.astype(str)], sort=True):
        s = merge_spectrum(list(zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)), top)
        if s is not None:
            out.setdefault(m, {})[ad] = s
    return out


def mcos(a, b, tol=0.0101):
    """Greedy modified cosine (direct or precursor-shifted matches) and the number of matched peaks."""
    (m1, w1, p1), (m2, w2, p2) = a, b
    shift = p1 - p2
    if not len(m1) or not len(m2) or abs(shift) > 200.0:
        return 0., 0
    diff = m1[:, None] - m2[None, :]
    hit = (np.abs(diff) <= tol) | (np.abs(diff - shift) <= tol)
    ia, ib = np.nonzero(hit)
    if not len(ia):
        return 0., 0
    score = w1[ia] * w2[ib]; ua, ub, total, n = set(), set(), 0., 0
    for t in np.argsort(-score, kind='stable'):
        x, y = int(ia[t]), int(ib[t])
        if x in ua or y in ub:
            continue
        ua.add(x); ub.add(y); total += float(score[t]); n += 1
    return total, n


def edit_plausible(delta, pa, pb):
    tol = max(0.01, 10e-6 * max(float(pa), float(pb))); d = abs(float(delta))
    return d <= tol or any(abs(d - e) <= tol for e in EDIT_MASSES)


def build_graph(spectra, tau=0.6, min_matches=6, desc='Network: test pairs'):
    """Edges between molecules whose same-adduct spectra match: {m: [(n, cos)]}, {(a, b): (delta, pa, pb)}."""
    from tqdm.auto import tqdm
    keys = sorted(spectra); adj, deltas = {}, {}
    for i in tqdm(range(len(keys)), desc=desc, miniters=10, maxinterval=20):
        a = keys[i]
        for b in keys[i + 1:]:
            best = None
            for ad in sorted(set(spectra[a]) & set(spectra[b])):
                c, n = mcos(spectra[a][ad], spectra[b][ad])
                if n >= min_matches and c >= tau and (best is None or c > best[0]):
                    best = (c, ad)
            if best:
                adj.setdefault(a, []).append((b, best[0])); adj.setdefault(b, []).append((a, best[0]))
                pa, pb = spectra[a][best[1]][2], spectra[b][best[1]][2]
                deltas[(a, b)] = (abs(pa - pb), pa, pb)
    return adj, deltas


# --------------------------------------------------------------------------- train library (D-L1 anchors)

def library_spectra(train_path, exclude=(), adducts=ANCHOR_ADDUCTS, rows_per_group=8, top=120, batch_rows=65536, exclude_libs=()):
    """Per adduct: train structures' merged spectra (first ``rows_per_group`` spectra per key and adduct),
    streamed in batches. Keys in ``exclude`` and rows of ``exclude_libs`` are left out.
    Returns {adduct: dict(keys, spectra)}, {key: smiles}, {key: set of ingest_lib}."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from tqdm.auto import tqdm
    exclude, exclude_libs = set(exclude), set(exclude_libs); rows, smiles, sources = {}, {}, {}
    source = pq.ParquetFile(str(train_path))
    cols = ['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'ingest_lib']
    for batch in tqdm(source.iter_batches(batch_size=batch_rows, columns=cols), total=-(-source.metadata.num_rows // batch_rows),
                      desc='Anchors: train spectra', miniters=5, maxinterval=20):
        ik = batch.column(0).to_pylist(); smi = batch.column(1); ad = batch.column(2).to_pylist(); libs = batch.column(6).to_pylist()
        prec = batch.column(3).to_numpy(zero_copy_only=False).astype(float)
        mz_col, it_col = batch.column(4), batch.column(5)
        mz_off = mz_col.offsets.to_numpy(); it_off = it_col.offsets.to_numpy()
        mz_flat = pc.list_flatten(mz_col).to_numpy(zero_copy_only=False).astype(float)
        it_flat = pc.list_flatten(it_col).to_numpy(zero_copy_only=False).astype(float)
        mz_base, it_base = mz_off[0], it_off[0]
        for r, (k, a, lib) in enumerate(zip(ik, ad, libs)):
            if a not in adducts or not k or k in exclude or lib in exclude_libs:
                continue
            sources.setdefault(k, set()).add(str(lib))
            g = rows.setdefault((k, a), [])
            if len(g) >= rows_per_group:
                continue
            g.append((mz_flat[mz_off[r] - mz_base:mz_off[r + 1] - mz_base], it_flat[it_off[r] - it_base:it_off[r + 1] - it_base], prec[r]))
            if k not in smiles:
                smiles[k] = smi[r].as_py()
    library = {a: dict(keys=[], spectra=[]) for a in adducts}
    for (k, a), g in tqdm(sorted(rows.items()), desc='Anchors: merge train spectra', miniters=1000, maxinterval=20):
        s = merge_spectrum(g, top)
        if s is not None:
            library[a]['keys'].append(k); library[a]['spectra'].append(s)
    return library, smiles, sources


def _sparse(spectra, width, neutral_loss=False, smear=0):
    from scipy import sparse
    r, c, v = [], [], []
    for i, (mz, w, p) in enumerate(spectra):
        b = np.rint(((p - mz) if neutral_loss else mz) * 100).astype(np.int64)
        for off in range(-smear, smear + 1):
            r.append(np.full(len(b), i)); c.append(np.clip(b + off, 0, width - 1)); v.append(w)
    if not r:
        return sparse.csr_matrix((len(spectra), width))
    return sparse.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(len(spectra), width))


def anchor_edges(queries, library, tau=0.6, min_matches=6, top_m=100, k=5, block=64, prec_ppm=None):
    """For each query molecule, its k best train structures by modified cosine (>= tau on >= min_matches),
    over the library's adducts: {m: [(key, cos, delta, q_prec, lib_prec)]}. A binned dot product preselects.
    With ``prec_ppm`` only library spectra of the same adduct whose precursor is within ppm (the same neutral
    mass) are considered, before the top_m preselection and the top k, so wrong-mass analogues never crowd out a hit."""
    from tqdm.auto import tqdm
    best = {}
    for ad, lib in library.items():
        qs = sorted(m for m in queries if ad in queries[m])
        if not qs or not lib['spectra']:
            continue
        width = 200_000
        LF = _sparse(lib['spectra'], width).T.tocsr(); LN = _sparse(lib['spectra'], width, True).T.tocsr()
        lib_prec = np.array([x[2] for x in lib['spectra']], float)
        for start in tqdm(range(0, len(qs), block), desc=f'Anchors: {ad} queries', miniters=1, maxinterval=20):
            part = qs[start:start + block]; spec = [queries[m][ad] for m in part]
            S = (_sparse(spec, width, smear=1) @ LF + _sparse(spec, width, True, smear=2) @ LN).toarray()
            for i, m in enumerate(part):
                idx = np.flatnonzero(S[i] >= tau - 1e-9)
                if prec_ppm is not None:
                    idx = idx[np.abs(lib_prec[idx] - spec[i][2]) / spec[i][2] * 1e6 <= float(prec_ppm)]
                if len(idx) > top_m:
                    idx = idx[np.lexsort((idx, -S[i][idx]))[:top_m]]
                for j in sorted(int(x) for x in idx):
                    c, n = mcos(spec[i], lib['spectra'][j])
                    if n >= min_matches and c >= tau:
                        key = lib['keys'][j]; old = best.get((m, key))
                        if old is None or c > old[0]:
                            best[(m, key)] = (c, abs(spec[i][2] - lib['spectra'][j][2]), spec[i][2], lib['spectra'][j][2])
    per = {}
    for (m, key), v in best.items():
        per.setdefault(m, []).append((key,) + v)
    return {m: sorted(v, key=lambda e: (-e[1], e[0]))[:k] for m, v in per.items()}


# --------------------------------------------------------------------------- scoring and reranking

class Fingerprints:
    def __init__(self):
        from rdkit.Chem import rdFingerprintGenerator
        _quiet(); self.gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); self.cache = {}

    def __call__(self, smiles):
        from rdkit import Chem
        if smiles not in self.cache:
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            self.cache[smiles] = self.gen.GetFingerprint(mol) if mol is not None else None
        return self.cache[smiles]

    def similarity(self, cands, evidence):
        """Per candidate: sum over evidence (smiles, weight) of weight * Tanimoto."""
        from rdkit import DataStructs
        ev = [(self(s), w) for s, w in evidence]; ev = [(f, w) for f, w in ev if f is not None]
        out = np.zeros(len(cands))
        if not ev:
            return out
        fps, ws = [f for f, _ in ev], np.array([w for _, w in ev])
        for i, c in enumerate(cands):
            f = self(c)
            if f is not None:
                out[i] = float(np.dot(DataStructs.BulkTanimotoSimilarity(f, fps), ws))
        return out


def top_evidence(lst, depth=5):
    top = list(lst[:depth])
    if not top:
        return []
    w = 1. / np.arange(1, len(top) + 1); w = w / w.sum()
    return list(zip(top, w))


def network_scores(lists, graph, fp, evidence_lists=None, lib_max=None, deltas=None, plausibility=False):
    """N-1c vote per candidate: neighbours' top 5, edge weight cos^4 (x (1 + library_max) when given,
    x 0.5 for a non-edit precursor difference when ``plausibility``)."""
    ev = lists if evidence_lists is None else evidence_lists; lib_max = lib_max or {}; out = {}
    for m, cands in lists.items():
        if not graph.get(m) or len(cands) < 2:
            continue
        s = np.zeros(len(cands))
        for nb, c in graph[m]:
            w = c ** 4 * (1. + float(lib_max.get(nb, 0.)))
            if plausibility and deltas is not None:
                d = deltas[(min(m, nb), max(m, nb))]
                w *= 1. if edit_plausible(*d) else 0.5
            s += w * fp.similarity(cands, top_evidence(ev.get(nb, [])))
        out[m] = s
    return out


def anchor_scores(lists, edges, structures, fp):
    out = {}
    for m, cands in lists.items():
        if not edges.get(m) or len(cands) < 2:
            continue
        s = np.zeros(len(cands))
        for key, c, delta, qp, lp in edges[m]:
            if key in structures:
                s += c ** 4 * (1. if edit_plausible(delta, qp, lp) else 0.5) * fp.similarity(cands, [(structures[key], 1.)])
        out[m] = s
    return out


def _z(v):
    return (v - v.mean()) / max(float(v.std()), 1e-12)


def rerank(cands, score, lam, lock1=True):
    """Sort by z(-ln rank) + lam * z(score); rank 1 kept first when lock1. Unchanged when the score is flat."""
    cands = list(cands)
    if score is None or len(cands) < 2 or np.ptp(score) <= 1e-12:
        return cands
    comb = _z(-np.log(np.arange(1, len(cands) + 1, dtype=float))) + float(lam) * _z(np.asarray(score, float))
    order = sorted(range(len(cands)), key=lambda i: (-comb[i], i))
    new = [cands[i] for i in order]
    if lock1:
        new = [cands[0]] + [c for c in new if c != cands[0]]
    return new


def dual_neutral(spectra_frame, id_col, spread_ppm=25.0):
    """Neutral mass of molecules seen as both [M+H]+ and [M-H]- (timsTOF-scaled), when the two agree."""
    out = {}
    f = spectra_frame[spectra_frame.adduct.isin(ANCHOR_ADDUCTS)]
    for m, g in f.groupby(f[id_col].astype(str), sort=True):
        pos = pd.to_numeric(g.precursor_mz[g.adduct == '[M+H]+'], errors='coerce').dropna()
        neg = pd.to_numeric(g.precursor_mz[g.adduct == '[M-H]-'], errors='coerce').dropna()
        if not len(pos) or not len(neg):
            continue
        a = (float(np.median(pos)) - PROTON) * TIMSTOF_SCALE; b = (float(np.median(neg)) + PROTON) * TIMSTOF_SCALE
        avg = (a + b) / 2
        if avg > 0 and abs(a - b) / avg * 1e6 <= spread_ppm:
            out[m] = avg
    return out


def exact_mass(smiles, cache):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    if smiles not in cache:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        cache[smiles] = float(ExactMolWt(mol)) if mol is not None else 0.
    return cache[smiles]


def mass_sync(cands, target, max_ppm, cache):
    if len(cands) < 3:
        return list(cands)
    keep, sink = [cands[0]], []
    for c in cands[1:]:
        m = exact_mass(c, cache)
        (sink if m > 0 and abs(m - target) / target * 1e6 > max_ppm else keep).append(c)
    return keep + sink


def observed_neutral(spectra_frame, id_col):
    from .analog import neutral_mass
    from .ranker_prod import ADDUCT_SHIFTS
    v = [neutral_mass(p, a, ADDUCT_SHIFTS) for p, a in zip(spectra_frame.precursor_mz, spectra_frame.adduct)]
    f = pd.DataFrame({'m': spectra_frame[id_col].astype(str).to_numpy(), 'v': v}).dropna()
    return f.groupby('m', sort=True).v.median().to_dict()


def _edit_job(job):
    from .set_families import edit_keys, plain
    smiles, name, direction = job
    _quiet()
    mol = plain(smiles)
    return edit_keys(mol, name, direction, smiles=True) if mol is not None else {}


def linked_proposals(graph, seeds, neutral, ppm=10.0, tol_da=0.005, workers=1):
    """{target: [(smiles, key, seed molecule, cos)]}: one step of a confident neighbour's leader whose exact
    mass fits the target's observed neutral mass. seeds: {molecule: leader SMILES}."""
    from .set_families import DELTAS, parallel_map
    jobs, meta = [], []
    for a, seed in sorted(seeds.items()):
        for b, c in graph.get(a, []):
            if a not in neutral or b not in neutral:
                continue
            d = neutral[b] - neutral[a]
            for name, dm in DELTAS.items():
                if abs(abs(d) - dm) <= tol_da:
                    jobs.append((seed, name, 'add' if d > 0 else 'remove')); meta.append((a, b, c))
    results = parallel_map(_edit_job, jobs, workers, 'Linked: edits of confident neighbours') if jobs else []
    cache, out = {}, {}
    for (a, b, c), products in zip(meta, results):
        for key, smi in sorted((products or {}).items()):
            if smi and abs(exact_mass(smi, cache) - neutral[b]) / neutral[b] * 1e6 <= ppm:
                out.setdefault(b, []).append((smi, key, a, c))
    return {b: sorted(v, key=lambda e: (-e[3], e[1])) for b, v in out.items()}


def insert_linked(cands, keys, proposals, slot=3, max_new=2):
    have = set(k for k in keys if k); new = list(cands); added = 0
    for smi, key, _, _ in proposals:
        if added >= max_new or key in have:
            continue
        new.insert(min(slot - 1 + added, len(new)), smi); have.add(key); added += 1
    return new[:25], added


def library_hits(edges, structures, neutral, ppm, cache):
    """Best library structure per molecule whose exact mass fits the observed neutral mass:
    {m: (key, smiles, cos)} from anchor_edges output (sorted best first)."""
    out = {}
    for m, v in edges.items():
        if m not in neutral:
            continue
        for key, c, _, _, _ in v:
            smi = structures.get(key)
            mm = exact_mass(smi, cache) if smi else 0.
            if mm > 0 and abs(mm - neutral[m]) / neutral[m] * 1e6 <= ppm:
                out[m] = (key, smi, float(c)); break
    return out


def library_search(queries, library, structures, neutral, cfg):
    """Best mass-consistent library structure per molecule: same-adduct precursor within ``lib_prec_ppm``
    before any top-k cut, then the structure's exact mass within ``lib_ppm`` of the observed neutral mass."""
    hits = anchor_edges(queries, library, float(cfg.get('lib_tau_rank2', 0.72)), int(cfg.get('lib_min_matches', 4)),
                        k=20, prec_ppm=float(cfg.get('lib_prec_ppm', 20.0)))
    return library_hits(hits, structures, neutral, float(cfg.get('lib_ppm', 15.0)), {})


def backed_seeds(lists, hits, keys_of, min_cos):
    """Confident seeds for ``linked``: a molecule's own leader, only when our library search matches that exact
    structure (same metric key) at cosine >= min_cos. A strong library score elsewhere on the list does not count."""
    seeds = {}
    for m, v in lists.items():
        h = hits.get(m)
        if v and h and h[2] >= min_cos and keys_of(v[0]) is not None and keys_of(v[0]) == (keys_of(h[1]) or h[0]):
            seeds[m] = v[0]
    return seeds


def library_overlay(cands, keys, hit, tau1, tau2):
    """Rank 1 for a strong hit (old leader to rank 2), rank 2 for a weaker one; dedupe by metric key.
    Returns the list and 'rank1', 'rank2' or ''."""
    if hit is None:
        return list(cands), ''
    key, smi, c = hit
    if c >= tau1:
        slot = 0
    elif c >= tau2:
        slot = 1
    else:
        return list(cands), ''
    at = keys.index(key) if key in keys else None
    if at is not None and at <= slot:
        return list(cands), ''
    rest = [s for i, s in enumerate(cands) if i != at]
    if at is not None:
        smi = cands[at]
    rest.insert(slot, smi)
    return rest[:25], 'rank1' if slot == 0 else 'rank2'


# --------------------------------------------------------------------------- apply on a set of lists

def apply(lists, keys_of, ctx, cfg, layers):
    """Apply the network layers in LAYERS order. ctx: dict with graph, deltas, edges, structures, lib_max,
    dual (neutral masses), neutral (observed), seeds, proposals (each optional). Returns lists, report."""
    fp = ctx.get('fp') or Fingerprints(); out = {m: list(v) for m, v in lists.items()}
    rep = {k: 0 for k in ('network', 'network_leader', 'anchors', 'mass_sync', 'library_rank1', 'library_rank2', 'linked', 'linked_added')}
    lam = float(cfg.get('net_lam', 0.35))
    if 'network' in layers:
        lib_max = ctx.get('lib_max') or {}
        s1 = network_scores(out, ctx['graph'], fp, lib_max=lib_max)
        new = {}
        for m, v in out.items():
            lock = bool(cfg.get('network_lock1', True)) or float(lib_max.get(m, 0.)) >= float(cfg.get('network_shield', 0.9))
            new[m] = rerank(v, s1.get(m), lam, lock)
        rep['network'] = sum(new[m] != out[m] for m in out); rep['network_leader'] = sum(new[m][0] != out[m][0] for m in out)
        out = new
    if 'anchors' in layers:
        s = anchor_scores(out, ctx['edges'], ctx['structures'], fp)
        new = {m: rerank(v, s.get(m), lam, True) for m, v in out.items()}
        rep['anchors'] = sum(new[m] != out[m] for m in out); out = new
    if 'mass_sync' in layers:
        cache = ctx.setdefault('mass_cache', {}); new = {}
        for m, v in out.items():
            new[m] = mass_sync(v, ctx['dual'][m], float(cfg.get('sync_ppm', 3.0)), cache) if m in ctx.get('dual', {}) else v
        rep['mass_sync'] = sum(new[m] != out[m] for m in out); out = new
    if 'library' in layers:
        new = {}
        for m, v in out.items():
            new[m], how = library_overlay(v, [keys_of(s) for s in v], ctx.get('library_hits', {}).get(m),
                                          float(cfg.get('lib_tau_rank1', 0.80)), float(cfg.get('lib_tau_rank2', 0.72)))
            if how:
                rep['library_' + how] += 1
        out = new
    if 'linked' in layers:
        new = {}
        for m, v in out.items():
            props = ctx.get('proposals', {}).get(m)
            if props:
                new[m], added = insert_linked(v, [keys_of(s) for s in v], props, int(cfg.get('linked_slot', 3)), int(cfg.get('linked_max', 2)))
                rep['linked_added'] += added
            else:
                new[m] = v
        rep['linked'] = sum(new[m] != out[m] for m in out); out = new
    rep['changed'] = sum(out[m] != lists[m] for m in lists)
    rep['leaders_changed'] = sum(bool(lists[m]) and out[m][0] != lists[m][0] for m in lists)
    rep['molecules'] = len(lists)
    return out, rep


def board_context(cfg, layers, test, lists, keys_of, train_path, lib_max, workers=1):
    """Everything the layers need on the hidden set (Kaggle board)."""
    ctx = dict(fp=Fingerprints(), lib_max=lib_max); report = {}
    spectra = None
    if 'network' in layers or 'linked' in layers:
        spectra = query_spectra(test, 'molecule_id')
        ctx['graph'], ctx['deltas'] = build_graph(spectra, float(cfg.get('net_tau', 0.6)), int(cfg.get('net_min_matches', 6)))
        report['graph_molecules'] = len(ctx['graph']); report['graph_edges'] = sum(map(len, ctx['graph'].values())) // 2
    if 'anchors' in layers or 'library' in layers or 'linked' in layers:
        q = query_spectra(test, 'molecule_id', LIBRARY_ADDUCTS)
        library, ctx['structures'], sources = library_spectra(train_path, adducts=LIBRARY_ADDUCTS)
        report['library_groups'] = {a: len(v['keys']) for a, v in library.items()}
        if 'anchors' in layers:
            ctx['edges'] = anchor_edges(q, {a: library[a] for a in ANCHOR_ADDUCTS}, float(cfg.get('net_tau', 0.6)),
                                        int(cfg.get('net_min_matches', 6)), k=int(cfg.get('anchor_k', 5)))
            report['with_anchors'] = len(ctx['edges'])
        if 'library' in layers or 'linked' in layers:
            ctx['library_hits'] = library_search(q, library, ctx['structures'], observed_neutral(test, 'molecule_id'), cfg)
            report['library_hits'] = len(ctx['library_hits'])
        del library
    if 'mass_sync' in layers:
        ctx['dual'] = dual_neutral(test, 'molecule_id'); report['dual_mode'] = len(ctx['dual'])
    if 'linked' in layers:
        neutral = observed_neutral(test, 'molecule_id')
        seeds = backed_seeds(lists, ctx['library_hits'], keys_of, float(cfg.get('linked_seed_cos', 0.80)))
        ctx['proposals'] = linked_proposals(ctx['graph'], seeds, neutral, float(cfg.get('linked_ppm', 10.0)), workers=workers)
        report['linked_seeds'] = len(seeds); report['linked_targets'] = len(ctx['proposals'])
    return ctx, report


# --------------------------------------------------------------------------- exp_152 check on the Enveda examples

def linked_check(cfg, lists, truth, key_of, graph, neutral, hits, ctx):
    """``linked`` on two groups, over simulated baseline orders. Seeds are each neighbour's simulated leader, kept
    only when our library search backs that exact structure (as on Kaggle).
    * masked: the target's answer is removed from its list (the baseline missed it entirely); counts targets
      whose answer enters the top 25 through an inserted edit (new exact answers) and the MRR it adds.
    * present: the answer stays in the list; the MRR change measures what the rank-3 insertions displace."""
    from .np_priors import _key_job, mrr
    masked_new, masked_gain, present, seeds_n, proposals_n = [], [], [], [], []
    for draw in range(int(cfg['replay_draws'])):
        r2 = np.random.default_rng(int(cfg['seed']) + 1000 + draw)
        base = simulated_lists(lists, truth, key_of, float(cfg['base_top1']), r2)
        seeds = backed_seeds(base, hits, lambda s: key_of.get(s) if s in key_of else _key_job(s), float(cfg['linked_seed_cos']))
        props = linked_proposals(graph, seeds, neutral, float(cfg['linked_ppm']), workers=int(cfg.get('workers', 1)))
        seeds_n.append(len(seeds)); proposals_n.append(sum(map(len, props.values())))
        c = dict(ctx, proposals=props)
        new, _ = apply(base, key_of.get, c, cfg, ('linked',))
        for v in new.values():
            for s in v:
                if s not in key_of:
                    key_of[s] = _key_job(s)
        present.append(mrr(new, truth, key_of) - mrr(base, truth, key_of))
        masked = {m: [s for s in v if key_of.get(s) != truth[m]] or [v[0]] for m, v in base.items()}
        new_m, _ = apply(masked, key_of.get, c, cfg, ('linked',))
        for v in new_m.values():
            for s in v:
                if s not in key_of:
                    key_of[s] = _key_job(s)
        found = [m for m, v in new_m.items() if truth[m] in [key_of.get(s) for s in v[:25]]]
        masked_new.append(len(found)); masked_gain.append(mrr(new_m, truth, key_of) - mrr(masked, truth, key_of))
    return dict(graph_edges=sum(map(len, graph.values())) // 2, seeds=float(np.mean(seeds_n)), proposals=float(np.mean(proposals_n)),
                masked=dict(new_exact_answers=float(np.mean(masked_new)), min=int(np.min(masked_new)), max=int(np.max(masked_new)),
                            mrr_gain=float(np.mean(masked_gain))),
                present=dict(mean_delta=float(np.mean(present)), min=float(np.min(present)), max=float(np.max(present))))


def simulated_lists(lists, truth, key_of, top1, rng):
    """The mock lists with the truth put at rank 1 with probability ``top1`` (the 0.481 lists' rate),
    otherwise a random order: neighbour evidence and starting order as good as the baseline's."""
    out = {}
    for m, v in lists.items():
        order = [v[i] for i in rng.permutation(len(v))]
        if rng.random() < top1:
            t = [s for s in order if key_of.get(s) == truth[m]]
            order = t[:1] + [s for s in order if s not in t[:1]]
        out[m] = order
    return out


def check(cfg, paths, out, code):
    """exp_152: the four layers on the 250 Enveda examples against same-formula decoys. The examples'
    own keys are removed from the anchor library; the network uses the examples as each other's neighbours."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from .class3_bench import finite, locate
    from .metric import smiles_to_inchikey14
    from .np_priors import ENVEDA, _key_job, auc, mock_lists, mrr
    started = time.monotonic(); out = Path(out); rng = np.random.default_rng(int(cfg['seed']))
    train_path = locate(paths.WORK, cfg['train_path']) if cfg.get('train_path') else Path(paths.TRAIN_PARQUET)
    pool_frame = pd.read_parquet(locate(paths.WORK, cfg['pool']) / 'pool.parquet', columns=['key', 'smiles', 'mass', 'formula', 'source'])
    spec = pd.read_parquet(train_path, columns=['inchikey14', 'normalized_smiles', 'ingest_lib', 'adduct', 'precursor_mz',
                                                'ms2_mzs', 'ms2_normalized_intensities'], filters=[('ingest_lib', '==', ENVEDA)])
    spec['inchikey14'] = spec.inchikey14.astype(str)
    first = spec.drop_duplicates('inchikey14').set_index('inchikey14').normalized_smiles
    rows = []
    for tk, s in first.items():
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            rows.append(dict(train_key=tk, key=smiles_to_inchikey14(s) or tk, smiles=s, mass=ExactMolWt(mol), formula=CalcMolFormula(mol)))
    cohort = pd.DataFrame(rows)
    to_key = dict(zip(cohort.train_key, cohort.key))
    spec = spec[spec.inchikey14.isin(to_key)].copy(); spec['mid'] = spec.inchikey14.map(to_key)
    lists = mock_lists(cohort, pool_frame, float(cfg['decoy_ppm']), int(cfg['max_len']), rng)
    truth = {m: m for m in lists}
    flat = sorted({s for v in lists.values() for s in v}); key_of = dict(zip(flat, [_key_job(s) for s in flat]))
    print(f'Enveda examples {len(cohort)}; with decoys {len(lists)}; candidates {len(flat):,}', flush=True)
    spectra = query_spectra(spec[spec.mid.isin(lists)], 'mid')
    graph, deltas = build_graph(spectra, float(cfg['net_tau']), int(cfg['net_min_matches']))
    # one library: train without the enveda-np-examples rows. Anchors also drop the examples' own keys
    # (they act as unseen structures); the library layer keeps them (the C1 case: same key, other spectra).
    library, structures, sources = library_spectra(train_path, adducts=LIBRARY_ADDUCTS, exclude_libs=(ENVEDA,))
    own = set(cohort.train_key) | set(cohort.key)
    q = {m: {a: s for a, s in v.items() if a in ANCHOR_ADDUCTS} for m, v in spectra.items()}
    edges = anchor_edges(q, {a: library[a] for a in ANCHOR_ADDUCTS}, float(cfg['net_tau']), int(cfg['net_min_matches']),
                         k=int(cfg['anchor_k']) + 10)
    edges = {m: [e for e in v if e[0] not in own][:int(cfg['anchor_k'])] for m, v in edges.items()}
    edges = {m: v for m, v in edges.items() if v}
    dual = dual_neutral(spec[spec.mid.isin(lists)], 'mid'); neutral = observed_neutral(spec[spec.mid.isin(lists)], 'mid')
    hits = library_search(spectra, library, structures, neutral, cfg)
    del library
    fp = Fingerprints()
    t1, t2 = float(cfg['lib_tau_rank1']), float(cfg['lib_tau_rank2'])
    tiers = {}
    for name, lo, hi in (('rank1', t1, 9.), ('rank2', t2, t1)):
        sel = {m: h for m, h in hits.items() if m in lists and lo <= h[2] < hi}
        right = {m for m, h in sel.items() if (smiles_to_inchikey14(h[1]) or h[0]) == truth[m]}
        by_source = {}
        for m, h in sel.items():
            for lib in sorted(sources.get(h[0], ())):
                b = by_source.setdefault(lib, [0, 0]); b[0] += 1; b[1] += int(m in right)
        tiers[name] = dict(n=len(sel), right=len(right), precision=len(right) / len(sel) if sel else None,
                           by_source={k: dict(n=v[0], right=v[1]) for k, v in by_source.items()})
    summary_lib = dict(tiers, molecules_with_hit=len([m for m in hits if m in lists]))
    summary = dict(molecules=len(lists), graph_molecules=len(graph), graph_edges=sum(map(len, graph.values())) // 2,
                   with_anchors=len(edges), dual_mode=len(dual))
    # separation of the vote: truth against decoys (neighbour evidence from simulated baseline lists)
    sim = simulated_lists(lists, truth, key_of, float(cfg['base_top1']), rng)
    votes = dict(network=network_scores(lists, graph, fp, evidence_lists=sim), anchors=anchor_scores(lists, edges, structures, fp))
    table = []
    for name, sc in votes.items():
        per, top = [], []
        for m, s in sc.items():
            y = np.array([key_of.get(x) == truth[m] for x in lists[m]])
            if y.any() and (~y).any() and np.ptp(s) > 0:
                per.append(auc(s, y)); top.append(bool(s[y].max() >= s[~y].max()))
            table += [dict(layer=name, molecule=m, key=key_of.get(x), truth=bool(yy), vote=float(v)) for x, yy, v in zip(lists[m], y, s)]
        per = [x for x in per if x is not None]
        boot = [float(np.mean(rng.choice(per, len(per)))) for _ in range(int(cfg['bootstrap_draws']))] if per else []
        summary[name] = dict(n=len(per), auc=float(np.mean(per)) if per else None,
                             ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))] if boot else None,
                             truth_top=float(np.mean(top)) if top else None)
    io.write_frame(out / 'exp152_votes.parquet', pd.DataFrame(table))
    cache, smiles_of = {}, dict(zip(cohort.key, cohort.smiles))
    summary['mass_sync'] = dict(truth_sunk=sum(1 for m, t in dual.items() if m in lists
                                               and abs(exact_mass(smiles_of.get(m, ''), cache) - t) / t * 1e6 > float(cfg['sync_ppm'])))
    summary['library'] = summary_lib
    ctx = dict(fp=fp, graph=graph, deltas=deltas, edges=edges, structures=structures, dual=dual, lib_max={}, library_hits=hits)
    summary['linked'] = linked_check(cfg, lists, truth, key_of, graph, neutral, hits, ctx)
    # replay each layer on simulated baseline orders (answer present in every list)
    replay = {}
    for layer in ('network', 'anchors', 'mass_sync', 'library', 'network_free', 'all'):
        use = tuple(l for l in LAYERS if l != 'linked') if layer == 'all' else (('network',) if layer == 'network_free' else (layer,))
        c = dict(cfg, network_lock1=layer != 'network_free'); deltas_ = []
        for draw in range(int(cfg['replay_draws'])):
            r2 = np.random.default_rng(int(cfg['seed']) + draw)
            base = simulated_lists(lists, truth, key_of, float(cfg['base_top1']), r2)
            new, _ = apply(base, key_of.get, ctx, c, use)
            for v in new.values():
                for s in v:
                    if s not in key_of:
                        key_of[s] = _key_job(s)
            deltas_.append(mrr(new, truth, key_of) - mrr(base, truth, key_of))
        replay[layer] = dict(mean_delta=float(np.mean(deltas_)), min=float(np.min(deltas_)), max=float(np.max(deltas_)))
    summary['replay'] = replay
    for k, v in summary.items():
        print(f'{k}: {v}', flush=True)
    bar = float(cfg['auc_bar']); passed = []
    for l in ('network', 'anchors'):
        if summary[l]['ci'] and summary[l]['ci'][0] > bar and replay[l]['mean_delta'] > 0:
            passed.append(l)
    if summary['mass_sync']['truth_sunk'] == 0 and replay['mass_sync']['mean_delta'] >= 0:
        passed.append('mass_sync')
    r1 = summary['library']['rank1']
    if r1['n'] and r1['precision'] >= float(cfg['lib_precision_bar']) and replay['library']['mean_delta'] > 0:
        passed.append('library')
    lk = summary['linked']
    if lk['masked']['new_exact_answers'] >= float(cfg['linked_min_reached']) and lk['present']['mean_delta'] >= -float(cfg['linked_max_displacement']):
        passed.append('linked')
    verdict = 'NETWORK_READY' if passed else 'NETWORK_NOT_READY'
    print(f'Layers passing the pre-registered bar: {passed}; network rank 1 free beats locked: '
          f"{replay['network_free']['mean_delta'] > replay['network']['mean_delta']}", flush=True)
    return finite(dict(verdict=verdict, layers_passed=passed, revision=REVISION, **summary,
                       network_lock1=not (replay['network_free']['mean_delta'] > replay['network']['mean_delta'] and 'network' in passed),
                       seconds=time.monotonic() - started,
                       validation='Enveda keys removed from the anchor library; decoys are same-formula pool structures and baseline '
                                  f"orders are simulated with top-1 rate {cfg['base_top1']}: an upper bound on the 0.481 lists."))
