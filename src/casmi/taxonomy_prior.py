"""exp_145: a chemotaxonomy prior on the 0.481 lists (Author: J).

Natural products come from organisms, and a test set comes from a limited set of them. Rutz et al.
2019 (bioRxiv 10.1101/702308, the TIMA reweighting) added a taxonomy term to spectral-match scores
and moved top-1 annotation from 46% to 72% (SIRIUS) and from 10% to 72% (ISDB-DNP). The 0.481
pipeline has no organism term at all: it knows whether a candidate is in LOTUS (`np_lotus`, one
popularity flag), not which organisms it comes from. This module adds that term.

**The prior.** LOTUS (Zenodo 19360665, CC BY 4.0) gives, per structure, the organism families and
genera it was reported from. A *source* is a set of structures believed to come from the same
organisms as the molecules being ranked. Each source structure spreads weight 1 over its own
families, giving source counts ``s_f`` over ``n`` structures; the same over every LOTUS structure
gives the background ``p_B(f)``. The smoothed source distribution is
``p_S(f) = (s_f + A p_B(f)) / (n + A)`` and the enrichment ratio ``r(f) = p_S(f) / p_B(f)``.

A candidate's term at one level is ``log mean_{f in families(c)} r(f)``: the likelihood ratio of
"drawn from the source's organisms" against "drawn from LOTUS at large" when a compound is picked
uniformly from an organism group. Taking the mean (not the max) keeps a ubiquitous compound from
collecting a reward from every family it was ever reported in. Structures not in LOTUS score 0
(ratio 1), so the term is never a membership reward: the 0.481 pipeline already has that flag.
``T = T_family + w_genus * T_genus``, optionally floored at 0 (TIMA only rewards), capped.

**Reranking.** Within the top ``depth`` of a 0.481 list the order key is ``1 / (3 + rank) +
lambda * T`` (exp_126's rank score); rows below ``depth`` keep their places. Nothing is added to
a list and nothing leaves it.

**Sources (arms).**

* ``enveda``: the `enveda-np-examples` training structures, the host's examples of the test's own
  chemistry. Deployable as is. Every structure in an evaluation cohort is removed from the profile.
* ``library``: the molecule's own training library (other structures of it, cohort removed). A
  validation arm only: it measures the mechanism on the real 0.481 lists, which mostly come from
  libraries other than Enveda's. Not deployable (the hidden set's library is Enveda's).
* ``consensus``: the 0.481 leaders of the *other* molecules in the same set, leave-one-out.
  Transductive: it reads the hidden set together. CONFIG `host_ruling` must cite the host's answer
  before a Kaggle run may use it (idea_185).
* ``both``: enveda and consensus counts added.

**Measurements (exp_145).**

1. Information test on all `enveda-np-examples` structures in the pool, leave-one-out: does the
   enveda profile score the truth above same-formula decoys within +-ppm? AUC over truth-decoy
   pairs, macro over molecules, with bootstrap CI; also restricted to decoys that are themselves in
   LOTUS (the part the 0.481 pipeline cannot already see), and the LOTUS-membership AUC alone.
2. Replay on the exp_089 union (the actual 0.481 final lists for 512 exposed C2 molecules):
   (lambda, depth, w_genus, signed) chosen on the train and calibration roles per arm, report role
   read once, paired bootstrap against the 0.481 order, leaders gained and lost, per novelty proxy
   and per source group. Exposure caveat: the public models saw these molecules, so the 0.481 order
   is inflated here and the replay understates headroom.

**Keys (revision 2, exp_145 v2).** LOTUS keys structures by the standard InChIKey first block;
candidates are looked up by the metric key (stereo stripped, RDKit tautomer-canonical), and the two
agree for only 0.889 of LOTUS structures (exp_145 v1). Revision 2 computes the metric key of every
LOTUS structure from its 2D SMILES and indexes the table under both keys, so a metric-key lookup
finds the structure; the background still counts each LOTUS structure once.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import sprint_io as io

REVISION = 2  # 2: LOTUS also indexed by metric key (exp_145 v2)
MANIFEST = 'exp145_taxonomy.json'
TABLE = 'exp145_taxonomy_table.parquet'
ENVEDA_KEYS = 'exp145_enveda_keys.parquet'
ENVEDA = 'enveda-np-examples'
LEVELS = ('family', 'genus')
POINTER = 'workflow/class3/taxonomy.json'
ARMS = ('enveda', 'library', 'consensus', 'both')
DEPLOYABLE = ('enveda', 'consensus', 'both')
COLUMN_PATTERNS = {
    'inchikey': (r'^structure_inchikey$', r'inchikey'),
    'smiles': (r'^structure_smiles_2d$', r'^structure_smiles$', r'smiles'),
    'family': (r'^organism_taxonomy_\d*family$', r'^organism_family$'),
    'genus': (r'^organism_taxonomy_\d*genus$', r'^organism_genus$'),
}
REQUIRED = ('inchikey', 'family', 'genus')


# --------------------------------------------------------------------------- LOTUS table

def download_lotus(url, dest, chunk=1 << 20):
    """Colab only: fetch the LOTUS frozen metadata once into Drive (skipped when already there)."""
    import urllib.request
    from tqdm.auto import tqdm
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f'LOTUS already on Drive: {dest} ({dest.stat().st_size / 1e6:.1f} MB)', flush=True)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True); tmp = dest.with_name(dest.name + '.part')
    with urllib.request.urlopen(url) as response, open(tmp, 'wb') as handle:
        total = int(response.headers.get('Content-Length') or 0) or None
        with tqdm(total=total, unit='B', unit_scale=True, desc='Download LOTUS', miniters=5) as bar:
            while True:
                block = response.read(chunk)
                if not block:
                    break
                handle.write(block); bar.update(len(block))
    tmp.replace(dest)
    print(f'LOTUS downloaded to {dest} ({dest.stat().st_size / 1e6:.1f} MB)', flush=True)
    return dest


def find_columns(columns):
    """Map roles to LOTUS column names by pattern; fail with the real header if one is missing."""
    columns = [str(c) for c in columns]; out = {}
    for role, patterns in COLUMN_PATTERNS.items():
        for pattern in patterns:
            hit = [c for c in columns if re.search(pattern, c, flags=re.I)]
            if hit:
                out[role] = hit[0]; break
    missing = [r for r in REQUIRED if r not in out]
    if missing:
        raise ValueError(f'LOTUS columns for {missing} not found; header is {columns}')
    return out


def split_names(value):
    return tuple(v for v in str(value).split('|') if v) if isinstance(value, str) else ()


def clean_name(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if value and value.lower() not in ('nan', 'none', 'null', 'na') else None


def read_lotus(path, chunksize=500_000):
    """The LOTUS frozen metadata reduced to key (InChIKey first block), family, genus, smiles."""
    from tqdm.auto import tqdm
    header = pd.read_csv(path, nrows=0).columns
    cols = find_columns(header)
    use = [cols[r] for r in ('inchikey', 'smiles', 'family', 'genus') if r in cols]
    parts = []
    for chunk in tqdm(pd.read_csv(path, usecols=use, dtype=str, chunksize=chunksize), desc='Read LOTUS', miniters=1):
        f = pd.DataFrame(dict(key=chunk[cols['inchikey']].str.slice(0, 14),
                              family=chunk[cols['family']].map(clean_name), genus=chunk[cols['genus']].map(clean_name),
                              smiles=chunk[cols['smiles']] if 'smiles' in cols else None))
        parts.append(f[f.key.str.len().eq(14)])
    frame = pd.concat(parts, ignore_index=True)
    return frame, cols


def _metric_key(smiles):
    from .metric import smiles_to_inchikey14
    return smiles_to_inchikey14(smiles) if isinstance(smiles, str) and smiles else None


def metric_keys(smiles, workers=1, context='fork', chunksize=500):
    """Metric key (stereo stripped, tautomer-canonical InChIKey14) per SMILES; None if unparseable."""
    import multiprocessing as mp
    from tqdm.auto import tqdm
    smiles = list(smiles)
    desc = f'Metric keys for LOTUS ({max(int(workers), 1)} workers)'
    if int(workers) <= 1:
        return [_metric_key(s) for s in tqdm(smiles, desc=desc, miniters=5000, maxinterval=20)]
    with mp.get_context(context).Pool(int(workers)) as pool:
        return list(tqdm(pool.imap(_metric_key, smiles, chunksize=chunksize), total=len(smiles), desc=desc,
                         miniters=5000, maxinterval=20))


def add_metric_keys(table, workers=1, context='fork'):
    """The table with a ``metric_key`` column, and the agreement of metric and standard keys."""
    if 'smiles' not in table or not table.smiles.notna().any():
        return table.assign(metric_key=None), None
    table = table.copy(); table['metric_key'] = metric_keys(table.smiles, workers, context)
    parsed = table.metric_key.notna()
    agreement = dict(n=int(len(table)), parsed=int(parsed.sum()),
                     agreement=float((table.metric_key[parsed] == table.key[parsed]).mean()) if parsed.any() else None,
                     aliases=int((parsed & table.metric_key.ne(table.key)).sum()))
    return table, agreement


def build_table(frame):
    """One row per structure key: '|'-joined sorted families and genera, record count, one SMILES."""
    def join(s):
        return '|'.join(sorted({v for v in s if isinstance(v, str)}))
    g = frame.groupby('key', sort=True)
    table = pd.DataFrame(dict(family=g.family.agg(join), genus=g.genus.agg(join), records=g.size()))
    if 'smiles' in frame and frame.smiles.notna().any():
        table['smiles'] = g.smiles.first()
    return table.reset_index()


class Taxonomy:
    """Structure key -> families and genera, plus the LOTUS-wide background per level.

    With a ``metric_key`` column (revision 2) each structure is also found under its metric key; a
    metric key shared by several LOTUS structures (tautomers of one skeleton) takes the union of
    their names. The background counts each LOTUS structure once, under its own key."""

    def __init__(self, table):
        self.names = {lvl: {k: split_names(v) for k, v in zip(table.key, table[lvl]) if isinstance(v, str) and v}
                      for lvl in LEVELS}
        self.background = {}
        for lvl in LEVELS:
            c = Counter()
            for names in self.names[lvl].values():
                for n in names:
                    c[n] += 1. / len(names)
            total = sum(c.values())
            self.background[lvl] = {n: v / total for n, v in c.items()}
        self.aliases = 0
        if 'metric_key' in table:
            own = {lvl: dict(self.names[lvl]) for lvl in LEVELS}
            for key, mk in zip(table.key, table.metric_key):
                if not isinstance(mk, str) or len(mk) != 14 or mk == key:
                    continue
                self.aliases += 1
                for lvl in LEVELS:
                    names = own[lvl].get(key, ())
                    if names:
                        self.names[lvl][mk] = tuple(sorted(set(self.names[lvl].get(mk, ())) | set(names)))

    def contributions(self, key, level):
        names = self.names[level].get(key, ())
        return {n: 1. / len(names) for n in names}

    def has(self, key):
        return key in self.names['family'] or key in self.names['genus']


class Profile:
    """Source counts per level from a multiset of keys; scores with optional leave-one-out."""

    def __init__(self, tax, keys, smoothing):
        self.tax, self.A = tax, float(smoothing)
        self.counts, self.n = {}, {}
        for lvl in LEVELS:
            c, n = Counter(), 0
            for k in keys:
                contrib = tax.contributions(k, lvl)
                if contrib:
                    n += 1
                    for name, w in contrib.items():
                        c[name] += w
            self.counts[lvl], self.n[lvl] = c, n
        self.size = len(keys)

    def add(self, other):
        for lvl in LEVELS:
            self.counts[lvl] = self.counts[lvl] + other.counts[lvl]; self.n[lvl] += other.n[lvl]
        self.size += other.size
        return self

    def level_term(self, key, level, exclude=()):
        names = self.tax.names[level].get(key, ())
        if not names:
            return 0.
        bg = self.tax.background[level]; counts = self.counts[level]; n = self.n[level]
        removed = Counter()
        for e in exclude:
            contrib = self.tax.contributions(e, level)
            if contrib:
                n -= 1
                for name, w in contrib.items():
                    removed[name] += w
        ratios = []
        for name in names:
            p_b = bg.get(name, 0.)
            if p_b <= 0:
                continue
            s = max(counts.get(name, 0.) - removed.get(name, 0.), 0.)
            ratios.append((s + self.A * p_b) / (max(n, 0) + self.A) / p_b)
        return float(math.log(np.mean(ratios))) if ratios else 0.

    def terms(self, key, exclude=()):
        return tuple(self.level_term(key, lvl, exclude) for lvl in LEVELS)

    def table(self, level, top=None):
        bg = self.tax.background[level]; n = self.n[level]
        rows = [dict(level=level, name=name, source_weight=w, background=bg.get(name, 0.),
                     log_ratio=math.log((w + self.A * bg[name]) / (n + self.A) / bg[name]) if bg.get(name) else None)
                for name, w in self.counts[level].items()]
        frame = pd.DataFrame(rows, columns=['level', 'name', 'source_weight', 'background', 'log_ratio'])
        frame = frame.sort_values(['source_weight', 'name'], ascending=[False, True], kind='stable')
        return frame.head(top) if top else frame


def combine(t_family, t_genus, w_genus, signed, cap):
    t = np.asarray(t_family, float) + float(w_genus) * np.asarray(t_genus, float)
    if not signed:
        t = np.maximum(t, 0.)
    return np.clip(t, -float(cap), float(cap))


def concentration(profile, level='family', top=10):
    """Share of the source's weight in its top families, against the same share in the background."""
    c = profile.counts[level]; n = sum(c.values())
    if not n:
        return dict(top_share=None, background_share_of_same=None, families=0)
    top_names = [k for k, _ in c.most_common(top)]
    bg = profile.tax.background[level]
    return dict(top_share=float(sum(c[k] for k in top_names) / n), background_share_of_same=float(sum(bg.get(k, 0.) for k in top_names)),
                families=len(c), top=[dict(name=k, share=float(c[k] / n), background=float(bg.get(k, 0.))) for k in top_names])


# --------------------------------------------------------------------------- reranking

def rerank_order(rank, t, lam, depth, k0=3.0):
    """Order key for one list: rows within ``depth`` reranked by rank score + lambda * T."""
    rank = np.asarray(rank, float); t = np.asarray(t, float)
    inside = rank <= depth
    return np.where(inside, 10. + 1. / (k0 + rank) + float(lam) * t, 1. / (k0 + rank))


def apply_lists(lists, terms, settings):
    """Kaggle side. lists: molecule -> list of (smiles, key); terms: molecule -> list of (t_family, t_genus).

    Returns molecule -> reordered SMILES list and the number of lists whose order changed."""
    out, changed, leaders = {}, 0, 0
    for mid, items in lists.items():
        if not items:
            out[mid] = []; continue
        tf, tg = zip(*terms[mid]) if terms.get(mid) else ((0.,) * len(items), (0.,) * len(items))
        t = combine(tf, tg, settings['w_genus'], settings['signed'], settings['cap'])
        rank = np.arange(1, len(items) + 1)
        score = rerank_order(rank, t, settings['lam'], settings['depth'], settings.get('k0', 3.0))
        order = sorted(range(len(items)), key=lambda i: (-score[i], i))
        out[mid] = [items[i][0] for i in order]
        changed += order != list(range(len(items))); leaders += order[0] != 0
    return out, dict(changed=int(changed), leaders_changed=int(leaders))


def mrr_table(frame, score, answers):
    """Per-molecule reciprocal rank of the answer under ``score`` (ties by candidate key)."""
    t = pd.DataFrame(dict(molecule_id=frame.molecule_id.to_numpy(), candidate_key=frame.candidate_key.to_numpy(), score=np.asarray(score, float)))
    t = t.sort_values(['molecule_id', 'score', 'candidate_key'], ascending=[True, False, True], kind='stable')
    t['position'] = t.groupby('molecule_id', sort=True).cumcount() + 1
    hit = t[t.candidate_key.to_numpy() == t.molecule_id.map(answers).to_numpy()]
    rr = pd.Series(0., index=pd.Index(sorted(frame.molecule_id.unique()), name='molecule_id'))
    good = hit[hit.position.le(25)]
    rr.loc[good.molecule_id.to_numpy()] = 1. / good.position.to_numpy()
    return rr


# --------------------------------------------------------------------------- exp_145 measurements

def information_test(tax, enveda_keys, pool, ppm, smoothing, seed, draws):
    """Leave-one-out: enveda profile scores of each enveda structure against its same-formula decoys."""
    from tqdm.auto import tqdm
    profile = Profile(tax, enveda_keys, smoothing)
    formula = pool.frame.formula.to_numpy(); keys = pool.keys
    rows = []
    for k in tqdm(sorted(set(enveda_keys)), desc='Information test (leave one out)', miniters=10):
        if k not in pool.at:
            continue
        i = pool.at[k]; ids = pool.window(float(pool.mass[i]), ppm)
        decoys = [keys[j] for j in ids if j != i and formula[j] == formula[i]]
        if not decoys:
            continue
        truth = profile.terms(k, exclude=(k,))
        dec = [profile.terms(d, exclude=(k,)) for d in decoys]
        member = np.array([tax.has(d) for d in decoys])
        for name, w in (('family', 0.), ('family_genus', 1.)):
            t0 = truth[0] + w * truth[1]; td = np.array([d[0] + w * d[1] for d in dec])
            win = (t0 > td) + .5 * (t0 == td)
            rows.append(dict(key=k, score=name, decoys=len(decoys), lotus_decoys=int(member.sum()), truth_in_lotus=tax.has(k),
                             auc=float(win.mean()), auc_lotus=float(win[member].mean()) if member.any() and tax.has(k) else np.nan,
                             top_among_lotus=bool(tax.has(k) and member.any() and (t0 > td[member]).all()),
                             random_top_among_lotus=1. / (1 + member.sum()) if tax.has(k) and member.any() else np.nan))
        m_truth = float(tax.has(k)); m = member.astype(float)
        rows.append(dict(key=k, score='membership', decoys=len(decoys), lotus_decoys=int(member.sum()), truth_in_lotus=tax.has(k),
                         auc=float(((m_truth > m) + .5 * (m_truth == m)).mean()), auc_lotus=np.nan, top_among_lotus=False,
                         random_top_among_lotus=np.nan))
    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(seed); summary = {}
    for name, g in frame.groupby('score', sort=True):
        entry = dict(molecules=int(len(g)))
        for col in ('auc', 'auc_lotus'):
            v = g[col].dropna().to_numpy()
            if len(v):
                boot = [float(rng.choice(v, len(v)).mean()) for _ in range(draws)]
                entry[col] = float(v.mean()); entry[col + '_n'] = int(len(v)); entry[col + '_ci95'] = np.quantile(boot, [.025, .975]).tolist()
        lot = g[g.random_top_among_lotus.notna()]
        if len(lot) and name != 'membership':
            entry.update(top_among_lotus=float(lot.top_among_lotus.mean()), random_top_among_lotus=float(lot.random_top_among_lotus.mean()))
        summary[name] = entry
    return frame, summary, profile


def source_keys(train_path, cohort_keys, libraries=None):
    """Training structure keys per ingest library (standard InChIKey first block), cohort removed."""
    frame = pd.read_parquet(train_path, columns=['inchikey14', 'ingest_lib']).drop_duplicates()
    frame = frame[~frame.inchikey14.isin(set(cohort_keys))]
    if libraries is not None:
        frame = frame[frame.ingest_lib.isin(libraries)]
    return {lib: sorted(set(g.inchikey14)) for lib, g in frame.groupby('ingest_lib', sort=True)}


def arm_terms(arm, frame, queries, tax, profiles, smoothing):
    """(t_family, t_genus) per union row for one arm."""
    from tqdm.auto import tqdm
    tf = np.zeros(len(frame)); tg = np.zeros(len(frame))
    leaders = frame[frame.baseline_rank.eq(1)].set_index('molecule_id').candidate_key
    src = queries.set_index('molecule_id').source.astype(str)
    lib_cache = {}
    if arm in ('consensus', 'both'):
        consensus = Profile(tax, leaders.tolist(), smoothing)
    for mid, idx in tqdm(frame.groupby('molecule_id', sort=True).indices.items(), desc=f'{arm}: taxonomy terms', miniters=20):
        exclude = ()
        if arm == 'enveda':
            prof = profiles['enveda']
        elif arm == 'library':
            libs = tuple(sorted(s for s in src.get(mid, '').split(';') if s))
            if libs not in lib_cache:
                keys = sorted({k for lib in libs for k in profiles['libraries'].get(lib, [])})
                lib_cache[libs] = Profile(tax, keys, smoothing)
            prof = lib_cache[libs]
        elif arm == 'consensus':
            prof = consensus; exclude = (leaders[mid],) if mid in leaders.index else ()
        else:
            prof = profiles['both']; exclude = (leaders[mid],) if mid in leaders.index else ()
        for i, key in zip(idx, frame.candidate_key.to_numpy()[idx]):
            tf[i], tg[i] = prof.terms(key, exclude)
    return tf, tg


def grid_rows(cfg):
    for lam in cfg['lambda_grid']:
        for depth in cfg['depth_grid']:
            for wg in cfg['genus_grid']:
                for signed in cfg['signed_grid']:
                    if lam == 0 and (depth != cfg['depth_grid'][0] or wg != cfg['genus_grid'][0] or signed != cfg['signed_grid'][0]):
                        continue
                    yield dict(lam=float(lam), depth=int(depth), w_genus=float(wg), signed=bool(signed))


def replay(cfg, frame, queries, tax, profiles):
    """Grid on train+calibration roles per arm, report read once, against the 0.481 order."""
    from . import sprint_train as old
    from .union_reranker import baseline_table, leaders as leader_moves
    answers = queries.set_index('molecule_id').answer_key
    select_ids = set(queries.loc[queries.role.isin(cfg['select_roles']), 'molecule_id'])
    report_q = queries[queries.role.eq('report')]
    rank = frame.baseline_rank.to_numpy(float)
    base_rr = mrr_table(frame, rerank_order(rank, np.zeros(len(frame)), 0., 25), answers)
    out, grids, tables = {}, [], {}
    for arm in cfg['arms']:
        tf, tg = arm_terms(arm, frame, queries, tax, profiles, cfg['smoothing'])
        coverage = float(np.mean([tax.has(k) for k in frame.candidate_key]))
        rows = []
        for g in grid_rows(cfg):
            t = combine(tf, tg, g['w_genus'], g['signed'], cfg['cap'])
            rr = mrr_table(frame, rerank_order(rank, t, g['lam'], g['depth']), answers)
            sel = rr[rr.index.isin(select_ids)]
            rows.append(dict(arm=arm, **g, selection_mrr=float(sel.mean()), selection_delta=float(sel.mean() - base_rr[sel.index].mean())))
        grid = pd.DataFrame(rows); grids.append(grid)
        best = grid.sort_values(['selection_mrr', 'lam', 'depth', 'w_genus'], ascending=[False, True, True, True], kind='stable').iloc[0]
        chosen = dict(lam=float(best.lam), depth=int(best.depth), w_genus=float(best.w_genus), signed=bool(best.signed), cap=float(cfg['cap']))
        t = combine(tf, tg, chosen['w_genus'], chosen['signed'], chosen['cap'])
        score = rerank_order(rank, t, chosen['lam'], chosen['depth'])
        rep = frame.molecule_id.isin(set(report_q.molecule_id)).to_numpy()
        table = frame.loc[rep, ['molecule_id', 'candidate_key']].assign(score=score[rep])
        base = baseline_table(frame[rep])
        result = dict(chosen=chosen, candidate_lotus_coverage=coverage,
                      metrics=old.metrics(table, report_q), baseline=old.metrics(base, report_q),
                      paired=old.paired(table, base, report_q, cfg['seed'], cfg['bootstrap_draws']),
                      leaders=leader_moves(table, base, report_q))
        per_source = {}
        is_enveda = report_q.source.astype(str).str.contains(ENVEDA, regex=False)
        for name, part in (('enveda', report_q[is_enveda]), ('other', report_q[~is_enveda])):
            if len(part):
                per_source[name] = dict(n=int(len(part)), delta=old.paired(table, base, part, cfg['seed'], cfg['bootstrap_draws']))
        result['per_source'] = per_source
        result['verdict'] = verdict(result['paired'])
        out[arm] = result; tables[arm] = table
    return out, pd.concat(grids, ignore_index=True), tables


def verdict(paired):
    lo = paired['ci95'][0]
    return 'SUPPORTED' if lo > 0 else ('WEAK_POSITIVE' if paired['delta'] > 0 else 'NOT_SUPPORTED')


# --------------------------------------------------------------------------- package

def validate_package(folder):
    folder = Path(folder); manifest = io.read_json(folder / MANIFEST)
    if manifest.get('complete') is not True or manifest.get('revision') != REVISION:
        raise ValueError(f'Incomplete taxonomy package or another revision (need {REVISION})')
    for name in (TABLE, ENVEDA_KEYS):
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    if not {'smoothing', 'settings'} <= set(manifest):
        raise ValueError('Taxonomy manifest lacks smoothing or settings')
    import pyarrow.parquet as pq
    if 'metric_key' not in pq.read_schema(folder / TABLE).names:
        raise ValueError('Taxonomy table lacks metric_key (revision 2 indexes LOTUS by metric key)')
    return manifest


def load_package(folder):
    """Manifest, Taxonomy and the enveda profile from a published package."""
    manifest = validate_package(folder); folder = Path(folder)
    tax = Taxonomy(pd.read_parquet(folder / TABLE))
    keys = pd.read_parquet(folder / ENVEDA_KEYS).key.tolist()
    return manifest, tax, Profile(tax, keys, manifest['smoothing'])


def unpack(source, work):
    """Find the attached package folder (the manifest's parent) under an input root."""
    hits = sorted(Path(source).rglob(MANIFEST))
    if len(hits) != 1:
        raise FileNotFoundError(f'Expected one {MANIFEST} under {source}, found {len(hits)}')
    return hits[0].parent


def run(cfg, paths, out, code):
    """exp_145 end to end: LOTUS table, enveda profile, information test, replay, package."""
    from . import post079_data as data, sprint_data as sd
    from .class3_bench import finite, locate
    started = time.monotonic(); out = Path(out)
    union = data.require_files(data.upstream(cfg, paths, 'union'), ('queries.parquet', 'features.parquet'), 'union_run')
    lotus_path = locate(paths.WORK, cfg['lotus_path'])
    if not lotus_path.is_file():
        raise FileNotFoundError(f'LOTUS metadata not at {lotus_path}; the download cell writes it there')
    frame, columns = read_lotus(lotus_path, cfg['lotus_chunksize'])
    table = build_table(frame)
    print(f'LOTUS: {len(frame):,} structure-organism rows, {len(table):,} structures; columns {columns}', flush=True)
    del frame
    if 'smiles' not in columns:
        raise ValueError('Revision 2 needs the LOTUS 2D SMILES column to key structures by metric key')
    table, agreement = add_metric_keys(table, cfg['key_workers'])
    print('Metric key vs standard InChIKey14 over all LOTUS structures:', agreement, flush=True)
    tax = Taxonomy(table)
    print(f'Taxonomy indexed under {tax.aliases:,} extra metric keys', flush=True)
    train_path = locate(paths.WORK, cfg['train_path']) if cfg.get('train_path') else Path(paths.TRAIN_PARQUET)
    train = pd.read_parquet(train_path, columns=['inchikey14', 'ingest_lib'])
    enveda_all = sorted(set(train.loc[train.ingest_lib.eq(ENVEDA), 'inchikey14']))
    del train
    pool = sd.Pool(locate(paths.WORK, cfg['pool']))
    info_frame, info, enveda_profile = information_test(tax, enveda_all, pool, cfg['info_ppm'], cfg['smoothing'], cfg['seed'], cfg['bootstrap_draws'])
    io.write_frame(out / 'exp145_information_test.parquet', info_frame)
    conc = concentration(enveda_profile)
    print(f'Enveda profile: {len(enveda_all)} structures, {enveda_profile.n["family"]} with a LOTUS family; '
          f'top-10 family share {conc["top_share"]} vs background {conc["background_share_of_same"]}', flush=True)
    for name, entry in info.items():
        print(f'INFORMATION {name}: {entry}', flush=True)
    q = pd.read_parquet(union / 'queries.parquet'); f = pd.read_parquet(union / 'features.parquet', columns=['molecule_id', 'candidate_key', 'baseline_rank'])
    f = f[f.baseline_rank.gt(0)].reset_index(drop=True)
    cohort = set(q.answer_key)
    profile_keys = [k for k in enveda_all if k not in cohort]
    profiles = dict(enveda=Profile(tax, profile_keys, cfg['smoothing']))
    if 'library' in cfg['arms']:
        profiles['libraries'] = source_keys(train_path, cohort)
    if 'both' in cfg['arms']:
        leaders = f[f.baseline_rank.eq(1)].candidate_key.tolist()
        profiles['both'] = Profile(tax, profile_keys, cfg['smoothing']).add(Profile(tax, leaders, cfg['smoothing']))
    print(f'Replay on {union}: {q.molecule_id.nunique()} molecules, {len(f)} rows of the 0.481 lists; roles {q.role.value_counts().to_dict()}; '
          f'enveda cohort molecules {int(q.source.astype(str).str.contains(ENVEDA, regex=False).sum())}', flush=True)
    results, grid, tables = replay(cfg, f, q, tax, profiles)
    io.write_frame(out / 'exp145_replay_grid.parquet', grid)
    for arm, scored in tables.items():
        io.write_frame(out / f'exp145_{arm}_report_scores.parquet', scored)
    for arm, r in results.items():
        print(f"ARM {arm}: chosen {r['chosen']}; report MRR {r['metrics']['all']['mrr25']:.4f} vs 0.481 order {r['baseline']['all']['mrr25']:.4f}, "
              f"delta {r['paired']['delta']:+.4f} CI {np.round(r['paired']['ci95'], 4).tolist()}, leaders +{r['leaders']['gained']}/-{r['leaders']['lost']} "
              f"-> {r['verdict']}", flush=True)
        for c in ('C1', 'C2', 'C3'):
            print(f"   {c}: n={r['metrics'][c]['n']} MRR {r['metrics'][c]['mrr25']} (0.481 order {r['baseline'][c]['mrr25']})")
        for name, part in r['per_source'].items():
            print(f"   source {name}: n={part['n']} delta {part['delta']['delta']:+.4f} CI {np.round(part['delta']['ci95'], 4).tolist()}")
    folder = out / 'package'; folder.mkdir(parents=True, exist_ok=True)
    io.write_frame(folder / TABLE, table[['key', 'metric_key', 'family', 'genus', 'records']])
    io.write_frame(folder / ENVEDA_KEYS, pd.DataFrame(dict(key=enveda_all)))
    settings = {arm: results[arm]['chosen'] for arm in results if arm in DEPLOYABLE}
    io.write_frame(out / 'exp145_enveda_profile.parquet', pd.concat([enveda_profile.table(lvl) for lvl in LEVELS], ignore_index=True))
    manifest = finite(dict(complete=True, revision=REVISION, rdkit='2026.03.3', levels=list(LEVELS), smoothing=cfg['smoothing'],
                           settings=settings, lotus=dict(url=cfg['lotus_url'], record=cfg['lotus_record'], licence='CC BY 4.0', columns=columns,
                                                         structures=len(table), key='standard InChIKey first block, also indexed by metric key',
                                                         key_agreement=agreement, metric_key_aliases=tax.aliases),
                           enveda_structures=len(enveda_all), information=info, concentration=conc,
                           replay={a: dict(verdict=r['verdict'], delta=r['paired']['delta'], ci95=r['paired']['ci95'], leaders=r['leaders'])
                                   for a, r in results.items()},
                           attribution='LOTUS (Rutz et al. 2022, eLife 11:e70780), Zenodo record ' + str(cfg['lotus_record']) + ', CC BY 4.0',
                           code=code))
    io.write_json(folder / MANIFEST, manifest)
    validate_package(folder)
    publication = dict(verdict='NOT_PUBLISHED')
    if cfg['publish']:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate(); owner = api.get_config_value('username')
        publication = io.publish(folder, f'{owner}/{cfg["package_dataset"]}', 'CASMI26 exp145 taxonomy prior')
    io.write_json(out / 'exp145_publication.json', publication)
    io.write_json(locate(paths.WORK, POINTER), dict(run=str(out.resolve()), package=str(folder.resolve())))
    informative = info.get('family_genus', {}).get('auc_lotus_ci95', [0, 0])[0] > cfg['info_auc_bar']
    replay_verdicts = {a: r['verdict'] for a, r in results.items()}
    overall = ('INFORMATIVE' if informative else 'NOT_INFORMATIVE') + '; replay ' + ', '.join(f'{a} {v}' for a, v in replay_verdicts.items())
    return finite(dict(verdict=overall, revision=REVISION, information=info, concentration=conc, replay=results, settings=settings,
                       lotus_structures=len(table), key_agreement=agreement, enveda_structures=len(enveda_all), union_run=str(union),
                       package=str(folder), publication=publication, seconds=time.monotonic() - started,
                       validation='Replay cohort is exposed C2 development evidence (0.481 order inflated); '
                                  'the hidden-set read is exp_147.'))
