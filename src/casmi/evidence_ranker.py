"""exp_059 (rebuild step 1, docs/REBUILD_PLAN.md): a learned evidence ranker over a deeper slate.

The 0.244 champion decides its order with two hand-set rules: one fingerprint score plus a binary
external prior, and a 3/3 interleave gated on Layer A's top similarity. exp_057 showed re-ordering
those 25 + 50 candidates by any other hand rule is worth thousandths. This module replaces the rule
with a model:

- **A deeper slate.** The ranker's top `depth` window candidates (default 100, not 25) united with
  Layer A's top `top_structs` hits, so a candidate the fingerprint score puts at rank 40 can still
  be promoted. The champion's own 25 are always a subset, so the slate never loses an answer the
  champion had.
- **Evidence features per (molecule, candidate).** Fingerprint score / z / rank / gap with and
  without the source prior, Layer A similarity / rank / gap and the molecule's top similarity,
  mass error, source, formula composition and isomer-group position, and our own bond-cut
  fragment explanation share. Every feature is available at test time; none reads the answer.
- **LightGBM LambdaRank**, one group per (molecule, scenario), trained only on held-out molecules
  the fingerprint ranker never saw (fold 4), so its scores carry no training-set inflation.

The final order is the model's, deduped by metric key, padded with the champion's order to 25.
All reciprocal ranks are on metric keys, exactly as `fusion_gate` and `rank_fusion` score them.
No hashing anywhere (rules.md §0.9).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from . import fp_ranker as fr
from . import fusion_gate as fg
from . import rank_fusion as rf
from . import ranker_prod as rp
from . import source_prior as sp

HALOGENS = ('F', 'Cl', 'Br', 'I')
ELEMENTS = ('C', 'H', 'N', 'O', 'S', 'P')
FEATURES = (
    # fingerprint ranker (the champion's channel)
    'r_score', 'r_z', 'r_gap', 'r_rank', 'r_rank_prior', 'r_pct', 'in_window', 'log_window',
    'is_external', 'mass_err_ppm',
    # Layer A
    'la_sim', 'la_rank', 'la_gap', 'la_top', 'has_la',
    # formula
    'n_C', 'n_H', 'n_N', 'n_O', 'n_S', 'n_P', 'n_hal', 'heavy', 'dbe',
    'isomer_group', 'isomer_rank',
    # own fragment evidence
    'frag_mean', 'frag_rel', 'frag_cover',
    # molecule-level context
    'n_spectra', 'query_mass', 'ion_neg',
)


# ---- per-candidate chemistry, cached by key ------------------------------------------------------

class Chemistry:
    """Formula composition per metric key, computed once (RDKit) and cached."""

    def __init__(self, smiles_of):
        self.smiles_of, self._cache = smiles_of, {}

    def __call__(self, key):
        if key not in self._cache:
            self._cache[key] = composition(self.smiles_of(key))
        return self._cache[key]


def composition(smiles):
    """Element counts, heavy atoms, double-bond equivalents and the formula string (or NaNs)."""
    out = {f'n_{e}': math.nan for e in ELEMENTS}
    out.update(n_hal=math.nan, heavy=math.nan, dbe=math.nan, formula=None)
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return out
    mol = Chem.AddHs(mol)
    counts = {}
    for atom in mol.GetAtoms():
        counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
    for e in ELEMENTS:
        out[f'n_{e}'] = float(counts.get(e, 0))
    hal = sum(counts.get(h, 0) for h in HALOGENS)
    out['n_hal'] = float(hal)
    out['heavy'] = float(sum(v for k, v in counts.items() if k != 'H'))
    # DBE = C + 1 + N/2 + P/2 - (H + X)/2 (monovalent counted with H)
    out['dbe'] = float(counts.get('C', 0) + 1 + (counts.get('N', 0) + counts.get('P', 0)) / 2
                       - (counts.get('H', 0) + hal) / 2)
    out['formula'] = ''.join(f'{k}{v}' for k, v in sorted(counts.items()))
    return out


# ---- one molecule's slate ------------------------------------------------------------------------

def ranker_window(models, rows, pool, cfg, lams, device='cpu', n=25, embedding=None):
    """The champion's ranker computation, done once, with everything the slate needs.

    Returns {'arms': {lam: champion top-n keys}, 'ids', 'score', 'mass', 'embedding'}. The arms are
    built by exactly the code path `rank_fusion.ranker_key_arms` uses, so the gate baseline here is
    the champion's (tests assert equality).
    """
    lams = sorted({float(lam) for lam in lams})
    masses = [rp.query_mass(r, cfg) for r in rows]
    masses = [m for m in masses if np.isfinite(m)]
    if not masses:
        return dict(arms={lam: [] for lam in lams}, ids=np.empty(0, dtype=np.int64), score=None,
                    mass=math.nan, embedding=None)
    mass = float(np.median(masses))
    ids = pool.window(mass, cfg['candidate_ppm'])
    score, emb = None, embedding
    if len(ids):
        emb = emb if emb is not None else rp.embed(models, rows, mass, cfg, device)
        score = fr.two_view_scores(emb[0], emb[1], pool.fps(ids))
    external = pool.frame.source.to_numpy() == 'external'
    arms = {}
    for lam in lams:
        adjusted = None if score is None else sp.apply_prior(score, external[ids], lam)
        order = rp.order_from_scores(ids, adjusted, pool, mass, n)
        arms[lam] = fg.dedupe_keys([pool.keys[i] for i in order], n)
    return dict(arms=arms, ids=np.asarray(ids), score=score, mass=mass, embedding=emb)


def _ranks(values, descending=True):
    """0-based dense-free ranks (ties broken by position) of an array."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(-values if descending else values, kind='stable')
    out = np.empty(len(values), dtype=float)
    out[order] = np.arange(len(values))
    return out


def slate_frame(window, pool, models, la_view, cfg, chem, lam, depth, top_structs, rows=None,
                evidence=None, query=None):
    """One row per slate candidate with every feature in FEATURES (plus `key`).

    `window` is `ranker_window`'s output on this scenario's pool; `la_view` is
    `fusion_gate.layer_a_view`'s `(keys, top)` plus the full `{key: sim}` dict as a third item.
    Layer A keys that are in the pool but outside the ranker window get a fingerprint score too
    (same embedding), so the model compares like with like; keys not in the pool get NaN there.
    """
    la_keys, la_top, la_scores = la_view
    ids, score, mass = window['ids'], window['score'], window['mass']
    external = pool.frame.source.to_numpy() == 'external'
    rec = {}
    if score is not None and len(ids):
        adjusted = sp.apply_prior(score, external[ids], lam)
        r_rank, r_rank_prior = _ranks(score), _ranks(adjusted)
        mu, sd = float(score.mean()), float(score.std()) or 1.0
        top = float(score.max())
        keep = np.argsort(r_rank_prior, kind='stable')[:depth]
        for j in keep:
            i = int(ids[j])
            rec[pool.keys[i]] = dict(
                r_score=float(score[j]), r_z=(float(score[j]) - mu) / sd, r_gap=top - float(score[j]),
                r_rank=float(r_rank[j]), r_rank_prior=float(r_rank_prior[j]),
                r_pct=float(r_rank_prior[j]) / max(len(ids), 1), in_window=1.0,
                is_external=float(external[i]), _pool=i)
    n_window = int(len(ids))
    la_rank = {k: float(r) for r, k in enumerate(la_keys[:top_structs])}
    # Layer A's hits and the champion's own ranker list (which pads a short window with
    # nearest-mass filler), so the slate is always a superset of the champion's candidates.
    champion = list(window['arms'].get(float(lam), [])) if window.get('arms') else []
    extra = list(dict.fromkeys(k for k in [*la_keys[:top_structs], *champion] if k not in rec))
    in_pool = [k for k in extra if k in pool.at]
    if in_pool and window['embedding'] is not None and score is not None and len(ids):
        pid = np.array([pool.at[k] for k in in_pool])
        s2 = fr.two_view_scores(window['embedding'][0], window['embedding'][1], pool.fps(pid))
        mu, sd, top = float(score.mean()), float(score.std()) or 1.0, float(score.max())
        for k, i, s in zip(in_pool, pid, s2):
            rec[k] = dict(r_score=float(s), r_z=(float(s) - mu) / sd, r_gap=top - float(s),
                          r_rank=float((score > s).sum()), r_rank_prior=math.nan, r_pct=math.nan,
                          in_window=0.0, is_external=float(external[int(i)]), _pool=int(i))
    for k in extra:
        if k not in rec:
            rec[k] = dict(r_score=math.nan, r_z=math.nan, r_gap=math.nan, r_rank=math.nan,
                          r_rank_prior=math.nan, r_pct=math.nan, in_window=0.0,
                          is_external=math.nan, _pool=None)
    if not rec:
        return pd.DataFrame(columns=['key', *FEATURES])
    ion_neg = float(any(str(getattr(r, 'ionization_mode', '')).lower().startswith('neg')
                        for r in (rows or [])))
    out = []
    for k, f in rec.items():
        i = f.pop('_pool')
        f['mass_err_ppm'] = (abs(pool.mass[i] - mass) / mass * 1e6
                             if i is not None and np.isfinite(mass) and mass > 0 else math.nan)
        sim = la_scores.get(k)
        f['la_sim'] = float(sim) if sim is not None else 0.0
        f['has_la'] = float(sim is not None)
        f['la_rank'] = la_rank.get(k, float(top_structs))
        f['la_top'] = float(la_top) if la_top is not None else 0.0
        f['la_gap'] = f['la_top'] - f['la_sim']
        c = chem(k)
        f.update({name: c[name] for name in ('n_C', 'n_H', 'n_N', 'n_O', 'n_S', 'n_P', 'n_hal',
                                              'heavy', 'dbe')})
        f['_formula'] = c['formula']
        f['log_window'] = math.log1p(n_window)
        f['n_spectra'] = float(len(rows or []))
        f['query_mass'] = mass
        f['ion_neg'] = ion_neg
        f['key'] = k
        out.append(f)
    frame = pd.DataFrame(out)
    # isomer group: candidates sharing a formula in this slate, and the rank within that group
    grp = frame.groupby('_formula', dropna=False, sort=True)
    frame['isomer_group'] = grp['key'].transform('size').astype(float)
    frame['isomer_rank'] = grp['r_score'].rank(ascending=False, method='first').fillna(0.0)
    frame['frag_mean'], frame['frag_cover'] = math.nan, math.nan
    if evidence is not None and rows:
        frag_depth, frag_la = int(cfg.get('frag_depth', 30)), int(cfg.get('frag_la_depth', 10))
        want = (frame.r_rank_prior.fillna(np.inf) < frag_depth) | (frame.la_rank < frag_la)
        for idx in frame.index[want]:
            prof = evidence.profile(query, frame.at[idx, 'key'], rows)
            ok = np.isfinite(prof)
            frame.at[idx, 'frag_cover'] = float(ok.mean()) if len(prof) else 0.0
            frame.at[idx, 'frag_mean'] = float(prof[ok].mean()) if ok.any() else math.nan
    frame['frag_rel'] = frame.frag_mean - frame.frag_mean.max()
    return frame.drop(columns=['_formula'])[['key', *FEATURES]]


# ---- training and ordering -----------------------------------------------------------------------

def group_id(key, scenario):
    """One ranking group per (molecule, scenario): 'key|scenario'."""
    return f'{key}|{scenario}'


def molecule_of(gid):
    return gid.split('|', 1)[0]


def scenario_of(gid):
    return gid.split('|', 1)[1]


def stack(slates):
    """Concatenate {group_id: (frame, answer)} into one frame with `group` and `label` columns."""
    parts = []
    for gid in sorted(slates):
        frame, answer = slates[gid]
        if len(frame):
            parts.append(frame.assign(group=str(gid), label=(frame.key == answer).astype(int)))
    return (pd.concat(parts, ignore_index=True) if parts
            else pd.DataFrame(columns=['key', *FEATURES, 'group', 'label']))


def scenario_weights(frame, shares):
    """Per-row weights so each scenario's answer-bearing groups carry its target share in total.

    Only groups that contain their answer train a LambdaRank model, and in the CV design that is
    ~95% of in-library groups but ~21% of not-in-library ones, so unweighted training is
    in-library heavy (exp_059 v1: ~770 vs ~600 groups against a 0.16 : 0.45 target). Every row of
    a group gets the group's weight; weights average 1 over groups.
    """
    if not shares:
        return None
    groups = frame.drop_duplicates('group')
    scen = groups.group.map(scenario_of)
    counts = scen.value_counts().to_dict()
    total = float(sum(shares.get(s, 0.0) for s in counts)) or 1.0
    per_group = {g: shares.get(s, 0.0) / total * len(groups) / counts[s]
                 for g, s in zip(groups.group, scen)}
    return frame.group.map(per_group).astype(float).to_numpy()


def fit(train, cfg, valid=None, features=FEATURES, shares=None):
    """LightGBM LambdaRank on groups that contain their answer. Returns the fitted booster.

    `shares` ({scenario: target share}) re-weights groups so the training mix matches the board's
    class shares (exp_059 v2). Early stopping reads ndcg@25 only: with several `eval_at` values
    LightGBM sorts them and `first_metric_only` then reads ndcg@1 (exp_059 v1 stopped at 40 trees).
    """
    import lightgbm as lgb
    features = list(features)

    def dataset(frame):
        frame = frame[frame.groupby('group').label.transform('max') > 0]
        frame = frame.sort_values(['group'], kind='stable')
        sizes = frame.groupby('group', sort=True).size().to_numpy()
        return frame, sizes

    tr, tr_sizes = dataset(train)
    params = dict(objective='lambdarank', metric='ndcg', eval_at=[25],
                  learning_rate=cfg['lgb_learning_rate'], num_leaves=cfg['lgb_num_leaves'],
                  min_data_in_leaf=cfg['lgb_min_data_in_leaf'],
                  feature_fraction=cfg['lgb_feature_fraction'],
                  bagging_fraction=cfg['lgb_bagging_fraction'], bagging_freq=1,
                  lambda_l2=cfg['lgb_lambda_l2'], lambdarank_truncation_level=25,
                  seed=cfg['seed'], deterministic=True, force_row_wise=True, num_threads=0,
                  verbose=-1)
    dtrain = lgb.Dataset(tr[features].astype(float), label=tr.label, group=tr_sizes,
                         weight=scenario_weights(tr, shares), feature_name=features,
                         free_raw_data=False)
    sets, callbacks = [dtrain], [lgb.log_evaluation(cfg.get('lgb_log_every', 100))]
    va, va_sizes = dataset(valid) if valid is not None else (None, None)
    if va is not None and len(va):
        sets.append(lgb.Dataset(va[features].astype(float), label=va.label, group=va_sizes,
                                weight=scenario_weights(va, shares), reference=dtrain))
        callbacks.append(lgb.early_stopping(cfg['lgb_early_stopping'], first_metric_only=True,
                                            verbose=True))
    return lgb.train(params, dtrain, num_boost_round=cfg['lgb_rounds'], valid_sets=sets,
                     valid_names=['train', 'valid'][:len(sets)], callbacks=callbacks)


def model_order(frame, scores, fallback, n=25):
    """Slate keys by descending model score (ties: champion prior rank, then key), padded to `n`."""
    if len(frame):
        tie = frame.r_rank_prior.fillna(np.inf).to_numpy()
        order = sorted(range(len(frame)), key=lambda i: (-float(scores[i]), tie[i], frame.key.iat[i]))
        keys = [frame.key.iat[i] for i in order]
    else:
        keys = []
    return fg.dedupe_keys(keys + list(fallback), n)


def predict_orders(booster, stacked, fallbacks, n=25, features=None):
    """{group: ordered keys} for every group in `stacked` (and every fallback-only group)."""
    out = {}
    features = list(features or booster.feature_name())
    scores = booster.predict(stacked[features].astype(float)) if len(stacked) else []
    stacked = stacked.assign(_s=scores)
    for gid, frame in stacked.groupby('group', sort=True):
        out[gid] = model_order(frame.reset_index(drop=True), frame._s.to_numpy(),
                               fallbacks.get(gid, []), n)
    for gid, fb in fallbacks.items():
        out.setdefault(gid, fg.dedupe_keys(list(fb), n))
    return out


def importance(booster):
    """Gain importance per feature, normalised to 1, largest first."""
    gain = booster.feature_importance('gain')
    total = float(gain.sum()) or 1.0
    return dict(sorted(((f, float(g) / total) for f, g in zip(booster.feature_name(), gain)),
                       key=lambda kv: -kv[1]))


def inner_split(groups, share, seed):
    """Molecule-level train/validation split of group ids (both scenarios of a molecule together)."""
    molecules = sorted({molecule_of(g) for g in groups})
    rng = np.random.default_rng(seed)
    held = set(rng.choice(molecules, size=int(round(share * len(molecules))), replace=False).tolist())
    return ([g for g in groups if molecule_of(g) not in held],
            [g for g in groups if molecule_of(g) in held])


def save_model(booster, folder, meta):
    """model.txt + evidence_ranker_meta.json (features, config, report) for the Kaggle step."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(folder / 'evidence_ranker.txt'))
    (folder / 'evidence_ranker_meta.json').write_text(json.dumps(
        dict(meta, features=list(booster.feature_name())), indent=1, default=str))
    return folder


def load_run(folder):
    """An exp_059 run folder's slates and groups, with the list columns restored.

    Lets a later notebook (exp_060) add feature columns to the same slates without recomputing
    Layer A and the ranker windows (~33 min of exp_059's 35).
    """
    folder = Path(folder)
    stacked = pd.read_parquet(folder / 'slates.parquet')
    groups = pd.read_parquet(folder / 'groups.parquet')
    for col in ('gate', 'ranker', 'layer_a'):
        groups[col] = groups[col].map(lambda s: [k for k in str(s).split(';') if k] if s is not None else [])
    la_scores = json.loads((folder / 'layer_a_scores.json').read_text())
    return stacked, groups, la_scores


def reach(slate_keys, answer):
    return answer in set(slate_keys)


def gate_order(layer_a, top, ranker, gate, n=25):
    """The champion's order, through the same function exp_057 scored it with."""
    return rf.gate_order(layer_a, top, ranker, gate, n)


# ---- evaluation shared by exp_059 v2 / exp_060 ---------------------------------------------------

BASE_ARMS = ('gate', 'ranker', 'layer_a')


def score_groups(groups, stacked, models, n=25):
    """`groups` plus one ordered-keys column and one `rr_<arm>` column per arm.

    `models` maps an arm name to a booster; each is ordered over `stacked` with the gate as its
    fallback. The champion's own lists (gate, ranker, Layer A) are scored as they are.
    """
    t = groups.reset_index(drop=True).copy()
    fb = dict(zip(t.group, t.gate))
    sub = stacked[stacked.group.isin(set(t.group))]
    for name, booster in models.items():
        orders = predict_orders(booster, sub, fb, n)
        t[name] = [orders[g] for g in t.group]
    for arm in (*models, *BASE_ARMS):
        t[f'rr_{arm}'] = [fg.reciprocal_rank(o, a, n) for o, a in zip(t[arm], t.canonical_key)]
    return t


def compare(t, new, base, weights, seed=42, draws=2000):
    """exp_059 cell 12's reading of `new` vs `base`: weighted gain, not-in-library gain, reach, rank 1."""
    g = rf.weighted_paired_gain(t[f'rr_{new}'], t[f'rr_{base}'], t.scenario, weights, seed, draws)
    g['given_reach'] = rf.given_reach(t[f'rr_{new}'], t[f'rr_{base}'], t.reach_slate)
    g['top1_changed'] = rf.changed_top1(list(t[new]), list(t[base]))
    nl = t[t.scenario == 'not_in_library']
    g['not_in_library'] = (rf.weighted_paired_gain(nl[f'rr_{new}'], nl[f'rr_{base}'], nl.scenario,
                                                   {'not_in_library': 1.0}, seed, draws)
                           if len(nl) else None)
    return g


def table(t, arms, weights):
    """(by scenario, by scenario x class, weighted) mean reciprocal ranks for printing."""
    cols = [f'rr_{a}' for a in arms]
    by = t.groupby('scenario', sort=True)[cols].mean()
    by_cls = t.groupby(['scenario', 'novelty'], sort=True)[cols].mean()
    weighted = {a: float(sum(weights[s] * by.loc[s, f'rr_{a}'] for s in by.index)) for a in arms}
    return by, by_cls, weighted


def clears(gain, bar):
    """Estimate at or above `bar` with the 95% CI above 0."""
    return bool(gain and gain.get('ci95') and gain['estimate'] >= bar and gain['ci95'][0] > 0)
