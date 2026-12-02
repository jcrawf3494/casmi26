"""exp_150/151: three structure priors after the 0.481 lists, our own code trained at run time (Author: J).

Ideas read from the public 0.495-0.509 notebook line (APRIOR, NPX, E180X); this is our own implementation,
trained only on the competition train parquet and our registered pool, with no other team's files.

* **APRIOR (adduct pattern).** enveda-180 was recorded on the hidden test's timsTOF campaign. For each of
  ``ADDUCTS`` a classifier learns from structure whether a molecule is recorded with that adduct. A
  candidate scores the log-likelihood of the adducts its test molecule shows, relative to the leader:
  ``aprior_mode='observed'`` rewards observed adducts only (a missing ion may only mean that spectrum was
  not collected), ``'full'`` also penalizes predicted adducts that are missing (Bernoulli). Ranks 2-25 are
  reordered by ``-1.5 ln(rank) + aprior_lam * ll`` and rank 1 never moves.
* **NPX (natural-product likeness).** One classifier separates COCONUT structures (the registered
  `casmi26-coconut-pool` table, not the union pool's source column, which keeps the competition row when a
  structure is in both) from enveda-180 structures not in COCONUT. Ranks 2-25 are reordered by
  ``-1.5 ln(rank) + npx_lam * clip(logit p, -4, 4)``. A leader swap exists behind ``npx_leader_swap``
  (default off): leader p < ``npx_leader_p``, not in COCONUT, and a COCONUT p > ``npx_swap_p`` in ranks 2-5.
* **E180X (synthetic demotion).** Candidates whose metric key is an enveda-180 structure not in COCONUT
  sink to the end of the list in their own order, rank 1 included. The set is the deployment set in
  every check: holding examples out of the fits never removes them from it.

``check`` (exp_150, Colab CPU) has two parts. (1) On the 250 ``enveda-np-examples`` against same-formula
pool decoys: AUC per layer and how many true answers the E180X set would sink. (2) The deployment
question, on the archived 0.481 lists of the exp_089 union (exposed molecules, a transfer check): each
rule replayed on the frozen lists with rank 1 fixed, molecules helped and hurt, paired MRR@25, and for
E180X the correct leaders it would bury. ``apply`` is what exp_151 runs on Kaggle.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import sprint_io as io

REVISION = 2
E180 = 'enveda-180'
ENVEDA = 'enveda-np-examples'
ADDUCTS = ('[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+')
LAYERS = ('aprior', 'npx', 'e180x')
SMARTS = {
    'carboxylic_acid': '[CX3](=O)[OX2H1]', 'phenol': 'c[OX2H1]', 'aliphatic_oh': '[CX4][OX2H1]',
    'sulfonic_sulfate': '[SX4](=O)(=O)[OX2H1,OX1-]', 'phosphate': 'P(=O)([OX2H1,OX1-])',
    'primary_amine': '[NX3;H2;!$(NC=O)][#6]', 'secondary_amine': '[NX3;H1;!$(NC=O)]([#6])[#6]',
    'tertiary_amine': '[NX3;H0;!$(NC=O);!$(N-a)]([#6])([#6])[#6]', 'aniline': '[NX3;!$(NC=O)]a',
    'pyridine_n': '[nX2]', 'pyrrole_nh': '[nH]', 'imidazole': 'c1cnc[nH]1', 'guanidine': 'NC(=N)N',
    'amide': '[NX3][CX3]=O', 'ester': '[#6][CX3](=O)[OX2][#6]', 'lactone': '[#6;R][CX3;R](=O)[OX2;R]',
    'ketone': '[#6][CX3](=O)[#6]', 'aldehyde': '[CX3H1](=O)[#6]', 'nitro': '[NX3+](=O)[O-]',
    'quaternary_n': '[NX4+]', 'catechol': 'c([OX2H1])c[OX2H1]', 'glycoside': '[OX2;R][CX4;R][OX2;!R]',
    'enol_dicarbonyl': 'O=CC=C[OX2H1]', 'halogen': '[F,Cl,Br,I]', 'thiol': '[SX2H1]', 'nitrile': 'C#N',
}
_PATTERNS = {}
_GEN = {}


def _quiet():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')


def _patterns():
    from rdkit import Chem
    if not _PATTERNS:
        _PATTERNS.update({k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()})
    return _PATTERNS


def n_features(bits):
    return int(bits) + len(SMARTS) + 14


def featurize_one(job):
    """Morgan count bits, group counts and descriptors for one SMILES; None when it will not parse."""
    smiles, bits = job
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
    _quiet()
    mol = Chem.MolFromSmiles(str(smiles)) if smiles else None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    if bits not in _GEN:
        _GEN[bits] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=int(bits))
    fp = np.minimum(_GEN[bits].GetCountFingerprintAsNumPy(mol), 255).astype(np.float32)
    groups = [len(mol.GetSubstructMatches(p)) for p in _patterns().values()]
    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    stereo = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False))
    desc = [Descriptors.ExactMolWt(mol), Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol),
            rdMolDescriptors.CalcNumHBD(mol), rdMolDescriptors.CalcNumHBA(mol), rdMolDescriptors.CalcNumRings(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol), rdMolDescriptors.CalcFractionCSP3(mol),
            atoms.count('N'), atoms.count('O'), atoms.count('S'), atoms.count('P'), stereo,
            sum(a.GetFormalCharge() for a in mol.GetAtoms())]
    return np.concatenate([fp, np.asarray(groups + desc, np.float32)])


def featurize(smiles, bits=1024, workers=1, desc='Structure features'):
    """Feature matrix and a mask of the rows that parsed (unparsed rows are zeros)."""
    from .set_families import parallel_map
    rows = parallel_map(featurize_one, [(s, bits) for s in smiles], workers, desc)
    mask = np.array([r is not None for r in rows], bool)
    out = np.zeros((len(rows), n_features(bits)), np.float32)
    for i, r in enumerate(rows):
        if r is not None:
            out[i] = r
    return out, mask


# --------------------------------------------------------------------------- training data

def read_train(train_path):
    """One row per training structure: key, smiles, libraries, enveda-180 adduct set."""
    frame = pd.read_parquet(train_path, columns=['inchikey14', 'normalized_smiles', 'ingest_lib', 'adduct'])
    frame['inchikey14'] = frame.inchikey14.astype(str)
    smiles = frame.groupby('inchikey14', sort=True).normalized_smiles.first()
    libs = frame.groupby('inchikey14', sort=True).ingest_lib.agg(lambda s: frozenset(s.astype(str)))
    e180 = frame[frame.ingest_lib == E180]
    adducts = e180.groupby('inchikey14', sort=True).adduct.agg(lambda s: frozenset(s.astype(str)))
    out = pd.DataFrame(dict(key=smiles.index, smiles=smiles.values, libs=libs.reindex(smiles.index).values))
    out['e180_adducts'] = out.key.map(adducts)
    return out


def coconut_table(path):
    """COCONUT membership from the registered pool table (`canonical_key` is the metric key): key, smiles."""
    f = pd.read_parquet(path, columns=['canonical_key', 'smiles']).rename(columns={'canonical_key': 'key'})
    f = f[f.key.notna() & f.smiles.notna()]
    f['key'] = f.key.astype(str)
    return f.drop_duplicates('key').reset_index(drop=True)


class Priors:
    """The three fitted layers: adduct classifiers, the NP classifier, and the E180X key set."""

    def __init__(self, cfg, train, coconut, exclude=()):
        """coconut: frame (key, smiles) from `coconut_table`. ``exclude`` keys (train or metric) are left out of
        the fits only; the E180X set is always the full deployment set."""
        from sklearn.ensemble import HistGradientBoostingClassifier
        from .set_families import parallel_map
        started = time.monotonic(); rng = np.random.default_rng(int(cfg['seed']))
        self.cfg = cfg; self.bits = int(cfg['fp_bits']); workers = cfg.get('workers', 1)
        exclude = set(exclude)
        self.coconut = set(coconut.key.astype(str))
        e180_all = train[train.e180_adducts.notna()].copy()
        e180_all['metric_key'] = parallel_map(_key_job, list(e180_all.smiles), workers, 'Metric keys of enveda-180 structures')
        e180_all['metric_key'] = e180_all.metric_key.fillna(e180_all.key)
        self.e180x = set(e180_all.metric_key) - self.coconut
        e180 = e180_all[~e180_all.key.isin(exclude) & ~e180_all.metric_key.isin(exclude)]
        self.report = dict(e180_structures=int(len(e180_all)), e180_in_coconut=int(e180_all.metric_key.isin(self.coconut).sum()),
                           coconut=len(self.coconut), e180x_keys=len(self.e180x), excluded_from_fits=len(exclude))
        # APRIOR: which adducts an enveda-180 structure is recorded with
        a = e180.iloc[rng.permutation(len(e180))[:int(cfg['aprior_train'])]]
        xa, ma = featurize(a.smiles, self.bits, workers, 'APRIOR features (enveda-180)')
        a = a[ma]; xa = xa[ma]
        self.adduct_models, rates = {}, {}
        for add in ADDUCTS:
            y = np.array([add in s for s in a.e180_adducts], int)
            rates[add] = float(y.mean())
            if 0 < y.sum() < len(y):
                m = HistGradientBoostingClassifier(max_iter=int(cfg['gbm_rounds']), learning_rate=0.1,
                                                   random_state=int(cfg['seed']), early_stopping=False,
                                                   min_samples_leaf=int(cfg.get('min_leaf', 20)))
                self.adduct_models[add] = m.fit(xa, y)
        self.report['aprior'] = dict(train=int(len(a)), label_rates=rates, models=sorted(self.adduct_models))
        # NPX: COCONUT (natural products) against enveda-180 not in COCONUT (synthetic)
        pos = coconut[~coconut.key.isin(exclude)]
        neg = e180[e180.metric_key.isin(self.e180x)]
        n = int(cfg['npx_train_per_class'])
        pos = pos.iloc[rng.permutation(len(pos))[:n]]; neg = neg.iloc[rng.permutation(len(neg))[:n]]
        xs, ms = featurize(list(pos.smiles) + list(neg.smiles), self.bits, workers, 'NPX features (COCONUT vs enveda-180)')
        y = np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)][ms]; xs = xs[ms]
        order = rng.permutation(len(y)); hold = order[:int(cfg['npx_holdout'])]; fit = order[int(cfg['npx_holdout']):]
        m = HistGradientBoostingClassifier(max_iter=int(cfg['gbm_rounds']), learning_rate=0.1, random_state=int(cfg['seed']),
                                           early_stopping=False, min_samples_leaf=int(cfg.get('min_leaf', 20)))
        self.np_model = m.fit(xs[fit], y[fit])
        self.report['npx'] = dict(positives=int(len(pos)), negatives=int(len(neg)),
                                  holdout_auc=auc(self.np_model.predict_proba(xs[hold])[:, 1], y[hold]))
        self.report['fit_seconds'] = time.monotonic() - started

    def score(self, smiles, workers=1):
        """Per SMILES: adduct probabilities (n x 4, nan when no model) and p(natural product)."""
        x, mask = featurize(smiles, self.bits, workers, 'Candidate features')
        p = np.full((len(smiles), len(ADDUCTS)), np.nan)
        for j, add in enumerate(ADDUCTS):
            if add in self.adduct_models and mask.any():
                p[mask, j] = self.adduct_models[add].predict_proba(x[mask])[:, 1]
        pnp = np.full(len(smiles), np.nan)
        if mask.any():
            pnp[mask] = self.np_model.predict_proba(x[mask])[:, 1]
        return p, pnp


def auc(score, y):
    score = np.asarray(score, float); y = np.asarray(y, int)
    pos, neg = score[y == 1], score[y == 0]
    if not len(pos) or not len(neg):
        return None
    order = np.argsort(np.r_[pos, neg], kind='mergesort'); ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    allv = np.r_[pos, neg]
    for v in np.unique(allv):  # average ties
        idx = allv == v
        ranks[idx] = ranks[idx].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def adduct_ll(p, observed, eps=1e-4, mode='full'):
    """Log-likelihood of the observed adduct set under each row of p (adducts with no model skipped).
    'full': Bernoulli, missing adducts penalized; 'observed': observed adducts only."""
    p = np.clip(p, eps, 1 - eps); y = np.array([a in observed for a in ADDUCTS], float)
    ll = y * np.log(p) + ((1 - y) * np.log(1 - p) if mode == 'full' else 0.)
    return np.nansum(np.where(np.isnan(p), 0., ll), axis=1)


# --------------------------------------------------------------------------- the reorder rules

def reorder_tail(n, bonus, lock=1):
    """New order of n items: the first ``lock`` stay; the rest by -1.5 ln(rank) + bonus (stable)."""
    head = list(range(min(lock, n)))
    tail = sorted(range(len(head), n), key=lambda i: (-(-1.5 * math.log(i + 1) + float(bonus[i])), i))
    return head + tail


def apply_one(smiles, keys, p_add, p_np, observed, priors, cfg, layers):
    """One list through the chosen layers in order APRIOR, NPX, E180X; returns the new SMILES order and moves."""
    idx = list(range(len(smiles))); moves = {}
    if 'aprior' in layers and observed & set(ADDUCTS) and np.isfinite(p_add).any():
        ll = adduct_ll(p_add[idx], observed, mode=cfg.get('aprior_mode', 'observed'))
        ll = ll - ll[0]
        order = reorder_tail(len(idx), float(cfg['aprior_lam']) * np.clip(ll, -float(cfg['clip']), float(cfg['clip'])))
        moves['aprior'] = order != list(range(len(idx))); idx = [idx[i] for i in order]
    if 'npx' in layers:
        pn = np.nan_to_num(p_np[idx], nan=0.5)
        logit = np.clip(np.log(np.clip(pn, 1e-6, 1 - 1e-6) / np.clip(1 - pn, 1e-6, 1)), -4, 4)
        order = reorder_tail(len(idx), float(cfg['npx_lam']) * logit)
        new = [idx[i] for i in order]
        lead = new[0]
        if cfg.get('npx_leader_swap') and np.isfinite(p_np[lead]) and p_np[lead] < float(cfg['npx_leader_p']) and keys[lead] not in priors.coconut:
            for j in range(1, min(5, len(new))):
                c = new[j]
                if keys[c] in priors.coconut and np.isfinite(p_np[c]) and p_np[c] > float(cfg['npx_swap_p']):
                    new = [c] + [i for i in new if i != c]
                    moves['npx_leader'] = True
                    break
        moves['npx'] = new != idx; idx = new
    if 'e180x' in layers:
        sink = [i for i in idx if keys[i] in priors.e180x]
        if sink:
            new = [i for i in idx if keys[i] not in priors.e180x] + sink
            moves['e180x'] = new != idx; moves['e180x_leader'] = new[0] != idx[0]; idx = new
    return [smiles[i] for i in idx], moves


def apply(lists, observed, priors, cfg, layers):
    """lists: molecule -> SMILES list. observed: molecule -> set of adducts. Returns new lists and a report."""
    from .set_families import parallel_map
    from .metric import smiles_to_inchikey14
    mids = sorted(lists); flat = [s for m in mids for s in lists[m]]
    keys = parallel_map(_key_job, flat, cfg.get('workers', 1), 'Metric keys of every candidate')
    p_add, p_np = priors.score(flat, cfg.get('workers', 1))
    out, counts, pos = {}, {k: 0 for k in ('aprior', 'npx', 'npx_leader', 'e180x', 'e180x_leader', 'changed', 'leaders_changed')}, 0
    for m in mids:
        n = len(lists[m]); sl = slice(pos, pos + n); pos += n
        new, moves = apply_one(list(lists[m]), keys[sl], p_add[sl], p_np[sl], observed.get(m, set()), priors, cfg, layers)
        for k, v in moves.items():
            counts[k] += int(bool(v))
        counts['changed'] += int(new != list(lists[m])); counts['leaders_changed'] += int(bool(new) and new[0] != lists[m][0])
        out[m] = new
    return out, dict(layers=list(layers), molecules=len(mids), **counts)


def _key_job(smiles):
    from .metric import smiles_to_inchikey14
    try:
        return smiles_to_inchikey14(smiles)
    except Exception:
        return None


# --------------------------------------------------------------------------- exp_150 check

def observed_adducts(spectra_frame, id_col):
    return spectra_frame.groupby(id_col, sort=True).adduct.agg(lambda s: set(s.astype(str))).to_dict()


def mock_lists(cohort, pool_frame, ppm, max_len, rng):
    """Per Enveda example: the truth plus same-formula pool decoys within ppm, in a random order (at most max_len)."""
    pf = pool_frame.sort_values('mass').reset_index(drop=True); mass = pf.mass.to_numpy()
    lists = {}
    for r in cohort.itertuples(index=False):
        lo, hi = np.searchsorted(mass, r.mass * (1 - ppm * 1e-6)), np.searchsorted(mass, r.mass * (1 + ppm * 1e-6), 'right')
        window = pf.iloc[lo:hi]; window = window[(window.formula == r.formula) & (window.key != r.key)]
        if not len(window):
            continue
        decoys = list(window.smiles.iloc[rng.permutation(len(window))[:max_len - 1]])
        items = [r.smiles] + decoys
        lists[r.key] = [items[i] for i in rng.permutation(len(items))]
    return lists


def mrr(lists, truth_keys, key_of):
    rr = []
    for m, smiles in lists.items():
        ks = [key_of.get(s) for s in smiles]
        rr.append(1. / (ks.index(truth_keys[m]) + 1) if truth_keys[m] in ks and ks.index(truth_keys[m]) < 25 else 0.)
    return float(np.mean(rr)) if rr else None


def _bootstrap_auc(groups, col, rng, draws):
    per = [auc(g[col], g.truth) for _, g in groups if g.truth.any() and (~g.truth).any()]
    per = [x for x in per if x is not None]
    boot = [float(np.mean(rng.choice(per, len(per)))) for _ in range(int(draws))] if per else []
    top = [bool(g.loc[g.truth, col].max() >= g.loc[~g.truth, col].max()) for _, g in groups if g.truth.any() and (~g.truth).any()]
    return dict(n=len(per), auc=float(np.mean(per)) if per else None,
                ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))] if boot else None,
                truth_top=float(np.mean(top)) if top else None)


def enveda_information(cfg, cohort, obs, pool_frame, priors, rng):
    """Part 1: on the Enveda examples, does each signal separate the truth from same-formula decoys?"""
    lists = mock_lists(cohort, pool_frame, float(cfg['decoy_ppm']), int(cfg['max_len']), rng)
    flat = sorted({s for v in lists.values() for s in v})
    keys = dict(zip(flat, [_key_job(s) for s in flat]))
    p_add, p_np = priors.score(flat, cfg.get('workers', 1)); at = {s: i for i, s in enumerate(flat)}
    rows = []
    for m, smiles in lists.items():
        for s in smiles:
            i = at[s]; o = obs.get(m) or set()
            rows.append(dict(molecule=m, key=keys[s], truth=keys[s] == m,
                             ll_full=float(adduct_ll(p_add[i:i + 1], o, mode='full')[0]),
                             ll_observed=float(adduct_ll(p_add[i:i + 1], o, mode='observed')[0]),
                             p_np=float(p_np[i]), e180x=keys[s] in priors.e180x, coconut=keys[s] in priors.coconut))
    table = pd.DataFrame(rows); groups = table.groupby('molecule', sort=True)
    info = dict(molecules=len(lists), candidates=int(len(table)))
    for name, col in (('aprior_full', 'll_full'), ('aprior_observed', 'll_observed'), ('npx', 'p_np')):
        info[name] = _bootstrap_auc(groups, col, rng, cfg['bootstrap_draws'])
    truths = set(cohort.key)
    info['e180x'] = dict(true_answers_in_set=len(truths & priors.e180x), of=len(truths),
                         decoys_in_set_share=float(table.loc[~table.truth, 'e180x'].mean()) if (~table.truth).any() else None)
    return info, table


VARIANTS = {'aprior_observed': (('aprior',), dict(aprior_mode='observed')), 'aprior_full': (('aprior',), dict(aprior_mode='full')),
            'npx': (('npx',), {}), 'e180x': (('e180x',), {})}


def frozen_lists(union):
    """The archived 0.481 lists of the exp_089 union: molecule -> [(key, smiles)] in baseline order, and queries."""
    f = pd.read_parquet(Path(union) / 'features.parquet', columns=['molecule_id', 'candidate_key', 'smiles', 'baseline_rank'])
    f = f[f.baseline_rank.gt(0)].sort_values(['molecule_id', 'baseline_rank', 'candidate_key'], kind='stable')
    lists = {m: list(zip(g.candidate_key.astype(str), g.smiles.astype(str)))[:25] for m, g in f.groupby('molecule_id', sort=True)}
    return lists, pd.read_parquet(Path(union) / 'queries.parquet')


def _table(lists):
    rows = [dict(molecule_id=m, candidate_key=k, score=1. / (3 + i)) for m, v in lists.items() for i, k in enumerate(v)]
    return pd.DataFrame(rows, columns=['molecule_id', 'candidate_key', 'score'])


def frozen_replay(cfg, lists, queries, observed, priors):
    """Part 2: each rule on the frozen 0.481 lists, rank 1 fixed for APRIOR/NPX. APRIOR's mode is chosen on the
    calibration role and the report role is read once. Returns per-variant results on both roles."""
    from . import sprint_train as old
    from .union_reranker import leaders as leader_moves
    mids = sorted(lists); flat = [s for m in mids for _, s in lists[m]]
    p_add, p_np = priors.score(flat, cfg.get('workers', 1))
    base = {m: [k for k, _ in lists[m]] for m in mids}
    out = {}
    for name, (layers, extra) in list(VARIANTS.items()) + [('aprior_npx', (('aprior', 'npx'), {}))]:
        c = dict(cfg, **extra)
        if name == 'aprior_npx':
            c['aprior_mode'] = out['chosen_aprior_mode']
        new, pos = {}, 0
        for m in mids:
            n = len(lists[m]); sl = slice(pos, pos + n); pos += n
            keys = base[m]; smiles = [s for _, s in lists[m]]
            order, _ = apply_one(smiles, keys, p_add[sl], p_np[sl], observed.get(m, set()), priors, c, layers)
            at = {s: k for k, s in lists[m]}; new[m] = [at[s] for s in order]
        res = {}
        for role in ('calibration', 'report'):
            q = queries[queries.role.eq(role) & queries.molecule_id.isin(new)]
            if not len(q):
                continue
            t_new, t_base = _table({m: new[m] for m in q.molecule_id}), _table({m: base[m] for m in q.molecule_id})
            paired = old.paired(t_new, t_base, q, int(cfg['seed']), int(cfg['bootstrap_draws']))
            lead = leader_moves(t_new, t_base, q)
            src = q.source.astype(str).str.contains(ENVEDA, regex=False)
            res[role] = dict(paired=paired, leaders=lead, mrr_new=old.metrics(t_new, q)['all']['mrr25'],
                             mrr_base=old.metrics(t_base, q)['all']['mrr25'],
                             lists_changed=int(sum(new[m] != base[m] for m in q.molecule_id)),
                             non_enveda=old.paired(t_new, t_base, q[~src], int(cfg['seed']), int(cfg['bootstrap_draws'])) if (~src).any() else None)
        out[name] = res
        if name == 'aprior_full':
            cal = {k: out[k].get('calibration', {}).get('paired', {}).get('delta', -1) for k in ('aprior_observed', 'aprior_full')}
            out['chosen_aprior_mode'] = 'observed' if cal['aprior_observed'] >= cal['aprior_full'] else 'full'
    return out


def frozen_observed(union):
    """Observed adducts per union molecule from the frozen benchmark's own query spectra."""
    bench = Path(io.read_json(Path(union) / 'inputs.json')['benchmark'])
    spectra = pd.read_parquet(bench / 'baseline_input' / 'test.parquet', columns=['molecule_id', 'adduct'])
    return observed_adducts(spectra, 'molecule_id')


def check(cfg, paths, out, code):
    """exp_150 end to end: fit without the Enveda examples or the replay answers, part 1 information on the
    250, part 2 the frozen-list replay that decides which layers go to the board."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from . import post079_data as data
    from .class3_bench import finite, locate
    from .metric import smiles_to_inchikey14
    started = time.monotonic(); out = Path(out); rng = np.random.default_rng(int(cfg['seed']))
    train_path = locate(paths.WORK, cfg['train_path']) if cfg.get('train_path') else Path(paths.TRAIN_PARQUET)
    union = data.upstream(cfg, paths, 'union')
    lists, queries = frozen_lists(union)
    observed_union = frozen_observed(union)
    train = read_train(train_path)
    coconut = coconut_table(locate(paths.WORK, cfg['coconut_pool']))
    pool_frame = pd.read_parquet(locate(paths.WORK, cfg['pool']) / 'pool.parquet', columns=['key', 'smiles', 'mass', 'formula', 'source'])
    spec = pd.read_parquet(train_path, columns=['inchikey14', 'ingest_lib', 'adduct'], filters=[('ingest_lib', '==', ENVEDA)])
    spec['inchikey14'] = spec.inchikey14.astype(str)
    by_train_key = observed_adducts(spec, 'inchikey14')
    cohort = train[train.key.isin(set(spec.inchikey14))].copy()
    cohort['train_key'] = cohort.key
    cohort['mol'] = [Chem.MolFromSmiles(s) for s in cohort.smiles]
    cohort = cohort[cohort.mol.notna()].copy()
    cohort['key'] = [smiles_to_inchikey14(s) or k for s, k in zip(cohort.smiles, cohort.key)]
    cohort['mass'] = [ExactMolWt(m) for m in cohort.mol]; cohort['formula'] = [CalcMolFormula(m) for m in cohort.mol]
    obs = {k: by_train_key.get(t, set()) for k, t in zip(cohort.key, cohort.train_key)}
    exclude = set(cohort.key) | set(cohort.train_key) | set(queries.answer_key.astype(str))
    print(f"Train structures {len(train):,}; Enveda examples {len(cohort)}; COCONUT {len(coconut):,}; "
          f"frozen 0.481 lists {len(lists)} (roles {queries.role.value_counts().to_dict()}) from {union}", flush=True)
    priors = Priors(cfg, train, coconut, exclude)
    print('FIT:', priors.report, flush=True)
    info, table = enveda_information(cfg, cohort, obs, pool_frame, priors, rng)
    io.write_frame(out / 'exp150_candidates.parquet', table)
    for k, v in info.items():
        print(f'ENVEDA {k}: {v}', flush=True)
    replay = frozen_replay(cfg, lists, queries, observed_union, priors)
    leaders_buried = 0
    for name, res in replay.items():
        if name == 'chosen_aprior_mode':
            continue
        for role, r in res.items():
            print(f"FROZEN {name} [{role}]: MRR {r['mrr_new']:.4f} vs 0.481 order {r['mrr_base']:.4f}, delta {r['paired']['delta']:+.4f} "
                  f"CI {np.round(r['paired']['ci95'], 4).tolist()}, helped {r['paired']['improved']} hurt {r['paired']['worsened']}, "
                  f"leaders +{r['leaders']['gained']}/-{r['leaders']['lost']}, lists changed {r['lists_changed']}", flush=True)
    rep = {k: v.get('report') for k, v in replay.items() if k != 'chosen_aprior_mode'}
    mode = replay['chosen_aprior_mode']
    passed = []
    a = rep.get('aprior_' + mode)
    if a and a['paired']['delta'] > 0 and a['paired']['improved'] > a['paired']['worsened']:
        passed.append('aprior')
    n, an = rep.get('npx'), rep.get('aprior_npx')
    if n and n['paired']['delta'] > 0 and an and a and an['paired']['delta'] > a['paired']['delta']:
        passed.append('npx')
    e = rep.get('e180x')
    if e and e['leaders']['lost'] == 0 and e['paired']['delta'] >= 0 and info['e180x']['true_answers_in_set'] == 0:
        passed.append('e180x')
    verdict = 'PRIORS_READY' if passed else 'PRIORS_NOT_READY'
    print(f'APRIOR mode chosen on calibration: {mode}. Layers passing the pre-registered bar (report role): {passed}', flush=True)
    return finite(dict(verdict=verdict, layers_passed=passed, aprior_mode=mode, revision=REVISION, fit=priors.report,
                       enveda=info, frozen=replay, seconds=time.monotonic() - started, union_run=str(union),
                       validation='Fits exclude the Enveda examples and the replay answers. Part 1 decoys are same-formula pool '
                                  'structures (information only). Part 2 replays on the archived 0.481 lists of exposed molecules: '
                                  'a transfer check, not hidden-set performance.'))
