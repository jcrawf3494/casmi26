"""exp_150/151: three structure priors after the 0.481 lists, our own code trained at run time (Author: J).

Ideas read from the public 0.495-0.509 notebook line (APRIOR, NPX, E180X); this is our own implementation,
trained only on the competition train parquet and our registered pool, with no other team's files.

* **APRIOR (adduct pattern).** enveda-180 was recorded on the hidden test's timsTOF campaign. For each of
  ``ADDUCTS`` a classifier learns from structure whether a molecule is recorded with that adduct. A
  candidate scores the Bernoulli log-likelihood of the adducts its test molecule actually shows; ranks
  2-25 are reordered by ``-1.5 ln(rank) + aprior_lam * ll`` and rank 1 never moves.
* **NPX (natural-product likeness).** One classifier separates COCONUT structures (the pool's external
  rows) from enveda-180's synthetic library. Ranks 2-25 are reordered by
  ``-1.5 ln(rank) + npx_lam * clip(logit p, -4, 4)``. Rank 1 is swapped only when the leader has
  p < ``npx_leader_p``, is not in COCONUT, and a COCONUT structure with p > ``npx_swap_p`` sits in ranks 2-5.
* **E180X (synthetic demotion).** Candidates that are enveda-180 structures and not in COCONUT sink to the
  end of the list in their own order, rank 1 included: the hidden molecules come from natural extracts.

``check`` (exp_150, Colab CPU) measures each layer on the 250 ``enveda-np-examples`` against same-formula
pool decoys (AUC, truth top) and replays the reorder rules on mock lists; ``apply`` is what exp_151 runs
on the reproduced 0.481 lists on Kaggle.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import sprint_io as io

REVISION = 1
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


def coconut_keys(pool_frame):
    return set(pool_frame.loc[pool_frame.source.astype(str) == 'external', 'key'].astype(str))


class Priors:
    """The three fitted layers: adduct classifiers, the NP classifier, and the E180X key set."""

    def __init__(self, cfg, train, pool_frame, exclude=()):
        from sklearn.ensemble import HistGradientBoostingClassifier
        started = time.monotonic(); rng = np.random.default_rng(int(cfg['seed']))
        self.cfg = cfg; self.bits = int(cfg['fp_bits']); workers = cfg.get('workers', 1)
        exclude = set(exclude)
        self.coconut = coconut_keys(pool_frame)
        e180 = train[train.e180_adducts.notna() & ~train.key.isin(exclude)]
        self.e180x = set(e180.key) - self.coconut
        self.report = dict(e180_structures=int(len(e180)), coconut=len(self.coconut), e180x_keys=len(self.e180x),
                           excluded=len(exclude))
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
        pos = pool_frame[pool_frame.key.astype(str).isin(self.coconut - exclude)]
        neg = e180[e180.key.isin(self.e180x)]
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


def adduct_ll(p, observed, eps=1e-4):
    """Bernoulli log-likelihood of the observed adduct set under each row of p (adducts with no model skipped)."""
    p = np.clip(p, eps, 1 - eps); y = np.array([a in observed for a in ADDUCTS], float)
    ll = y * np.log(p) + (1 - y) * np.log(1 - p)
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
        ll = adduct_ll(p_add[idx], observed)
        ll = ll - ll[0]
        order = reorder_tail(len(idx), float(cfg['aprior_lam']) * np.clip(ll, -float(cfg['clip']), float(cfg['clip'])))
        moves['aprior'] = order != list(range(len(idx))); idx = [idx[i] for i in order]
    if 'npx' in layers:
        pn = np.nan_to_num(p_np[idx], nan=0.5)
        logit = np.clip(np.log(np.clip(pn, 1e-6, 1 - 1e-6) / np.clip(1 - pn, 1e-6, 1)), -4, 4)
        order = reorder_tail(len(idx), float(cfg['npx_lam']) * logit)
        new = [idx[i] for i in order]
        lead = new[0]
        if np.isfinite(p_np[lead]) and p_np[lead] < float(cfg['npx_leader_p']) and keys[lead] not in priors.coconut:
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


def check(cfg, paths, out, code):
    """exp_150 end to end: fit on train minus the Enveda examples, test each layer on the 250 against decoys."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from .class3_bench import finite, locate
    from .metric import smiles_to_inchikey14
    started = time.monotonic(); out = Path(out); rng = np.random.default_rng(int(cfg['seed']))
    train_path = locate(paths.WORK, cfg['train_path']) if cfg.get('train_path') else Path(paths.TRAIN_PARQUET)
    train = read_train(train_path)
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
    exclude = set(cohort.key) | set(cohort.train_key)
    print(f"Train structures {len(train):,}; enveda examples {len(cohort)}; pool {len(pool_frame):,}", flush=True)
    priors = Priors(cfg, train, pool_frame, exclude)
    print('FIT:', priors.report, flush=True)
    lists = mock_lists(cohort, pool_frame, float(cfg['decoy_ppm']), int(cfg['max_len']), rng)
    truth = dict(zip(cohort.key, cohort.key))
    flat = sorted({s for v in lists.values() for s in v})
    keys = dict(zip(flat, [_key_job(s) for s in flat]))
    p_add, p_np = priors.score(flat, cfg.get('workers', 1)); at = {s: i for i, s in enumerate(flat)}
    rows = []
    for m, smiles in lists.items():
        for s in smiles:
            i = at[s]
            rows.append(dict(molecule=m, key=keys[s], truth=keys[s] == truth[m], ll=float(adduct_ll(p_add[i:i + 1], obs.get(m) or set())[0]),
                             p_np=float(p_np[i]), e180x=keys[s] in priors.e180x, coconut=keys[s] in priors.coconut))
    table = pd.DataFrame(rows)
    io.write_frame(out / 'exp150_candidates.parquet', table)
    summary = dict(molecules=len(lists), candidates=int(len(table)), mean_list=float(table.groupby('molecule').size().mean()) if len(table) else None)
    groups = table.groupby('molecule', sort=True)
    for name, col in (('aprior', 'll'), ('npx', 'p_np')):
        per = [auc(g[col], g.truth) for _, g in groups if g.truth.any() and (~g.truth).any()]
        per = [x for x in per if x is not None]
        boot = [float(np.mean(rng.choice(per, len(per)))) for _ in range(int(cfg['bootstrap_draws']))] if per else []
        top = [bool(g.loc[g.truth, col].max() >= g.loc[~g.truth, col].max()) for _, g in groups if g.truth.any() and (~g.truth).any()]
        summary[name] = dict(auc=float(np.mean(per)) if per else None, ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))] if boot else None,
                             truth_top=float(np.mean(top)) if top else None,
                             random_top=float(np.mean([1 / len(g) for _, g in groups])) if len(groups) else None)
    summary['e180x'] = dict(truth_sunk=int(table.loc[table.truth, 'e180x'].sum()), decoys_sunk_share=float(table.loc[~table.truth, 'e180x'].mean()) if (~table.truth).any() else None)
    # replay the actual reorder rules on the mock lists over several random base orders
    replay = {}
    for layer in list(LAYERS) + ['all']:
        use = LAYERS if layer == 'all' else (layer,)
        deltas = []
        for draw in range(int(cfg['replay_draws'])):
            r2 = np.random.default_rng(int(cfg['seed']) + draw)
            base = {m: [v[i] for i in r2.permutation(len(v))] for m, v in lists.items()}
            new = {}
            for m, v in base.items():
                ix = [at[s] for s in v]
                new[m], _ = apply_one(v, [keys[s] for s in v], p_add[ix], p_np[ix], obs.get(m) or set(), priors, cfg, use)
            deltas.append(mrr(new, truth, keys) - mrr(base, truth, keys))
        replay[layer] = dict(mean_delta=float(np.mean(deltas)), min=float(np.min(deltas)), max=float(np.max(deltas)))
    summary['replay'] = replay
    for k, v in summary.items():
        print(f'{k}: {v}', flush=True)
    passed = [l for l in LAYERS if (l == 'e180x' and summary['e180x']['truth_sunk'] == 0 and replay['e180x']['mean_delta'] >= 0)
              or (l != 'e180x' and summary[l]['ci'] and summary[l]['ci'][0] > float(cfg['auc_bar']) and replay[l]['mean_delta'] > 0)]
    verdict = 'PRIORS_READY' if passed else 'PRIORS_NOT_READY'
    print(f'Layers passing the pre-registered bar: {passed}', flush=True)
    return finite(dict(verdict=verdict, layers_passed=passed, revision=REVISION, fit=priors.report, **summary,
                       seconds=time.monotonic() - started,
                       validation='Enveda examples excluded from every fit; decoys are same-formula pool structures, an upper bound on the 0.481 runner-ups.'))
