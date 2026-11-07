"""exp_047: what a molecular formula is worth as a candidate filter (idea_114).

Every Layer B run so far has drawn candidates from a precursor **mass** window: +-10 or +-20 ppm
around the neutral mass, which admits every formula whose mass happens to land there as well as
every isomer of the right one. exp_043 v2 measured the two halves of that window separately and
they behave nothing alike:

* among SAME-FORMULA isomers the ranker beats a random order by **+0.233** [0.184, 0.282], and
  beats a structure-only prevalence prior by +0.226, so inside one formula it reads the spectrum;
* the molecules it does worst on are the ones with the most same-formula competitors.

So the question this module answers is the one nobody has priced: how much of the mass window is
wrong-formula noise, and what does the score do if that noise is removed. It is deliberately
scorer-agnostic -- it reuses whatever ranker is passed in, so the number it returns is the value
of the *filter*, not of a new model.

Three arms on one query set, one pool and one scorer:

* `mass`    -- today's +-ppm mass window. The baseline that reproduces the current behaviour.
* `oracle`  -- the window restricted to the true formula. **An oracle: it reads the answer's
  formula, so it is a ceiling and is never deployable.** Its job is to say whether the whole
  formula lever is worth a model at all, which it does in minutes and without training anything.
* `predicted` -- the window restricted to the union of the top-k formula hypotheses supplied by a
  predictor (exp_018 v3's `report_formulas.parquet`). Deployable, and bounded above by `oracle`.

Read `oracle` first. If the ceiling is small the predicted arm cannot be large, and exp_018 does
not need re-running at all; if the ceiling is large, the gap between the arms is exactly what a
better formula model is worth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import formula_model as fm, next72 as n72
from .fusion_gate import reciprocal_rank   # key-based: pool keys ARE metric keys

ARMS = ('mass', 'oracle', 'predicted')


# ---- formula normalisation -------------------------------------------------------------------

def canonical_formula(formula):
    """A formula string reduced to one spelling, or None when it is unusable.

    Train's `molecular_formula` and RDKit's `CalcMolFormula` agree on neutral CHNOPS-halogen
    molecules but not on spelling (element order) or on charge suffixes, and a string compare
    would silently call those different formulas. Parsing to element counts and re-emitting
    through `formula_model.to_formula` makes both sides one spelling. Anything carrying an element
    outside `formula_model.ELEMENTS` returns None and is reported as unsupported rather than
    treated as a mismatch.
    """
    if not isinstance(formula, str):
        return None
    counts = fm.parse_formula(formula.split('+')[0].split('-')[0].strip())
    return None if counts is None else fm.to_formula(counts)


def structure_formula(smiles):
    """The canonical formula of a SMILES, or None when RDKit cannot parse it."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    return canonical_formula(rdMolDescriptors.CalcMolFormula(mol))


def pool_formulas(pool, progress=lambda x, **k: x):
    """One canonical formula per pool row (None where unusable). Cache this: it is minutes."""
    return np.asarray([structure_formula(s) for s in progress(list(pool.smiles))], dtype=object)


def unsupported_share(formulas):
    """Share of pool rows whose formula could not be canonicalised, for the run's record."""
    arr = np.asarray(formulas, dtype=object)
    return float(np.mean([f is None for f in arr])) if len(arr) else 0.0


# ---- the three windows -----------------------------------------------------------------------

def mass_window(pool, mass, ppm):
    return pool.window(mass, ppm)


def restrict(window, formulas, allowed):
    """The subset of `window` whose pool formula is in `allowed`.

    A row with no usable formula is kept out: admitting it would make the filtered arm a superset
    of the unfiltered one on those rows and the comparison would stop being a filter.
    """
    if not allowed:
        return np.asarray([], dtype='int64')
    keep = {a for a in allowed if a}
    return np.asarray([i for i in window if formulas[i] in keep], dtype='int64')


def arm_windows(pool, mass, ppm, formulas, truth_formula, predicted_formulas):
    """The three arms' candidate index arrays for one query, from one mass window."""
    base = mass_window(pool, mass, ppm)
    return dict(mass=base,
                oracle=restrict(base, formulas, {truth_formula} if truth_formula else set()),
                predicted=restrict(base, formulas, set(predicted_formulas or ())))


# ---- evaluation ------------------------------------------------------------------------------

def evaluate(score_fn, queries, pool, formulas, cfg, progress=lambda x, **k: x):
    """Score every arm for every query with ONE scorer, and record each arm's window size.

    `score_fn(query, indices) -> scores` is whatever ranker is under test; it must not see which
    arm it is scoring, so the same callable is handed the same pool rows in every arm. `queries`
    is an iterable of dicts with `canonical_key`, `mass`, `truth_formula`, `predicted_formulas`
    and whatever `score_fn` needs.
    """
    rows = []
    for query in progress(list(queries)):
        windows = arm_windows(pool, query['mass'], cfg['candidate_ppm'], formulas,
                              query.get('truth_formula'), query.get('predicted_formulas'))
        record = dict(canonical_key=query['canonical_key'])
        for arm, indices in windows.items():
            record[f'{arm}_window'] = int(len(indices))
            if len(indices) == 0:
                record[f'{arm}_rr'] = 0.0
                record[f'{arm}_reachable'] = False
                continue
            scores = np.asarray(score_fn(query, indices), dtype=float)
            order = indices[np.argsort(-scores, kind='stable')][:cfg['n_slots']]
            record[f'{arm}_rr'] = reciprocal_rank([pool.keys[i] for i in order],
                                                  query['canonical_key'])
            record[f'{arm}_reachable'] = bool(query['canonical_key']
                                              in {pool.keys[i] for i in indices})
        rows.append(record)
    return pd.DataFrame(rows)


def shrink(result):
    """How much each filtered arm shrinks the slate, and how often it drops the answer.

    `lost_answer` is the honest cost of filtering: a query reachable in the mass window whose
    answer the filter removed. For `oracle` that can only happen through an unusable pool formula,
    which is why `unsupported_share` is reported beside it.
    """
    out = {}
    base = result.mass_window.replace(0, np.nan)
    for arm in ('oracle', 'predicted'):
        sizes = result[f'{arm}_window']
        lost = result.mass_reachable & ~result[f'{arm}_reachable']
        out[arm] = dict(median_window=float(sizes.median()),
                        median_mass_window=float(result.mass_window.median()),
                        median_shrink=float((sizes / base).median()),
                        empty_windows=int((sizes == 0).sum()),
                        lost_answer=int(lost.sum()),
                        lost_answer_share=float(lost.mean()) if len(result) else 0.0)
    return out


def paired_gain(result, arm, cfg):
    """Paired `arm` minus `mass` reciprocal rank over the same molecules."""
    return n72.interval(result[f'{arm}_rr'], result.mass_rr, cfg['seed'], cfg['bootstrap_draws'])


def report(result, cfg, unsupported=0.0):
    """Verdicts for both filtered arms, each against the same pre-registered bar.

    The oracle arm's verdict is labelled a CEILING, never a deployable result: it reads the
    answer's formula. The predicted arm is the deployable one and is bounded above by the oracle.
    """
    gains = {arm: paired_gain(result, arm, cfg) for arm in ('oracle', 'predicted')}
    sizes = shrink(result)
    enough = len(result) >= cfg['decision_min_queries'] and cfg['tier'] != 'Good'

    def verdict(gain):
        if not enough or gain.get('ci95') is None:
            return 'INCONCLUSIVE'
        low, high = gain['ci95']
        return ('SUPPORTED' if low > cfg['gain_bar'] else
                'REJECTED' if high < cfg['gain_bar'] else 'INCONCLUSIVE')

    return dict(verdict_ceiling=verdict(gains['oracle']),
                verdict_deployable=verdict(gains['predicted']),
                n=len(result), gains=gains, windows=sizes,
                mass_mrr=float(result.mass_rr.mean()) if len(result) else 0.0,
                oracle_mrr=float(result.oracle_rr.mean()) if len(result) else 0.0,
                predicted_mrr=float(result.predicted_rr.mean()) if len(result) else 0.0,
                unsupported_pool_share=float(unsupported), bar=cfg['gain_bar'],
                scope='The oracle arm reads the true formula and is a CEILING, never deployable. '
                      'One pool, one scorer, one query mix, so these are filter values and not '
                      'hidden-test estimates. The predicted arm is only as good as the formula '
                      'model that supplied its hypotheses.')


# ---- formula hypotheses from a predictor ------------------------------------------------------

def hypotheses(frame, top_k, key='canonical_key', column='formula', rank='rank'):
    """{key -> [formula, ...]} from a predictor's report table, best `top_k` per key.

    Formulas are canonicalised on the way in, so a predictor that spells them differently from
    the pool still matches. Rows whose formula will not parse are dropped, not silently kept.
    """
    if frame is None or not len(frame):
        return {}
    work = frame[[key, column] + ([rank] if rank in frame.columns else [])].copy()
    if rank in work.columns:
        work = work.sort_values([key, rank], kind='stable')
    work['canonical'] = [canonical_formula(f) for f in work[column]]
    work = work.dropna(subset=['canonical'])
    return {k: list(dict.fromkeys(g.canonical))[:top_k] for k, g in work.groupby(key, sort=True)}
