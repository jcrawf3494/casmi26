"""Molecule-level competition-trained listwise ranking over a full mass window."""
import numpy as np


def feature_rows(spectrum, substances, papers, patents, limit):
    """Shortlist the union of spectral, documentation and mixed retrieval."""
    raw = np.column_stack((spectrum, substances, papers, patents)).astype(float)
    idx = np.flatnonzero(np.isfinite(raw).all(axis=1))
    if not len(idx):
        return idx, np.empty((0, 7))
    scores, sub, pub, pat = raw[idx].T
    z = (scores - scores.mean()) / max(scores.std(), 1e-9)
    spectral = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), int)
    ranks[spectral] = np.arange(len(scores)) + 1
    docs = sub + pub
    selected = np.unique(np.concatenate([
        spectral[:limit], np.argsort(-docs, kind="stable")[:limit],
        np.argsort(-(z + 0.25 * docs), kind="stable")[:limit],
    ]))
    x = np.column_stack([z, -np.log(ranks), sub, pub, pat,
                         np.minimum(pub, 1.), np.minimum(pat, 1.)])
    return idx[selected], x[selected]


def probabilities(x, weights):
    if not len(x):
        return np.empty(0)
    logits = x @ np.asarray(weights)
    mass = np.exp(logits - logits.max())
    return mass / mass.sum()


def fit(groups, penalty):
    """Conditional log likelihood with equal molecule weights and multiple equivalent rows."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    usable = [(x, x[match]) for x, match in groups if match.any()]
    if not usable:
        raise ValueError("No training identities in retrieval window")
    def objective(w):
        loss, grad = 0., np.zeros_like(w)
        for all_x, positives in usable:
            for sign, x in ((1, all_x), (-1, positives)):
                loss += sign * logsumexp(x @ w)
                grad += sign * (probabilities(x, w) @ x)
        return loss / len(usable) + penalty * (w @ w) / 2, grad / len(usable) + penalty * w
    model = minimize(objective, np.zeros(usable[0][0].shape[1]), jac=True, method="L-BFGS-B")
    if not model.success:
        raise RuntimeError(model.message)
    return model.x.tolist(), len(usable)


def combine(base, ranked, library, cfg, allow_leader):
    """Merge into an ordered slate. Never insert a duplicate or move a protected leader."""
    result = list(base[:25])
    if (not result or not ranked or not np.isfinite(library)
            or not 0 <= library < cfg["library_cutoff"]):
        return result
    top, strength = ranked[0]
    incumbent = dict(ranked).get(result[0], 0.)
    if (allow_leader and top != result[0] and strength >= cfg["promotion_threshold"]
            and strength >= cfg["promotion_ratio"] * incumbent):
        if top in result:
            result.remove(top)
        result.insert(0, top)
    # Give the independent retrieval channel several slots, even when its best
    # candidate was already found. A consensus candidate only occupies one slot.
    for position, (key, _) in zip(cfg["entry_positions"], ranked):
        if key in result:
            if result.index(key) < position:
                continue
            result.remove(key)
        result.insert(position - 1, key)
    return result[:25]


def rescue(base, ranked, library, cfg):
    """Leave the whole list alone if the catalogue winner is already present."""
    if not ranked or ranked[0][0] in base[:25]:
        return list(base[:25])
    outsiders = [pair for pair in ranked if pair[0] not in base[:25]]
    return combine(base, outsiders, library, cfg, True)
