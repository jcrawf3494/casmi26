"""Ranking policy for molecular identification. Candidate identities are metric keys."""
import numpy as np


def standardize(values):
    values = np.asarray(values, dtype=np.float64)
    return (values - values.mean()) / max(values.std(), 1e-9)


def main_order(keys, scores, pool_ids, popularity):
    # The published V4B policy reorders pool candidates only, holding generated slots.
    order = np.argsort(-np.asarray(scores), kind="stable")
    unique = {}
    for i in order:
        if keys[i]:
            unique.setdefault(keys[i], i)
        if len(unique) == 60:
            break
    indices = np.asarray(list(unique.values()), dtype=int)
    if not len(indices):
        return []
    in_pool = np.asarray(pool_ids)[indices] >= 0
    merit = standardize(np.asarray(scores)[indices]) + 0.15 * np.asarray(popularity)[indices]
    indices[in_pool] = indices[in_pool][np.argsort(-merit[in_pool], kind="stable")]
    return [keys[i] for i in indices]


def catalogue_order(fp_scores, documentation):
    valid = np.flatnonzero(np.isfinite(fp_scores) & np.isfinite(documentation))
    if not len(valid):
        return valid, np.array([])
    merit = standardize(np.asarray(fp_scores)[valid]) + 0.25 * np.asarray(documentation)[valid]
    order = np.argsort(-merit, kind="stable")
    return valid[order], merit[order]


def combine(base, proposals, lib_max, threshold):
    """A proposal contains (identity, spectrum-plus-documentation score, documentation)."""
    if lib_max >= 0.90 or not proposals:
        return list(base[:25])
    leader, strength, docs = proposals[0]
    confirmed = leader not in base and strength >= threshold and docs >= 5
    top = [leader] if confirmed else []
    # Remove the promoted occurrence before inserting novel catalog structures.
    remaining = [key for key in base[:25] if key not in top]
    known = set(base[:25]) | set(top)
    additions = [key for key, _, _ in proposals if key not in known]
    slots = (2, 4, 6, 8, 10) if confirmed else (4, 8, 12, 16, 20)
    result = list(top)
    for pos in range(len(top) + 1, 26):
        if additions and (pos in slots or not remaining):
            result.append(additions.pop(0))
        elif remaining:
            result.append(remaining.pop(0))
        else:
            break
    return result
