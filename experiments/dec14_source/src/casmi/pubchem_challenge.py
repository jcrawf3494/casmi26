"""An independent fingerprint challenge to an existing molecular ranking."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Candidate:
    key: str
    merit: float
    spectral: float
    docs: float


def catalogue_rows(scores, documentation):
    """Order the valid mass-window rows by spectral fit and documentation."""
    scores = np.asarray(scores)
    docs = np.asarray(documentation)
    valid = np.flatnonzero(np.isfinite(scores) & np.isfinite(docs))
    if not len(valid):
        return []
    values = scores[valid].astype(float)
    spectral = (values - values.mean()) / max(values.std(), 1e-9)
    merit = spectral + 0.25 * docs[valid]
    order = np.argsort(-merit, kind="stable")
    return zip(valid[order], merit[order], spectral[order], docs[valid][order])


def challenge(base, candidates, library_max, rule):
    """Allow one rank-one challenger and return the candidate's measured evidence."""
    base = list(base[:25])
    if (not base or not candidates or not np.isfinite(library_max)
            or library_max >= rule["library_cutoff"]):
        return base, None
    winner = candidates[0]
    if (winner.key in base or winner.merit < rule["min_merit"] or winner.docs < rule["min_docs"]
            or winner.spectral < rule["min_spectral"]):
        return base, None
    incumbent = next((c for c in candidates if c.key == base[0]), None)
    if incumbent is not None and winner.spectral - incumbent.spectral < rule["min_incumbent_gap"]:
        return base, None
    return [winner.key, *base[:24]], {
        "winner": winner.key,
        "incumbent": base[0],
        "merit": float(winner.merit),
        "spectral": float(winner.spectral),
        "docs": float(winner.docs),
        "incumbent_gap": None if incumbent is None else float(winner.spectral - incumbent.spectral),
    }
