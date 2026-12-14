"""Exp_192 comparison of novel Qwen proposals with a frozen public ranking."""
import math

import numpy as np
import pandas as pd


def extlib_changes(before, after):
    """Identify exactly the leaders changed by the inherited ExtLib cell."""
    if not (before.molecule_id.is_unique and after.molecule_id.is_unique):
        raise ValueError("Duplicate molecule IDs in ExtLib snapshots")
    left = before.set_index("molecule_id").smiles.str.split(";").str[0]
    right = after.set_index("molecule_id").smiles.str.split(";").str[0]
    if set(left.index) != set(right.index):
        raise ValueError("ExtLib snapshot ID mismatch")
    return set(left.index[left.ne(right.reindex(left.index))])


def select_queries(evidence, ids, protected, cutoff, smoke_limit=None):
    evidence = evidence.loc[evidence.processed.eq(True)].copy()
    scores = pd.to_numeric(evidence.library_max, errors="coerce")
    scores = scores.where(np.isfinite(scores) & scores.between(0, 1))
    maxima = scores.groupby(evidence.molecule_id.astype(str)).max().dropna()
    eligible = sorted(
        (mid for mid in ids if mid not in protected and maxima.get(mid, math.inf) < cutoff),
        key=lambda mid: (maxima[mid], mid),
    )
    return eligible[:smoke_limit]


def insert_one(ranking, record, spectra, policy, cfg, fragment_cfg, key, duel):
    """Admit one new identity only with independent judge and fragment support."""
    if len(ranking) != 25 or not spectra:
        return ranking, None
    keys = [key(s) for s in ranking]
    if None in keys or len(set(keys)) != 25:
        raise ValueError("Invalid control ranking")
    scores = record["base_judge_scores"]
    # A repair or earlier stage can introduce a structure the worker never scored.
    # Comparing a proposal with an incomplete suffix would relax the admission rule.
    suffix = np.maximum.accumulate([scores.get(k, math.inf) for k in reversed(keys)])[::-1]
    delta = max(float(policy["delta"]), cfg["min_judge_margin"])
    weight = float(policy["lam"])
    floor = float(policy.get("formula_floor", -10))
    options = []
    for p in record["proposals"]:
        if (p["count"] < cfg["min_draw_count"] or not 0 <= p["ppm_error"] <= cfg["max_ppm"]
                or p["candidate_key"] in keys or key(p["smiles"]) != p["candidate_key"]):
            continue
        score = p["judge_score"] - delta + weight * max(p["log_prior"], floor)
        if math.isfinite(score):
            options.append((score, p))
    options.sort(key=lambda pair: (-pair[0], -pair[1]["count"], pair[1]["candidate_key"]))
    views = {(s.adduct, s.energy) for s in spectra}
    first = 1 if len(views) >= 2 else 3
    for pos in range(first, 25):
        for score, p in options[:cfg["physical_shortlist"]]:
            if score <= suffix[pos]:
                break
            margin = duel(ranking[pos], p["smiles"], spectra, fragment_cfg)
            if margin is None:
                continue
            revised = ranking[:pos] + [p["smiles"]] + ranking[pos:24]
            return revised, dict(rank=pos + 1, added=p["candidate_key"], removed=keys[-1],
                                 count=p["count"], ppm=p["ppm_error"],
                                 judge_margin=float(score - suffix[pos]), fragment_margin=float(margin))
    return ranking, None
