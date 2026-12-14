"""Compare Qwen-supported candidates with the public ranking."""
import math

import numpy as np


def revise_ranking(ranking, record, spectra, policy, cfg, fragment_cfg, key, duel):
    """Change one position when the judge and measured fragments agree."""
    if len(ranking) != 25 or not spectra:
        return ranking, None, "no_spectra_or_short_ranking"
    keys = [key(smiles) for smiles in ranking]
    if not all(keys) or len(set(keys)) != 25:
        raise ValueError("Invalid control ranking")
    scores = record["base_judge_scores"]
    margin = max(float(policy["delta"]), cfg["min_judge_margin"])
    weight = float(policy["lam"])
    formula_floor = float(policy.get("formula_floor", -10))
    options = []
    for proposal in record["proposals"]:
        candidate = proposal["candidate_key"]
        if (proposal["count"] >= cfg["min_draw_count"] and 0 <= proposal["ppm_error"] <= cfg["max_ppm"]
                and candidate != keys[0] and key(proposal["smiles"]) == candidate):
            score = proposal["judge_score"] + weight * max(proposal["log_prior"], formula_floor)
            if math.isfinite(score):
                options.append((score, proposal))
    options.sort(key=lambda option: (-option[0], -option[1]["count"], option[1]["candidate_key"]))
    if not options:
        return ranking, None, "no_mass_and_draw_match"

    multiple_views = len({(s.adduct, s.energy) for s in spectra}) >= 2
    leader_allowed = multiple_views and record["library_max"] < cfg["leader_library_cutoff"]
    unknown = False
    cutoff = cfg["physical_shortlist"]
    for position in (range(3) if leader_allowed else (1, 2, 3) if multiple_views else (3,)):
        # Require scores for all leading alternatives at rank one and for the
        # actual displaced incumbent elsewhere. A late-stage unscored leader
        # can never be promoted over.
        peers = list(zip(keys[:3], ranking[:3])) if position == 0 else [(keys[position], ranking[position])]
        for score, proposal in options[:cutoff]:
            candidate = proposal["candidate_key"]
            current = keys.index(candidate) if candidate in keys else 25
            if current <= position:
                continue
            required = [(identity, smiles) for identity, smiles in peers if identity != candidate]
            if any(not math.isfinite(scores.get(identity, math.nan)) for identity, _ in required):
                unknown = True
                continue
            required_margin = max(margin, cfg["leader_judge_margin"]) if position == 0 else margin
            judge_margin = score - max(scores[identity] for identity, _ in required)
            if judge_margin <= required_margin:
                continue
            if position == 0 and proposal["count"] < cfg["leader_min_draw_count"]:
                continue
            margins = [duel(smiles, proposal["smiles"], spectra, fragment_cfg) for _, smiles in required]
            if any(value is None for value in margins):
                continue
            revised = ranking[:]
            if current < 25:
                revised.pop(current)
            revised.insert(position, proposal["smiles"])
            revised = revised[:25]
            decision = dict(rank=position + 1, old_rank=current + 1 if current < 25 else None,
                            candidate=candidate, judge_margin=float(judge_margin),
                            fragment_margin=float(np.min(margins)), count=proposal["count"])
            return revised, decision, "promoted"
    return ranking, None, "unscored_incumbent" if unknown else "insufficient_comparison_evidence"
