"""Two routes to rank one for exact recoveries and rank-two corrections."""
from collections import Counter

import numpy as np
from tqdm.auto import tqdm

from . import apex_board as board, apex_catalogue as cat, apex_families as families, apex_fragments as frag
from .metric import smiles_to_inchikey14


def measured_winner(hits, cfg):
    """Rank only mass-compatible reference identities using distinct acquisition views."""
    options = []
    for key, views in hits.items():
        compatible = []
        for match, smiles, spec in views.values():
            neutral = cat.neutral(spec, cfg)
            error = abs(cat.chemistry(smiles)[0] - neutral) / neutral * 1e6
            if error <= cfg["reference_mass_ppm"]:
                compatible.append((match, smiles))
        compatible.sort(reverse=True)
        if not compatible:
            continue
        top, smiles = compatible[0]
        second = compatible[1][0] if len(compatible) > 1 else 0.0
        replicated = second >= cfg["reference_consensus"]
        strength = (top + second) / 2 + cfg["reference_repeat_bonus"] if replicated else top
        eligible = top >= cfg["reference_single"] or replicated
        options.append((strength, key, smiles, eligible, replicated))
    options.sort(key=lambda item: (-item[0], item[1]))
    if not options or not options[0][3]:
        return None
    strength, key, smiles, _, replicated = options[0]
    if len(options) > 1 and strength - options[1][0] < cfg["reference_winner_margin"]:
        return None
    return key, smiles, strength, replicated


def paired_features(smiles, views, cfg):
    return np.stack([np.mean([cat.features(smiles, spectrum, cfg) for spectrum in view], axis=0)
                     for view in views])


def supported(margins, threshold, cfg):
    """Use all acquisition views and guard against strong contradictory measurements."""
    return (margins.mean() >= threshold and (margins > 0).sum() >= min(2, len(margins))
            and margins.min() >= -cfg["max_contradiction"])


def rank2_offer(ranking, views, matrices, coefficients, cfg):
    # The two tests use the same measured spectra. Require both the learned contrasts
    # and an explicit advantage in fragments that only the rank-two structure explains.
    leader, runner = matrices[:2]
    margins = (runner - leader) @ coefficients
    if not (runner[:, -1] <= 1).any() or not supported(margins, cfg["rank2_margin"], cfg):
        return None
    distinct = frag.duel(ranking[0], ranking[1], [spec for view in views for spec in view], cfg)
    if distinct is None:
        return None
    for alternative in matrices[2:]:
        if (alternative[:, -1] <= 1).any():
            contradiction = (alternative - runner) @ coefficients
            if supported(contradiction, cfg["deeper_veto_margin"], cfg):
                return None
    return ranking[1], float(margins.mean()), {"old_rank": 2, "source": "rank2_fragments",
                                               "distinct_fragment_margin": distinct}


def missing_offer(candidates, views, incumbents, coefficients, cfg):
    """Challenge both leading candidates and reject unresolved near-ties between new identities."""
    options = []
    for key, (smiles, source, parent_support) in candidates.items():
        values = paired_features(smiles, views, cfg)
        if not (values[:, -1] <= 1).any():
            continue
        differences = [(values - incumbent) @ coefficients for incumbent in incumbents]
        margins = min(differences, key=lambda delta: delta.mean())
        score = float(margins.mean())
        threshold = cfg["edit_margin"] if parent_support >= cfg["edit_support"] else cfg["novel_margin"]
        eligible = all(supported(delta, threshold, cfg) for delta in differences)
        options.append((score, key, smiles, source, parent_support, eligible))
    options.sort(key=lambda item: (-item[0], item[1]))
    if not options or not options[0][-1]:
        return None
    score, _, smiles, source, parent_support, _ = options[0]
    if len(options) > 1 and score - options[1][0] < cfg["winner_margin"]:
        return None
    return smiles, score, {"old_rank": None, "source": source, "parent_support": parent_support}


def missing_candidates(ranking, views, catalogue, parents, library, cfg, deadline):
    keys = {smiles_to_inchikey14(smiles) for smiles in ranking}
    ranked, scanned = cat.shortlist(ranking, views, catalogue, cfg)
    candidates = {key: (smiles, "catalogue", 0.0) for smiles in ranked[len(ranking):]
                  if (key := smiles_to_inchikey14(smiles)) and key not in keys}
    for key, (support, product) in families.training_products(parents, library, cfg, deadline).items():
        if key not in keys:
            source = "catalogue_with_parent" if key in candidates else "localized_edit"
            candidates[key] = product, source, support
    return candidates, scanned


def expanded_candidates(ranking, views, catalogue, parents, library, cfg, deadline, stats):
    existing = {smiles_to_inchikey14(smiles) for smiles in ranking}
    products = families.training_products(parents, library, cfg, deadline)
    # Keep localized products even if the cheap single-cut screen would exclude them.
    candidates = {key: (smiles, "localized_edit", support)
                  for key, (support, smiles) in products.items() if key not in existing}
    ranked, scanned = cat.shortlist(ranking, views, catalogue, cfg, excluded=candidates,
                                   tie_counts=stats, deadline=deadline)
    candidates.update((smiles_to_inchikey14(smiles), (smiles, "catalogue", 0.0))
                      for smiles in ranked[len(ranking):])
    stats["catalogue_candidates_screened"] += scanned
    stats["localized_products_shortlisted"] += sum(key not in existing for key in products)
    return candidates


def multi_candidate_offer(ranking, views, matrices, novel, coefficients, cfg, deadline):
    """Let every mass-compatible contender compete for rank one, then check unique peaks."""
    contenders = scored_contenders(ranking, views, matrices, novel, coefficients, cfg, deadline)
    return winning_offer(contenders, views, cfg)


def scored_contenders(ranking, views, matrices, novel, coefficients, cfg, deadline):
    leader = (ranking[0], 1, "incumbent", 0.0, matrices[0] @ coefficients)
    contenders = [leader]
    for rank, (smiles, values) in enumerate(zip(ranking[1:], matrices[1:]), start=2):
        if (values[:, -1] <= 1).any():
            contenders.append((smiles, rank, "listed_fragments", 0.0, values @ coefficients))
    for smiles, source, parent_support in novel.values():
        board.check_deadline(deadline)
        values = paired_features(smiles, views, cfg)
        if (values[:, -1] <= 1).any():
            contenders.append((smiles, None, source, parent_support, values @ coefficients))
    return contenders


def winning_offer(contenders, views, cfg):
    if len(contenders) < 2:
        return None
    leader = contenders[0]
    contenders = sorted(contenders, key=lambda entry: -entry[-1].mean())
    winner, runner = contenders[:2]
    smiles, rank, source, parent_support, scores = winner
    if rank == 1:
        return None
    threshold = cfg["rank2_margin"] if rank is not None else (
        cfg["edit_margin"] if parent_support >= cfg["edit_support"] else cfg["novel_margin"])
    margins = scores - leader[-1]
    if not supported(margins, threshold, cfg):
        return None
    if not all(supported(scores - peer[-1], cfg["winner_margin"], cfg) for peer in contenders[1:]):
        return None
    spectra = [spec for view in views for spec in view]
    distinct = frag.duel(leader[0], smiles, spectra, cfg)
    if distinct is None:
        return None
    if runner[1] != 1 and frag.duel(runner[0], smiles, spectra, cfg) is None:
        return None
    return smiles, float(margins.mean()), {"old_rank": rank, "source": source,
                                           "parent_support": parent_support,
                                           "distinct_fragment_margin": distinct,
                                           "runner_margin": float((scores - runner[-1]).mean())}


def measured_offers(ranks, reference_hits, cfg):
    offers, protected = {}, set()
    for mid, candidates in reference_hits.items():
        ranked_keys = [smiles_to_inchikey14(smiles) for smiles in ranks[mid]]
        winner = measured_winner(candidates, cfg)
        if winner is None:
            continue
        key, smiles, strength, repeated = winner
        if key == ranked_keys[0]:
            protected.add(mid)
            continue
        old_rank = ranked_keys.index(key) + 1 if key in ranked_keys else None
        offers[mid] = smiles, 1 + strength, {"old_rank": old_rank, "source": "measured_reference",
                                             "reference_score": strength, "repeated_reference": repeated}
    return offers, protected


def targeted_offers(ranks, spectra, train, catalogue_path, edit_path, cfg, deadline, *,
                    cache=None, locks=None, fallback=None, fallback_locked=()):
    expanded = cfg["arm"] == "family_catalogue"
    # A comparison calls this twice with the same data and evidence settings.
    # Exact reference matches are independent of which candidate currently leads.
    if cache is None:
        cache = {}
    if "references" not in cache:
        library, deltas = board.read_edits(edit_path, cfg)
        requests = board.parent_requests(spectra, np.r_[0.0, deltas])
        reference_hits = {}
        parents, _ = board.scan_references(train, requests, cfg, deadline, exact_hits=reference_hits)
        cache["references"] = library, parents, reference_hits
    library, parents, reference_hits = cache["references"]
    keys = {mid: smiles_to_inchikey14(values[0]) for mid, values in ranks.items()}
    anchors = {mid for mid, hits in reference_hits.items()
               if any(match >= cfg["anchor_match"] for match, _, _ in hits.get(keys[mid], {}).values())}
    offers, protected = measured_offers(ranks, reference_hits, cfg)
    if expanded:
        # Preserve a measured incumbent even if another reference also matches.
        offers = {mid: offer for mid, offer in offers.items() if mid not in anchors}
    protected |= anchors - offers.keys()
    if locks is not None:
        locks.update(protected)
    pending = [mid for mid in ranks if mid not in offers and mid not in protected and spectra[mid]]
    stats = Counter(reference_molecules=len(reference_hits), exact_anchors=len(protected),
                    measured_promotions=len(offers), inferred_molecules=len(pending))
    if expanded:
        stats.update(windows_over_mass_cap=0, windows_with_cut_mass_tie=0,
                     candidates_recovered_from_mass_ties=0, localized_products_shortlisted=0)
    if not pending:
        return offers, dict(stats)

    if "ranker" not in cache:
        catalogue = cat.Catalogue(catalogue_path)
        if not len(catalogue.axis):
            raise ValueError("The candidate catalogue has no valid structures")
        examples = cat.reference_examples(train, cfg, deadline)
        coefficients, pairs = cat.fit_ranker(examples, catalogue, cfg, deadline)
        cache["ranker"] = catalogue, coefficients, pairs
    catalogue, coefficients, stats["training_pairs"] = cache["ranker"]
    row_cache = cache.setdefault("inferred", {})
    for mid in tqdm(pending, desc="Checking missing structures and listed challengers", miniters=5):
        board.check_deadline(deadline)
        ranking = ranks[mid]
        row_key = mid, tuple(ranking)
        if row_key in row_cache:
            if row_cache[row_key] is not None:
                offers[mid] = row_cache[row_key]
            stats["reused_inferences"] += 1
            continue
        views = cat.acquisition_views(spectra[mid])
        matrices = [paired_features(smiles, views, cfg) for smiles in ranking[:cfg["incumbent_depth"]]]
        if expanded:
            possible = expanded_candidates(ranking, views, catalogue, parents.get(mid, {}),
                                           library, cfg, deadline, stats)
            contenders = scored_contenders(ranking, views, matrices, possible, coefficients, cfg, deadline)
            offer = winning_offer(contenders, views, cfg)
            if fallback is not None and offer is None and mid not in fallback_locked:
                stats["deep_comparisons"] += 1
                depth = len(matrices)
                for rank, smiles in enumerate(ranking[depth:], start=depth + 1):
                    board.check_deadline(deadline)
                    values = paired_features(smiles, views, cfg)
                    if (values[:, -1] <= 1).any():
                        contenders.append((smiles, rank, "deep_listed_fragments", 0.0, values @ coefficients))
                deep = winning_offer(contenders, views, cfg)
                if deep and (deep[2]["old_rank"] or 0) > depth:
                    fallback[mid] = deep
        else:
            possible, scanned = missing_candidates(ranking, views, catalogue, parents.get(mid, {}),
                                                   library, cfg, deadline)
            stats["catalogue_candidates_screened"] += scanned
            rank2 = rank2_offer(ranking, views, matrices, coefficients, cfg)
            missing = missing_offer(possible, views, matrices, coefficients, cfg)
            # A missing proposal already beat the original rank-two structure.
            offer = missing or rank2
        stats["novel_candidates_ranked"] += len(possible)
        if offer:
            smiles, strength, detail = offer
            priority = float(np.exp(-np.logaddexp(0, -strength)))
            offers[mid] = smiles, priority, {**detail, "fragment_score": strength}
        row_cache[row_key] = offers.get(mid)
    return offers, dict(stats)
