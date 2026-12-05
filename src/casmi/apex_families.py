"""Joint rank-one assignment for measured molecular families."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from rdkit.Chem import rdMolDescriptors
from tqdm.auto import tqdm

from . import apex_board as board, apex_fragments as frag, mined_edits as edits
from .metric import smiles_to_inchikey14


@dataclass(frozen=True)
class FamilyLink:
    left: str
    right: str
    left_spectrum: frag.Spectrum
    right_spectrum: frag.Spectrum
    match: float


def neutral(spec, cfg):
    return spec.precursor - frag.PRECURSOR_OFFSETS[spec.adduct] - cfg["offsets_da"][spec.adduct]


@lru_cache(maxsize=8192)
def exact_mass(smiles):
    mol = edits.prepare(smiles)
    return rdMolDescriptors.CalcExactMolWt(mol) if mol is not None else float("inf")


def measured_links(spectra, deltas, cfg, deadline):
    """Find same-adduct, mass-compatible pairs with measured shifted and unchanged peaks."""
    groups = defaultdict(list)
    for mid, measurements in sorted(spectra.items()):
        for spec in measurements:
            if spec.adduct in board.EDIT_ADDUCTS:
                groups[spec.adduct].append((mid, spec))
    steps = np.unique(np.abs(deltas))
    links = {}
    for group in groups.values():
        group.sort(key=lambda row: row[1].precursor)
        precursor = np.array([spec.precursor for _, spec in group])
        for i, (mid, spec) in enumerate(group):
            board.check_deadline(deadline)
            windows = spec.precursor + steps
            pad = cfg["link_da"] + windows * cfg["parent_ppm"] * 1e-6
            lo = np.searchsorted(precursor, windows - pad)
            hi = np.searchsorted(precursor, windows + pad, side="right")
            neighbors = sorted({j for a, b in zip(lo, hi) for j in range(max(i + 1, a), b)})
            for j in neighbors:
                other, reference = group[j]
                if mid == other:
                    continue
                if spec.energy and reference.energy:
                    if min(abs(a - b) for a in spec.energy for b in reference.energy) > cfg["energy_tolerance"]:
                        continue
                match = board.measured_match(reference, spec, reference.precursor - spec.precursor, cfg)
                if match < cfg["link_match"]:
                    continue
                first, second = sorted((mid, other))
                if (first, second) not in links or match > links[first, second].match:
                    a, b = (spec, reference) if mid == first else (reference, spec)
                    links[first, second] = FamilyLink(first, second, a, b, match)
    return sorted(links.values(), key=lambda link: (-link.match, link.left, link.right))


def connected_families(links, cfg):
    """Bound the size of each assignment problem using the strongest links first."""
    membership, degrees, accepted = {}, defaultdict(int), []
    for link in links:
        a, b = link.left, link.right
        combined = membership.get(a, {a}) | membership.get(b, {b})
        if len(combined) > cfg["max_family_size"] or max(degrees[a], degrees[b]) >= cfg["max_degree"]:
            continue
        for member in combined:
            membership[member] = combined
        degrees[a] += 1
        degrees[b] += 1
        accepted.append(link)
        if len(accepted) >= cfg["max_links"]:
            break
    families = defaultdict(list)
    for link in accepted:
        families[tuple(sorted(membership[link.left]))].append(link)
    return sorted(families.items())


def scored_products(parent, query, reference, library, cfg, deadline):
    """Consider mass-correct mined products and demand localization in both spectra."""
    target = neutral(query, cfg)
    mass = exact_mass(parent)
    if not np.isfinite(mass):
        return
    if abs(mass - neutral(reference, cfg)) > cfg["parent_da"] + mass * cfg["parent_ppm"] * 1e-6:
        return
    products = edits.products(parent, target, library, cfg, two_step=False)
    shortlist = sorted(products, key=lambda s: (-products[s][0], s))[:cfg["products_per_parent"]]
    for product in shortlist:
        board.check_deadline(deadline)
        score = board.route_localization(parent, product, mass, query, reference, cfg)
        key = smiles_to_inchikey14(product)
        if key is not None and score >= cfg["min_localization"]:
            yield key, product, score


def keep_best(options, key, product, evidence):
    previous = options.get(key)
    if previous is None or evidence > previous[0]:
        options[key] = evidence, product


def best_options(options, limit):
    return sorted(options.items(), key=lambda entry: (-entry[1][0], entry[0]))[:limit]


def training_products(parents, library, cfg, deadline):
    candidates = {}
    for parent, (match, query, reference) in sorted(parents.items()):
        for key, product, support in scored_products(parent, query, reference, library, cfg, deadline):
            keep_best(candidates, key, product, match * support)
    return dict(best_options(candidates, cfg["training_candidates"]))


def edge_scores(link, sources, proposals, library, cfg, deadline):
    scores = {}
    orientations = [
        (link.left, link.right, link.left_spectrum, link.right_spectrum, False),
        (link.right, link.left, link.right_spectrum, link.left_spectrum, True),
    ]
    for source, target, reference, query, reverse in orientations:
        for parent_key, parent in sources[source].items():
            for key, product, support in scored_products(parent, query, reference, library, cfg, deadline):
                pair = (key, parent_key) if reverse else (parent_key, key)
                strength = link.match * support
                scores[pair] = max(scores.get(pair, 0.0), strength)
                keep_best(proposals[target], key, product, strength)
    return scores


def individual_support(candidate, spectra, cfg):
    # Equal weight for distinct acquisition views, including different collision energies.
    scores = defaultdict(list)
    for spec in spectra:
        scores[spec.adduct, spec.energy].append(float(spec.weight @ frag.support(candidate, spec, cfg)))
    return float(np.mean([np.mean(group) for group in scores.values()])) if scores else 0.0


def candidate_scores(choices, ranked, observed, measured, cfg):
    rank_by_key = {smiles_to_inchikey14(smiles): rank for rank, smiles in enumerate(ranked)}
    leader_support = individual_support(ranked[0], observed, cfg)
    scores = {}
    for key, smiles in choices.items():
        rank = rank_by_key.get(key, cfg["top_k"])
        coverage = individual_support(smiles, observed, cfg)
        if rank and coverage < leader_support - cfg["max_individual_loss"]:
            continue
        measured_bonus = measured.get(key, (0.0, None))[0] * cfg["training_weight"]
        scores[key] = coverage - cfg["rank_cost"] * np.log1p(rank) + measured_bonus
    return scores


def solve_family(unary, edges, control, cfg):
    """Enumerate the bounded family and require measured edge evidence for every change."""
    order = sorted(unary)

    def evidence(state):
        return {edge: scores.get((state[edge[0]], state[edge[1]]), 0.0)
                for edge, scores in edges.items()}

    def score(state, links):
        return (sum(unary[mid][key] for mid, key in state.items())
                + cfg["edge_weight"] * sum(links.values()))

    incumbent = score(control, evidence(control))
    alternatives = []
    for keys in product(*(unary[mid] for mid in order)):
        state = dict(zip(order, keys))
        changed = {mid for mid in state if state[mid] != control[mid]}
        if not changed:
            continue
        links = evidence(state)
        supported = {mid for edge, support in links.items()
                     if support >= cfg["min_edge_evidence"] for mid in edge}
        if changed <= supported:
            alternatives.append((score(state, links) - incumbent, keys))
    if not alternatives:
        return None
    alternatives.sort(key=lambda alternative: (-alternative[0], alternative[1]))
    gain, keys = alternatives[0]
    rival_gain = alternatives[1][0] if len(alternatives) > 1 else 0.0
    if gain < cfg["min_family_gain"] or gain - max(0.0, rival_gain) < cfg["min_family_margin"]:
        return None
    return gain, {mid: key for mid, key in zip(order, keys) if control[mid] != key}


def family_problem(members, edges, ranks, spectra, parents, anchors, library, cfg, deadline):
    leaders = {mid: smiles_to_inchikey14(ranks[mid][0]) for mid in members}
    measured = {mid: training_products(parents.get(mid, {}), library, cfg, deadline)
                for mid in members if mid not in anchors}
    sources = {mid: {smiles_to_inchikey14(s): s for s in ranks[mid][:cfg["top_k"]]} for mid in members}
    for mid in members:
        if mid in anchors:
            sources[mid] = {leaders[mid]: ranks[mid][0]}
        else:
            sources[mid].update({key: product for key, (_, product) in measured[mid].items()
                                 if key not in sources[mid]})
    proposals = defaultdict(dict)
    scores = {(edge.left, edge.right): edge_scores(edge, sources, proposals, library, cfg, deadline)
              for edge in edges}
    if not any(scores.values()):
        return None
    for mid in members:
        if mid not in anchors:
            new = {key: row for key, row in proposals[mid].items() if key not in sources[mid]}
            sources[mid].update({key: product for key, (_, product)
                                 in best_options(new, cfg["linked_candidates"])})
    unary = {mid: candidate_scores(sources[mid], ranks[mid], spectra[mid], measured.get(mid, {}), cfg)
             for mid in members}
    return sources, unary, scores


def family_offers(ranks, spectra, train, library_path, cfg, deadline, *, locked=(), cache=None):
    if cache is None:
        cache = {}
    if "inputs" not in cache:
        library, deltas = board.read_edits(library_path, cfg)
        links = measured_links(spectra, deltas, cfg, deadline)
        families = connected_families(links, cfg)
        active = {mid for members, _ in families for mid in members}
        anchor_hits = {}
        parents = {}
        if active:
            requests = board.parent_requests({mid: spectra[mid] for mid in sorted(active)}, np.r_[0.0, deltas])
            parents, _ = board.scan_references(train, requests, {**cfg, "reference_view_min": cfg["anchor_match"]},
                                               deadline, exact_hits=anchor_hits)
        cache["inputs"] = library, len(links), families, active, parents, anchor_hits
    library, n_links, families, active, parents, anchor_hits = cache["inputs"]
    leaders = {mid: smiles_to_inchikey14(ranks[mid][0]) for mid in active}
    anchors = {mid for mid in active if leaders[mid] in anchor_hits.get(mid, {})}
    anchors.update(active.intersection(locked))
    stats = {"candidate_links": n_links, "families_evaluated": len(families),
             "family_molecules": len(active), "anchors": len(anchors), "families_changed": 0, "novel_leaders": 0}
    problems = cache.setdefault("problems", {})
    accepted = []
    for members, edges in tqdm(families, desc="Solving joint structure assignments", miniters=5):
        board.check_deadline(deadline)
        key = tuple((mid, tuple(ranks[mid]), mid in anchors) for mid in members)
        if key not in problems:
            problems[key] = family_problem(members, edges, ranks, spectra, parents, anchors, library, cfg, deadline)
        if problems[key] is None:
            continue
        sources, unary, scores = problems[key]
        solution = solve_family(unary, scores, {mid: leaders[mid] for mid in members}, cfg)
        if solution:
            gain, chosen = solution
            decisions = {}
            for mid, key in chosen.items():
                old_keys = [smiles_to_inchikey14(smiles) for smiles in ranks[mid]]
                old_rank = old_keys.index(key) + 1 if key in old_keys else None
                decisions[mid] = (sources[mid][key], gain, {"old_rank": old_rank, "family": list(members)})
            accepted.append((gain, members, decisions))

    offers = {}
    for _, _, decisions in sorted(accepted, key=lambda entry: (-entry[0], entry[1])):
        if len(offers) + len(decisions) <= cfg["max_changes"]:
            offers.update(decisions)
            stats["families_changed"] += 1
    stats["novel_leaders"] = sum(detail["old_rank"] is None for _, _, detail in offers.values())
    return offers, stats
