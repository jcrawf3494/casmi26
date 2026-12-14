"""Paired replay of the PubChem challenger on the archived Exp_189 panel."""
from itertools import product

import numpy as np
import pandas as pd

from .pubchem_challenge import Candidate, catalogue_rows, challenge


def archived_v4b_order(keys, scores, pool_ids, popularity):
    """Reconstruct the Exp_193 control before applying either challenger."""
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
    ordered_scores = np.asarray(scores, dtype=np.float64)[indices]
    merit = (ordered_scores - ordered_scores.mean()) / max(ordered_scores.std(), 1e-9)
    merit += 0.15 * np.asarray(popularity)[indices]
    indices[in_pool] = indices[in_pool][np.argsort(-merit[in_pool], kind="stable")]
    return [keys[i] for i in indices]


def load_panel(path, main_order, limit):
    panel = pd.read_parquet(path / "pubchem_candidates.parquet", columns=[
        "molecule", "tier_row", "connectivity", "scorer_key", "log_substances", "log_pubmed",
    ])
    scores = pd.read_parquet(path / "panel_fpnet_scores.parquet",
                             columns=["molecule", "tier_row", "fold0_full"])
    if not panel[["molecule", "tier_row"]].equals(scores[["molecule", "tier_row"]]):
        raise ValueError("Catalogue and fingerprint evidence use different rows")
    panel["score"] = scores.fold0_full
    panel["docs"] = panel.log_substances.astype(float) + panel.log_pubmed.astype(float)
    proposals = {}
    for mid, group in panel.groupby("molecule", sort=False):
        keys = group.scorer_key.where(group.scorer_key.str.len().eq(14), group.connectivity).to_numpy()
        unique = {}
        for i, merit, spectral, docs in catalogue_rows(group.score, group.docs):
            if isinstance(keys[i], str) and len(keys[i]) == 14:
                unique.setdefault(keys[i], Candidate(keys[i], merit, spectral, docs))
                if len(unique) == limit:
                    break
        proposals[mid] = list(unique.values())
    main = pd.read_parquet(path / "main_candidates.parquet", columns=[
        "scenario", "molecule", "rank", "candidate_key", "ranker_score", "pool_row", "popularity", "lib_max",
    ])
    trials = {}
    for (mid, scenario), group in main.groupby(["molecule", "scenario"], sort=True):
        group = group.sort_values("rank")
        base = main_order(group.candidate_key.to_numpy(), group.ranker_score, group.pool_row, group.popularity)
        trials[mid, scenario] = base, proposals.get(mid, []), float(group.lib_max.iloc[0])
    return trials


def rr(ranking, truth):
    return 1 / (ranking.index(truth) + 1) if truth in ranking[:25] else 0.0


def summarize(frame, seed, draws):
    rng = np.random.default_rng(seed)
    result = {}
    for scenario, group in frame.groupby("scenario"):
        delta = group.after.to_numpy() - group.before.to_numpy()
        interval = np.quantile(rng.choice(delta, (draws, len(delta)), replace=True).mean(axis=1), [.025, .975])
        result[scenario] = {
            "molecules": len(group), "baseline": float(group.before.mean()), "challenger": float(group.after.mean()),
            "delta": float(delta.mean()), "delta_ci95": list(map(float, interval)),
            "changed_leaders": int(group.changed.sum()), "helped": int((delta > 0).sum()),
            "hurt": int((delta < 0).sum()), "new_answers_at_one": int(group.recovered.sum()),
            "correct_leaders_displaced": int(((group.before == 1) & (group.after < 1)).sum()),
        }
    return result


def replay(trials, config):
    ids = sorted({mid for mid, _ in trials})
    shuffled = np.random.default_rng(config["seed"]).permutation(ids)
    development = set(shuffled[:len(ids)//2])
    grid = [None] + [dict(library_cutoff=library, min_spectral=spectral, min_incumbent_gap=gap,
                          min_merit=config["min_merit"], min_docs=config["min_docs"])
                     for library, spectral, gap in product(config["library_cutoffs"],
                                                           config["spectral_cutoffs"], config["incumbent_gaps"])]
    rows = []
    for (mid, scenario), (base, candidates, lib) in trials.items():
        before = rr(base, mid)
        for i, rule in enumerate(grid):
            ranking, changed = challenge(base, candidates, lib, rule) if rule is not None else (base[:25], None)
            rows.append((mid, scenario, i, before, rr(ranking, mid), changed is not None,
                         bool(changed and before == 0 and ranking[0] == mid)))
    table = pd.DataFrame(rows, columns=["molecule", "scenario", "rule", "before", "after", "changed", "recovered"])
    removed = "structure_removed_from_pool"
    tune = table[table.molecule.isin(development)].assign(delta=lambda df: df.after - df.before)
    means = tune.pivot_table(index="rule", columns="scenario", values="delta", aggfunc="mean")
    safe = means.loc[(means.drop(columns=removed) >= -config["in_pool_loss_budget"]).all(axis=1)]
    chosen = int(safe[removed].idxmax())
    audit = table.loc[~table.molecule.isin(development) & table.rule.eq(chosen)]
    return {"rule": grid[chosen], "development": summarize(tune[tune.rule.eq(chosen)], config["seed"], config["draws"]),
            "audit": summarize(audit, config["seed"], config["draws"])}, means


def replay_challenger_placements(trials, rule, seed, draws):
    """Compare the frozen Exp_193 challenger at ranks one and two on its audit split."""
    ids = sorted({mid for mid, _ in trials})
    shuffled = np.random.default_rng(seed).permutation(ids)
    audit_ids = set(shuffled[len(ids) // 2:])
    rows = []
    for (mid, scenario), (base, candidates, library_max) in trials.items():
        if mid not in audit_ids:
            continue
        promoted, proposal = challenge(base, candidates, library_max, rule)
        protected = [base[0], promoted[0], *promoted[2:]] if proposal else promoted
        before = rr(base, mid)
        assert not proposal or (protected[0] == base[0] and set(protected) == set(promoted))
        for placement, ranking in ((1, promoted), (2, protected)):
            after = rr(ranking, mid)
            rows.append((scenario, placement, before, after, bool(proposal),
                         bool(proposal and ranking[0] != base[0]), before == 0 and after == 1))
    table = pd.DataFrame(rows, columns=[
        "scenario", "placement", "before", "after", "applied", "changed", "recovered",
    ])
    result = {}
    for placement, group in table.groupby("placement"):
        summary = summarize(group, seed, draws)
        for scenario, subset in group.groupby("scenario"):
            row = summary[scenario]
            row["insertions"] = int(subset.applied.sum())
            row["new_answers_in_top25"] = int(((subset.before == 0) & (subset.after > 0)).sum())
            row["answers_lost_from_top25"] = int(((subset.before > 0) & (subset.after == 0)).sum())
        result[f"rank_{placement}"] = summary
    return result
