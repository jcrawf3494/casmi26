"""Exp_202. Only development labels enter training. No neural checkpoints loaded."""
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from .open_rank import feature_rows, fit, probabilities, combine, rescue
from .pubchem_replay import archived_v4b_order, rr, summarize
from .pubchem_challenge import challenge, catalogue_rows, Candidate
from .locked_fusion_runtime import split_verification_views


def coverage(path):
    data = pd.read_parquet(path, columns=["molecule_id","ionization_mode","collision_energy_ev","adduct"])
    positive = data.ionization_mode.str.lower().str.startswith("pos").groupby(data.molecule_id).all()
    selection = data[data.molecule_id.isin(positive[positive].index)]
    train, test = split_verification_views(selection)
    assert set(train.molecule_id) == set(test.molecule_id)
    return dict(molecules=len(positive), positive_only=int(positive.sum()),
                exp198_view_ceiling=int(train.molecule_id.nunique()))


def load_archive(path, cfg):
    table = pd.read_parquet(path/"pubchem_candidates.parquet", columns=[
        "molecule","tier_row","scorer_key","connectivity","log_substances","log_pubmed","log_patents"])
    scores = pd.read_parquet(path/"panel_fpnet_scores.parquet", columns=["molecule","tier_row","fold0_full"])
    if not table[["molecule","tier_row"]].equals(scores[["molecule","tier_row"]]):
        raise ValueError("Mismatched candidate and spectrum rows")
    table["spectral"] = scores.fold0_full
    keys = pd.read_parquet(path/"panel_metric_identities.parquet", columns=["molecule","tier_row","scorer_key"])
    table = table.merge(keys, on=["molecule","tier_row"], how="left", validate="many_to_one", suffixes=("", "_checked"))
    windows, previous = {}, {}
    for mid, g in tqdm(table.groupby("molecule", sort=True), desc="Mass windows"):
        idx, x = feature_rows(g.spectral, g.log_substances, g.log_pubmed, g.log_patents, cfg["shortlist"])
        short = g.iloc[idx]
        ids = short.scorer_key_checked.fillna(short.scorer_key)
        known = ids.str.len().eq(14)
        windows[mid] = (x, ids.where(known, short.connectivity).to_numpy(), known.to_numpy())
        # Reproduce Exp_193's original preprocessing, including the connectivity fallback.
        docs = g.log_substances.astype(float) + g.log_pubmed.astype(float)
        original = g.scorer_key.where(g.scorer_key.str.len().eq(14), g.connectivity).to_numpy()
        items = {}
        for j, merit, spectral, doc in catalogue_rows(g.spectral, docs):
            key = original[j]
            if isinstance(key, str) and len(key) == 14:
                items.setdefault(key, Candidate(key, merit, spectral, doc))
                if len(items) == cfg["previous_limit"]:
                    break
        previous[mid] = list(items.values())
    main = pd.read_parquet(path/"main_candidates.parquet", columns=[
        "scenario","molecule","rank","candidate_key","ranker_score","pool_row","popularity","lib_max"])
    trials = {}
    for (mid, scenario), g in main.groupby(["molecule","scenario"], sort=True, observed=True):
        g = g.sort_values("rank", kind="stable")
        base = archived_v4b_order(g.candidate_key.to_numpy(), g.ranker_score, g.pool_row, g.popularity)
        trials[mid, scenario] = (base[:25], float(g.lib_max.iloc[0]), previous.get(mid, []))
    # Queries without a mass window are misses. Preserve them in both halves.
    for m, _ in trials:
        windows.setdefault(m, (np.empty((0, 7)), np.array([], str), np.array([], bool)))
    if set(windows) != {m for m, _ in trials} or len(trials) != 3 * len(windows):
        raise ValueError("Missing scenario or query")
    return windows, trials, len(table)


def rank_window(window, weights):
    x, keys, checked = window
    prob = probabilities(x, weights)
    distinct = {}
    for j in np.argsort(-prob, kind="stable"):
        if keys[j] and keys[j] not in distinct:
            distinct.setdefault(keys[j], j)
    top = list(distinct.values())[:25]
    # Unverified metric identities count as misses and still occupy a slot.
    return [(keys[j] if checked[j] else f"unverified-{j}", float(prob[j])) for j in top]


def choose_policy(windows, trials, dev, cfg):
    """Select the most productive policy with no average in-pool loss in development."""
    by_mid = {}
    for fold in tqdm(np.array_split(dev, cfg["folds"]), desc="Development folds"):
        w, _ = fit([(windows[m][0], (windows[m][1] == m) & windows[m][2])
                    for m in dev if m not in fold], cfg["l2"])
        by_mid.update({m: rank_window(windows[m], w) for m in fold})
    options = []
    for positions in cfg["policy_schedules"]:
        for threshold in cfg["policy_thresholds"]:
            params = dict(entry_positions=positions, promotion_threshold=threshold)
            gains = {}
            for (m, scenario), (base, lib, _) in trials.items():
                if m in by_mid:
                    order = rescue(base, by_mid[m], lib, {**cfg, **params})
                    gains.setdefault(scenario, []).append(rr(order, m) - rr(base, m))
            removed = np.mean(gains.pop("structure_removed_from_pool"))
            if all(np.mean(g) >= 0 for g in gains.values()):
                options.append((removed, -len(positions), threshold, params))
    if not options or max(options)[0] <= 0:
        return dict(entry_positions=[], promotion_threshold=1.1)
    return max(options)[-1]


def run(windows, trials, cfg):
    ids = np.random.default_rng(cfg["split_seed"]).permutation(sorted(windows))
    dev, report = np.array_split(ids, 2)
    policy = choose_policy(windows, trials, dev, cfg)
    weights, used = fit([(windows[m][0], (windows[m][1] == m) & windows[m][2]) for m in dev], cfg["l2"])
    rows = []
    unknown, shortfalls = 0, 0
    for mid in report:
        ranked = rank_window(windows[mid], weights)
        unknown += sum(k.startswith("unverified-") for k, _ in ranked)
        shortfalls += len(ranked) < 25
        for (m, scenario), (base, library, previous) in trials.items():
            if m != mid:
                continue
            versions = {"independent": [k for k, _ in ranked],
                        "rescue": rescue(base, ranked, library, {**cfg, **policy}),
                        "locked": combine(base, ranked, library, cfg, False),
                        "open": combine(base, ranked, library, cfg, True)}
            old, _ = challenge(base, previous, library, cfg["previous_rule"])
            current = versions["rescue"]
            rows.append((scenario, "rescue_vs_exp193", rr(old, m), rr(current, m), old[:1] != current[:1],
                         rr(old, m) == 0 and rr(current, m) == 1, old != current, len(base) < 25))
            for version, ranking in versions.items():
                if len(set(ranking)) != len(ranking):
                    raise ValueError("Repeated identity")
                before, after = rr(base, m), rr(ranking, m)
                rows.append((scenario, version, before, after, base[:1] != ranking[:1],
                             before == 0 and after == 1, base != ranking, len(base) < 25))
    df = pd.DataFrame(rows, columns=["scenario","version","before","after","changed","recovered","edited","short"])
    results = dict(weights=weights, policy=policy, training_count=used, development=len(dev), audit=len(report),
                   empty_windows=sum(not len(x) for x, _, _ in windows.values()),
                   unverified_top25_slots=unknown, short_catalogue_lists=shortfalls, arms={})
    for version, group in df.groupby("version"):
        summary = summarize(group, cfg["seed"], cfg["draws"])
        complete = summarize(group[~group.short], cfg["seed"], cfg["draws"])
        for scenario, sub in group.groupby("scenario"):
            summary[scenario].update(
                full_controls_only=complete[scenario],
                changed_lists=int(sub.edited.sum()), short_controls=int(sub.short.sum()),
                new_hits=int(((sub.before == 0) & (sub.after > 0)).sum()),
                lost_hits=int(((sub.before > 0) & (sub.after == 0)).sum()),
                new_leaders=int(((sub.before < 1) & (sub.after == 1)).sum()))
        results["arms"][version] = summary
    return results
