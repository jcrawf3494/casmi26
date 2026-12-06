"""Local labeled replay. The Kaggle submission does not load these data."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "casmi"))
from panel_retrieval import main_order, catalogue_order, combine

parser = argparse.ArgumentParser()
parser.add_argument("panel", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
read = lambda file, cols: pd.read_parquet(args.panel / (file + ".parquet"), columns=cols)
main = read("main_candidates", ["scenario","molecule","rank","candidate_key","ranker_score","pool_row","popularity","lib_max"])
pc = read("pubchem_candidates", ["molecule","tier_row","connectivity","scorer_key","log_substances","log_pubmed"])
fold = read("panel_fpnet_scores", ["molecule","tier_row","fold0_full"])
assert pc[["molecule","tier_row"]].equals(fold[["molecule","tier_row"]])
pc["score"] = fold.fold0_full
pc["docs"] = pc.log_substances.astype(float) + pc.log_pubmed.astype(float)
proposals = {}
for mid, group in pc.groupby("molecule", sort=False):
    indices, merits = catalogue_order(group.score.to_numpy(), group.docs.to_numpy())
    keys = group.scorer_key.where(group.scorer_key.str.len() == 14, group.connectivity).to_numpy()
    docs = group.docs.to_numpy()
    winners = {}
    for i, merit in zip(indices, merits):
        if keys[i]:
            winners.setdefault(keys[i], (keys[i], merit, docs[i]))
        if len(winners) == 55:
            break
    proposals[mid] = list(winners.values())

def rr(keys, truth):
    return 1 / (keys.index(truth) + 1) if truth in keys[:25] else 0

rows = []
for (mid, sc), g in main.groupby(["molecule","scenario"]):
    g = g.sort_values("rank")
    base = main_order(g.candidate_key.to_numpy(), g.ranker_score, g.pool_row, g.popularity)
    record = {"molecule":mid, "scenario":sc, "primary":rr(base, mid)}
    for threshold in (float("inf"), 5., 6., 7.):
        ranks = combine(base, proposals.get(mid, []), g.lib_max.iloc[0], threshold)
        record[str(threshold)] = rr(ranks, mid)
    rows.append(record)
results = pd.DataFrame(rows)
ids = sorted(results.molecule.unique())
assert len(ids) == 250 and len(results) == 3 * len(ids)
rng = np.random.default_rng(585)
dev = set(rng.permutation(ids)[:125])
tuning = results[results.molecule.isin(dev)]
alternatives = ["inf", "7.0", "6.0", "5.0"]
# Select once on development identities, under a 0.005 in-pool MRR-loss constraint.
by_scenario = tuning.groupby("scenario")[alternatives].mean()
safe = [t for t in alternatives if all(by_scenario.loc[s,t] >= by_scenario.loc[s,"inf"] - .005
        for s in by_scenario.index if s != "structure_removed_from_pool")]
chosen = max(safe, key=lambda t:tuning[t].mean())
audit = results[~results.molecule.isin(dev)]
out = {"n_development":len(dev),"n_audit":audit.molecule.nunique(),"threshold":chosen,"seed":585,
       "development":by_scenario.to_dict(),"audit":{}}
for scenario, group in audit.groupby("scenario"):
    delta = (group[chosen] - group["inf"]).to_numpy()
    ci = np.quantile(rng.choice(delta, (2000,len(delta)), replace=True).mean(1), [.025,.975])
    out["audit"][scenario] = {"primary":group.primary.mean(),"gentle":group["inf"].mean(),"selected":group[chosen].mean(),
        "wins":int((delta > 0).sum()),"losses":int((delta < 0).sum()),"paired_ci":ci.tolist()}
print(json.dumps(out, indent=2))
args.output.write_text(json.dumps(out, indent=2)+"\n", encoding="utf8")
