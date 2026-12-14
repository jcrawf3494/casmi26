"""List construction and teacher-forced spectrum specificity for submissions F/G/H."""
from collections import defaultdict
import math
import numpy as np
import torch
from . import duel_rank as duel


def token_logp(gen, items):
    """One mean causal log probability per target, including training newline and EOS."""
    with torch.inference_mode():
        fp, ids, attention, labels = gen.batch(items)
        prefix = labels.new_full((len(items), gen.k), -100)
        y = torch.cat((prefix, labels), dim=1)[:, 1:]
        mask = torch.cat((attention.new_ones(prefix.shape), attention), dim=1)
        logits = gen.base(inputs_embeds=gen._embed(fp, ids), attention_mask=mask,
                          use_cache=False, return_dict=True).logits
        # Avoid a float32 copy of the entire prompt times the Qwen vocabulary.
        valid = y.ne(-100)
        rows, cols = valid.nonzero(as_tuple=True)
        losses = -torch.nn.functional.cross_entropy(logits[rows, cols].float(), y[valid], reduction="none")
        sizes = valid.sum(1).tolist()
        if min(sizes) <= 0 or not torch.isfinite(losses).all():
            raise ValueError("Invalid target likelihoods")
        return np.array([x.mean().item() for x in losses.split(sizes)])


def controls(fp, background, count, seed):
    """Destroy bit identity within bands of comparable prevalence. Preserve softness."""
    order = np.argsort(background, kind="stable").reshape(16, -1)
    rng = np.random.default_rng(seed)
    for _ in range(count):
        control = fp.copy()
        for band in order:
            control[band] = fp[rng.permutation(band)]
        yield control


def specificity(gen, candidates, fp, background, relative, cfg):
    # Each string is scored with precisely the same prompt under every control.
    inputs = [fp, *controls(fp, background, cfg["controls"], cfg["seed"])]
    items = [(v, c["formula"], relative, c["smiles"]) for c in candidates for v in inputs]
    batch = cfg["score_batch"]
    values = np.concatenate([token_logp(gen, items[i:i+batch]) for i in range(0,len(items),batch)])
    values = values.reshape(len(candidates), len(inputs))
    return values[:,0] - values[:,1:].mean(axis=1)


def peaks(mz, intensity, precursor, limit):
    mz, intensity = np.asarray(mz, float), np.asarray(intensity, float)
    keep = (mz > 0) & np.isfinite(mz) & (intensity > 0) & np.isfinite(intensity)
    keep &= np.abs(mz-precursor) > 1.5
    ix = np.flatnonzero(keep)
    ix = ix[np.argsort(-intensity[ix], kind="stable")[:limit]]
    ix = ix[np.argsort(mz[ix])]
    norm = np.sqrt(intensity[ix].sum())
    return mz[ix], np.sqrt(intensity[ix])/max(1e-12, norm)


def cosine(a, b, cfg):
    """One-to-one peak matches. Require several ions for strong reference protection."""
    x, wx = a
    y, wy = b
    if not len(x) or not len(y):
        return 0.
    j = y.searchsorted(x)
    tol = np.maximum(cfg["ref_floor"], cfg["ref_ppm"]*x*1e-6)
    pairs = []
    for k in [j-1,j]:
        hits = np.flatnonzero((k>=0) & (k<len(y)) & (np.abs(y[k.clip(0,len(y)-1)]-x)<=tol))
        pairs.extend((wx[i]*wy[k[i]],i,k[i]) for i in hits)
    seen_x, seen_y, total = set(), set(), 0.
    for val,i,k in sorted(pairs,reverse=True):
        if i not in seen_x and k not in seen_y:
            seen_x.add(i)
            seen_y.add(k)
            total += val
    return float(min(1.,total)*min(1.,len(seen_x)/cfg["ref_ions"]))


def references(train, queries, cfg):
    """Stream only needed columns. Compare same-adduct spectra, aggregate by acquisition."""
    from pyarrow import parquet as pq
    from tqdm.auto import tqdm
    index = defaultdict(list)
    for mid, frame in queries.items():
        for row in frame.itertuples(index=False):
            p = float(row.precursor_mz)
            if not np.isfinite(p):
                continue
            energy = np.asarray(row.collision_energy_ev,float).reshape(-1)
            group = (row.adduct,tuple(np.unique(energy[np.isfinite(energy)])))
            pair = peaks(row.ms2_mzs,row.ms2_normalized_intensities,p,cfg["max_peaks"])
            index[row.adduct].append((p,mid,group,pair))
    matches = defaultdict(lambda:defaultdict(dict))
    columns = ["normalized_smiles","adduct","precursor_mz","ms2_mzs","ms2_normalized_intensities"]
    file = pq.ParquetFile(train)
    ordered = {}
    for adduct, rows in index.items():
        rows.sort(key=lambda x:x[0])
        ordered[adduct] = (np.array([r[0] for r in rows]), rows)
    batches = file.iter_batches(batch_size=8192, columns=columns)
    for batch in tqdm(batches, total=math.ceil(file.metadata.num_rows/8192),desc="Measured library"):
        for ad,g in batch.to_pandas().groupby("adduct",sort=False,observed=True):
            if ad not in ordered:
                continue
            mz, queries_ad = ordered[ad]
            p = g.precursor_mz.to_numpy(dtype=float)
            delta = np.maximum(cfg["ref_floor"],p*cfg["ref_ppm"]*1e-6)
            lo,hi = mz.searchsorted(p-delta),mz.searchsorted(p+delta,side="right")
            for i in np.flatnonzero((hi>lo)&np.isfinite(p)):
                r = g.iloc[i]
                pair = peaks(r.ms2_mzs,r.ms2_normalized_intensities,p[i],cfg["max_peaks"])
                for _,mid,view,query in queries_ad[lo[i]:hi[i]]:
                    value = cosine(query,pair,cfg)
                    if value >= cfg["ref_min"]:
                        best = matches[mid][str(r.normalized_smiles)]
                        best[view] = max(value,best.get(view,0.))
    return {mid:{s:max(v.values()) for s,v in by_s.items()} for mid,by_s in matches.items()}


def rank(rows, cfg):
    """Use actual evidence scores, not Qwen generation order or counts as a rank."""
    by_quality = sorted(rows, key=lambda r:-r["ref"])
    shield = (by_quality[0]["ref"] >= cfg["library_cutoff"] and
              by_quality[0]["ref"]-by_quality[1]["ref"] >= cfg["ref_gap"])
    for r in rows:
        prior = cfg["formula_bonus"] / r["formula_rank"] if r["formula_rank"] else 0.
        # Bounded offsets keep genuinely close candidates competitive across sources.
        r["score"] = (r["neural"] + prior + cfg["reference_weight"]*r["ref"]**2
                      + cfg["pc_weight"]*r["pc"] - cfg["alternate_penalty"]*r["alternate"]
                      - cfg["mass_penalty"]*min(r["ppm"]/cfg["ppm"],2.)
                      - cfg["fill_penalty"]*r["filler"])
    rows.sort(key=lambda r:(-r["score"],r["key"]))
    if shield:
        rows.insert(0,rows.pop(rows.index(by_quality[0])))
    return bool(shield)


def challenge(rows, gains, frame, shield, cfg):
    """Compare the leader's isomers in their original slots. Never move a shielded leader."""
    slots = sorted(gains)
    if not slots:
        return {}
    assert slots[0] == 0 and len({rows[i]["formula"] for i in slots}) == 1
    before = [rows[i] for i in slots]
    direct = {}
    if cfg["arm"]=="H":
        conditions,_ = duel.views(frame,cfg)
        _,direct = duel.tournament([r["smiles"] for r in before],conditions,cfg)
    decisions, adjusted = [], []
    for j,i in enumerate(slots):
        r = rows[i]
        proof = direct.get(j,{})
        fragment_win = (proof.get("margin",0.)>=cfg["min_margin"] and
                        proof.get("views",0)>=cfg["min_views"] and
                        proof.get("diagnostic_ions",0)>=cfg["min_ions"] and
                        proof.get("wins",0)>=math.ceil((len(slots)-1)/2))
        better = float(gains[i]-gains[0])
        # Require a measured match or a retrieval model plus direct fingerprint evidence.
        corroborated = (r["ref"] >= cfg["ref_support"] or
                        (r["bits"] > rows[0]["bits"] and
                         (r["scratch"] > rows[0]["scratch"] or r["compact"] > rows[0]["compact"])))
        credible = (better >= cfg["min_gain"] and (corroborated or fragment_win))
        if cfg["arm"]=="H" and proof.get("margin",0.) < -cfg["min_margin"]:
            credible = False
        bonus = cfg["gain_weight"]*np.clip(better,-cfg["gain_cap"],cfg["gain_cap"])
        value = r["score"]+float(bonus)+cfg["duel_bonus"]*fragment_win
        allowed = bool(credible and not shield and value>rows[0]["score"])
        adjusted.append((value,allowed))
        decisions.append(dict(key=r["key"],gain=float(gains[i]),delta=better,can_win=allowed,
                              support=bool(corroborated),fragment=proof))
    order = sorted(range(len(slots)), key=lambda j:-adjusted[j][0])
    first = next((j for j in order if adjusted[j][1]),0)
    order.remove(first)
    for i,j in zip(slots,[first]+order):
        rows[i] = before[j]
    return dict(duels=decisions,winner=rows[0]["key"])
