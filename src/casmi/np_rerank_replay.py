"""exp_196: replay the frozen exp_178 isomer ranker in slots 2-5 of our own Enveda NP lists (Author: J).

Our own pipeline (the four exp_076 v2 checkpoints with the exp_077 blend weights, as exp_190 scored
them) ranks the held-out `enveda-np-examples` molecules of the exp_074 split. Its ordered top 25 are
written first, under opaque query ids and with every label column dropped from the spectra the ranker
reads, so the reranking step cannot see an answer. The frozen exp_178 checkpoint then reorders, inside
their own slots, the candidates at ranks 2-5 that share the leader's formula; rank 1 never moves. Only
afterwards are the known structures joined, for paired MRR@25 against the unchanged ordering.

Both halves are held out: the exp_074 split kept these molecules out of the base models' training, and
exp_178 holds every `enveda-np-examples` structure in its report role, so neither model trained on them.
This is a local diagnostic; nothing here writes a submission.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import np_holdout_eval as ne, sprint_data as sd, sprint_fusion as sf, sprint_io as sio, \
    sprint_train as st, timstof_isomer as ti

BASE_LISTS_FILE = "exp196_base_lists.parquet"
RERANKED_LISTS_FILE = "exp196_reranked_lists.parquet"
QUERIES_FILE = "exp196_queries.parquet"
DECISIONS_FILE = "exp196_decisions.json"
PER_MOLECULE_FILE = "exp196_per_molecule.parquet"
METRICS_FILE = "exp196_metrics.json"

SPECTRUM_COLUMNS = ("adduct", "precursor_mz", "collision_energy_ev", "ms2_mzs",
                    "ms2_normalized_intensities", "instrument_type")
LABEL_COLUMNS = ("normalized_smiles", "inchikey14", "inchikey", "molecular_formula")


def newest(root, pattern):
    """The most recently modified path under `root` matching `pattern`, or None."""
    found = sorted(Path(root).glob(pattern), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def locate(work, configured, pattern, what):
    """The configured path if it exists, else the newest match of `pattern` under `work`."""
    path = ne.resolve(work, configured) if configured else None
    if path is not None and path.exists():
        return path, f"configured {what}"
    found = newest(work, pattern)
    if found is None:
        raise FileNotFoundError(f"no {what} found: set it in CONFIG (tried {path} and {work}/{pattern})")
    return found, f"newest {what} under {work}/{pattern}"


# ---- our own pipeline: the ordered top 25, written before any label is joined ---------------------

def base_lists(cfg, paths):
    """Blend the exp_076 v2 checkpoints over the held-out Enveda queries; return (lists, labels, info)."""
    work = paths.WORK
    cache = sd.Cache(ne.resolve(work, cfg["cache"]))
    pool = sd.Pool(ne.resolve(work, cfg["pool"]))
    selection = sio.read_json(ne.resolve(work, cfg["selection_run"]) / "selection.json")
    weights = {name: float(selection["weights"][name]) for name in selection["selected_models"]}
    model_run = ne.resolve(work, cfg["model_run"])
    queries, view, census = ne.library_queries(cache, pool, cfg["library"], tuple(cfg["roles"]),
                                               cfg["candidate_ppm"])
    if queries.empty:
        raise ValueError(f"no held-out {cfg['library']} molecules in roles {cfg['roles']}")
    tables = {}
    for name in weights:
        model, model_cfg = st.load_model(model_run / name)
        tables[name] = st.score_model(model, view, pool, queries, model_cfg)
        del model
    tables, reconciliation = ne.reconcile_keys(tables)
    fused = sf.blend(tables, weights)
    fused = fused.sort_values(["molecule_id", "score", "candidate_key"], ascending=[True, False, True],
                              kind="stable")
    fused["rank"] = fused.groupby("molecule_id", sort=False).cumcount() + 1
    fused = fused[fused["rank"] <= cfg["list_length"]]
    ids = {key: f"q{i:04d}" for i, key in enumerate(sorted(queries.molecule_id), start=1)}
    lists = (fused.assign(query_id=fused.molecule_id.map(ids))
             .sort_values(["query_id", "rank"], kind="stable")[["query_id", "rank", "smiles", "candidate_key"]]
             .reset_index(drop=True))
    labels = (queries.assign(query_id=queries.molecule_id.map(ids))
              [["query_id", "molecule_id", "answer_key", "role", "novelty_proxy", "in_database", "in_window"]]
              .reset_index(drop=True))
    info = dict(weights=weights, library_census=census, reconciliation=reconciliation,
                queries=len(labels), listed_candidates=len(lists))
    return lists, labels, info


def spectra_for_queries(export_path, labels, workers=None):
    """The exp_195 export rows of our queries, keyed by query id, with every label column dropped."""
    frame = pd.read_parquet(export_path)
    missing = [c for c in SPECTRUM_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{export_path} is missing {missing}; re-run exp_195 against train.parquet")
    parsed = ti.standardize_many(frame.normalized_smiles.tolist(), workers, "Canonicalizing export structures")
    keys = frame.normalized_smiles.map(lambda s: (parsed.get(s) or (None,))[0])
    id_of = dict(zip(labels.answer_key, labels.query_id))
    frame = frame.assign(molecule_id=keys.map(id_of))
    kept = frame[frame.molecule_id.notna()].reset_index(drop=True)
    kept = kept[["molecule_id", *SPECTRUM_COLUMNS]]          # no structure, key or formula reaches the ranker
    counts = dict(export_rows=len(frame), rows_for_queries=len(kept),
                  queries_with_rows=int(kept.molecule_id.nunique()),
                  label_columns_dropped=[c for c in LABEL_COLUMNS if c in frame.columns])
    return kept, counts


# ---- the frozen exp_178 checkpoint, reordering ranks 2-5 with rank 1 locked -----------------------

def tail_order(scores, slots, rerank_cfg):
    """Positions of `slots` in their new order: slots[0] (rank 1) is locked, the rest sort by score.

    `scores[k]` is the ranker's score for the candidate at list position `slots[k]`. The tail is
    reordered only when the best tail candidate beats the one the base pipeline put first in the tail
    by `margin` nats, so margin 0 always sorts and a positive margin keeps near ties as they were.
    """
    tail = list(range(1, len(slots)))
    if len(tail) < 2:
        return list(range(len(slots))), False
    order = sorted(tail, key=lambda k: (-scores[k], k))
    if scores[order[0]] - scores[tail[0]] < rerank_cfg["margin"]:
        return list(range(len(slots))), False
    return [0] + order, order != tail


def isomer_slots(parsed, depth):
    """List positions of the leader's formula group inside the first `depth` entries, leader first."""
    seen, slots = set(), []
    for i, item in enumerate(parsed[:depth]):
        if item is not None and item[2] == parsed[0][2] and item[0] not in seen:
            seen.add(item[0])
            slots.append(i)
    return slots


def rerank_lists(lists, spectra, model, cfg, rerank_cfg, device="cpu"):
    """Reorder ranks 2-5 of every list with the ranker; returns (new lists, report, decisions)."""
    rows_by_query = defaultdict(list)
    for row in spectra.itertuples(index=False):
        rows_by_query[str(row.molecule_id)].append(row)
    fingerprints = ti.Fingerprints(cfg["fp_bits"], cfg["fp_radius"])
    counts = defaultdict(int)
    for name in ("lists", "eligible", "reordered", "leader_unparsed", "tail_group_too_small",
                 "no_usable_spectra"):
        counts[name] = 0                      # every count is reported, including the zeros
    decisions, out = [], []
    structures = {}
    for query_id, group in lists.groupby("query_id", sort=True):
        group = group.sort_values("rank", kind="stable")
        smiles, keys = group.smiles.tolist(), group.candidate_key.tolist()
        counts["lists"] += 1
        for s in smiles[:rerank_cfg["depth"]]:
            if s not in structures:
                structures[s] = ti.standard_structure(s)
        parsed = [structures[s] for s in smiles[:rerank_cfg["depth"]]]
        order, changed, decision = list(range(len(smiles))), False, None
        if not parsed or parsed[0] is None:
            counts["leader_unparsed"] += 1
        else:
            slots = isomer_slots(parsed, rerank_cfg["depth"])
            records = ti.molecule_records(rows_by_query.get(str(query_id), []), cfg, rerank_cfg["max_spectra"])
            if len(slots) < 3:                      # the leader plus at least two candidates to reorder
                counts["tail_group_too_small"] += 1
            elif not records:
                counts["no_usable_spectra"] += 1
            else:
                counts["eligible"] += 1
                scores = ti.score_candidates(model, cfg, records,
                                             [parsed[i][1] for i in slots], fingerprints, device)
                moved, changed = tail_order(scores, slots, rerank_cfg)
                order = list(range(len(smiles)))
                for slot, k in zip(slots, moved):
                    order[slot] = slots[k]
                counts["reordered"] += int(changed)
                decision = dict(query_id=str(query_id), group=len(slots), tail_group=len(slots) - 1,
                                spectra=len(records), slots=[int(i) for i in slots],
                                leader_score=round(float(scores[0]), 4),
                                best_tail_score=round(float(max(scores[1:])), 4),
                                reordered=bool(changed),
                                new_tail_slots=[int(slots[k]) for k in moved[1:]])
        if decision is not None:
            decisions.append(decision)
        assert order[0] == 0, "rank 1 must stay locked"
        assert sorted(order) == list(range(len(smiles))), "the candidate set must not change"
        out.append(pd.DataFrame(dict(query_id=str(query_id), rank=np.arange(1, len(smiles) + 1),
                                     smiles=[smiles[i] for i in order],
                                     candidate_key=[keys[i] for i in order])))
    report = dict(mode="tail_lock_rank1", depth=rerank_cfg["depth"], margin=rerank_cfg["margin"],
                  max_spectra=rerank_cfg["max_spectra"], **counts)
    return pd.concat(out, ignore_index=True), report, decisions


# ---- joining the known structures, afterwards -----------------------------------------------------

def per_query(lists, labels, limit=25):
    """One row per query: the answer's rank in the ordered list and its reciprocal rank."""
    ranked = {q: g.sort_values("rank", kind="stable").candidate_key.tolist()
              for q, g in lists.groupby("query_id", sort=True)}
    rows = []
    for row in labels.itertuples(index=False):
        keys = ranked.get(row.query_id, [])
        rank = keys.index(row.answer_key) + 1 if row.answer_key in keys else None
        rows.append(dict(query_id=row.query_id, role=row.role, novelty_proxy=row.novelty_proxy,
                         answer_rank=rank, rr=1.0 / rank if rank is not None and rank <= limit else 0.0))
    return pd.DataFrame(rows)


def paired(base, new, eligible, draws, seed):
    """Paired MRR@25 of the reranked lists against the base ordering, overall and per proxy class."""
    frame = base.merge(new, on=["query_id", "role", "novelty_proxy"], suffixes=("_base", "_rerank"))
    frame["eligible"] = frame.query_id.isin(set(eligible))
    frame["delta"] = frame.rr_rerank - frame.rr_base
    rng = np.random.default_rng(seed)

    def block(part):
        if not len(part):
            return dict(n=0)
        delta = part.delta.to_numpy()
        found = part[part.answer_rank_base.notna() & part.answer_rank_rerank.notna()]
        up = int((found.answer_rank_rerank < found.answer_rank_base).sum())
        down = int((found.answer_rank_rerank > found.answer_rank_base).sum())
        samples = [float(rng.choice(delta, len(delta), replace=True).mean()) for _ in range(draws)]
        return dict(n=len(part), eligible=int(part.eligible.sum()),
                    mrr25_base=float(part.rr_base.mean()), mrr25_rerank=float(part.rr_rerank.mean()),
                    delta=float(delta.mean()), ci95=[float(x) for x in np.quantile(samples, [0.025, 0.975])],
                    improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()),
                    answer_moved_up=up, answer_moved_down=down,
                    answer_rank_unchanged=int(len(found) - up - down),
                    answers_in_list=len(found))

    out = dict(all=block(frame), eligible_only=block(frame[frame.eligible]))
    for proxy in ("C1", "C2", "C3"):
        out[proxy] = block(frame[frame.novelty_proxy.eq(proxy)])
    return out, frame


def run(cfg, paths, out):
    """The whole replay: our lists first, the frozen rerank next, the labels last."""
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rerank_cfg = dict(cfg["rerank"])
    lists, labels, info = base_lists(cfg, paths)
    sio.write_frame(out / BASE_LISTS_FILE, lists)                 # ordered top 25, no label column
    print(f"stage 1: our pipeline's ordered top {cfg['list_length']} for {info['queries']} held-out "
          f"queries written to {out / BASE_LISTS_FILE} with no answer column", flush=True)
    export_path, export_source = locate(paths.WORK, cfg.get("np_export"), cfg["np_export_pattern"], "exp_195 export")
    weights_path, weights_source = locate(paths.WORK, cfg.get("ranker_weights"), cfg["ranker_weights_pattern"],
                                          "exp_178 checkpoint")
    spectra, spectra_counts = spectra_for_queries(export_path, labels, cfg.get("workers"))
    metrics_path = Path(weights_path).with_name(ti.METRICS_FILE)
    ranker_metrics = sio.read_json(metrics_path) if metrics_path.is_file() else None
    gate_passed, gate_reason = ti.gate(ranker_metrics, rerank_cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ranker_cfg = ti.load(weights_path, device)
    reranked, report, decisions = rerank_lists(lists, spectra, model, ranker_cfg, rerank_cfg, device)
    sio.write_frame(out / RERANKED_LISTS_FILE, reranked)
    sio.write_json(out / DECISIONS_FILE, decisions)
    print(f"stage 2: the frozen exp_178 checkpoint saw spectra and candidate structures only; "
          f"{report['eligible']} of {report['lists']} lists eligible, {report['reordered']} reordered",
          flush=True)
    # Only now are the known structures joined.
    sio.write_frame(out / QUERIES_FILE, labels)
    print("stage 3: joining the known structures for the paired read", flush=True)
    base_per, new_per = per_query(lists, labels), per_query(reranked, labels)
    eligible = [d["query_id"] for d in decisions]
    summary, frame = paired(base_per, new_per, eligible, cfg["bootstrap_draws"], cfg["seed"])
    sio.write_frame(out / PER_MOLECULE_FILE, frame)
    record = dict(verdict="REPLAYED", library=cfg["library"], roles=list(cfg["roles"]),
                  inputs=dict(export=str(export_path), export_source=export_source,
                              ranker_weights=str(weights_path), ranker_weights_source=weights_source,
                              ranker_report=(ranker_metrics or {}).get("report")),
                  base_pipeline=info, spectra=spectra_counts, device=device,
                  ranker_gate=dict(passed=bool(gate_passed), reason=gate_reason,
                                   note="recorded, not enforced: this is a local diagnostic, not a submission"),
                  rerank=report, paired=summary)
    sio.write_json(out / METRICS_FILE, record)
    return record


def table(record):
    """Rows for the results file: scope, n, eligible, base MRR, reranked MRR, delta, CI, moves."""
    rows = []
    for scope, block in record["paired"].items():
        if not block.get("n"):
            continue
        rows.append(dict(scope=scope, n=block["n"], eligible=block["eligible"],
                         mrr25_base=block["mrr25_base"], mrr25_rerank=block["mrr25_rerank"],
                         delta=block["delta"], ci95=block["ci95"], improved=block["improved"],
                         worsened=block["worsened"], moved_up=block["answer_moved_up"],
                         moved_down=block["answer_moved_down"]))
    return pd.DataFrame(rows)
