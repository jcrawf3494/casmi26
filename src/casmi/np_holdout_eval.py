"""exp_190: the exp_076 v2 models and their exp_077 blend on Enveda's own held-out natural products (Author: J).

The exp_077 blend scored MRR@25 0.812 on the exp_076 report set: 1,000 random train molecules the
split held out, every answer guaranteed in the candidate pool. This scores the same four checkpoints,
blended with the same exp_077 weights and read with the same metric, on the enveda-np-examples
molecules that the split also held out (calibration and report roles, never trained on), using only
their Enveda spectra.

Both sets are also read with an honest pool: a held-out answer stays a candidate only if the external
structure pool (COCONUT) holds it, as a hidden test answer would. Everything else in the pool is
unchanged, because a deployed pool holds every train structure.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import sprint_data as sd, sprint_fusion as sf, sprint_io as sio, sprint_train as st

METRICS_FILE = "exp190_metrics.json"
PER_MOLECULE_FILE = "exp190_per_molecule.parquet"
SCORES_FILE = "exp190_np_scores.parquet"


def resolve(base, value):
    path = Path(value)
    return path if path.is_absolute() else Path(base) / path


class LibraryView:
    """A Cache whose molecule groups hold only the spectra of one library."""

    def __init__(self, cache, groups):
        self.cache, self.groups = cache, groups

    def spectra(self, ids):
        return self.cache.spectra(ids)


def library_queries(cache, pool, library, roles, ppm):
    """Held-out molecules with spectra from `library`, as queries over those spectra only.

    Returns the query frame (same columns as sprint_data.queries), the cache view to score them with,
    and a census of the library's molecules by split role.
    """
    spec = cache.spec
    own = spec[spec.ingest_lib.eq(library)]
    rows_of = {key: group.index.to_numpy() for key, group in own.groupby("key", sort=True)}
    role_of = cache.mol.set_index("key").role
    census = {role: sum(1 for key in rows_of if role_of.get(key) == role) for role in ("train", "calibration", "report")}
    rows, groups = [], {}
    for key in sorted(rows_of):
        if role_of.get(key) not in roles:
            continue
        ids = rows_of[key]
        mass = pd.to_numeric(spec.loc[ids, "neutral_mass"], errors="coerce").dropna()
        mass = float(mass.median()) if len(mass) else float("nan")
        window = pool.window(mass, ppm)
        present = key in pool.at
        groups[key] = ids
        rows.append(dict(molecule_id=key, answer_key=key, role=role_of[key], neutral_mass=mass,
                         in_database=present, in_window=present and pool.at[key] in window,
                         novelty_proxy="C2" if present else "C3",
                         proxy_definition="structure_in_pool_without_reference_spectra"))
    columns = ["molecule_id", "answer_key", "role", "neutral_mass", "in_database", "in_window",
               "novelty_proxy", "proxy_definition"]
    return pd.DataFrame(rows, columns=columns), LibraryView(cache, groups), census


def external_keys(tables):
    """Metric keys of the external structure pool: [{path, key_column, source_column?, source?}, ...]."""
    keys = set()
    for table in tables:
        columns = [table["key_column"]] + ([table["source_column"]] if table.get("source_column") else [])
        frame = pd.read_parquet(table["path"], columns=columns)
        if table.get("source_column"):
            frame = frame[frame[table["source_column"]].eq(table["source"])]
        keys |= set(frame[table["key_column"]].dropna().astype(str))
    return keys


def honest(tables, queries, reachable):
    """Each query's own answer stays a candidate only where the external pool holds it."""
    gone = {q.molecule_id: q.answer_key for q in queries.itertuples(index=False) if q.answer_key not in reachable}
    out = {}
    for name, frame in tables.items():
        drop = frame.molecule_id.map(gone).eq(frame.candidate_key).to_numpy()
        out[name] = frame[~drop].reset_index(drop=True)
    honest_queries = queries.copy()
    reach = honest_queries.answer_key.isin(reachable)
    honest_queries["in_database"] = honest_queries.in_database & reach
    honest_queries["in_window"] = honest_queries.in_window & reach
    honest_queries["novelty_proxy"] = np.where(reach, "C2", "C3")
    honest_queries["proxy_definition"] = "answer_reachable_only_through_external_pool"
    return out, honest_queries


def bootstrap(values, draws, seed):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    rng = np.random.default_rng(seed)
    means = [float(rng.choice(values, len(values), replace=True).mean()) for _ in range(draws)]
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def evaluate(tables, weights, queries, draws, seed, label):
    """MRR@25 overall and per proxy class, for each model and the fixed blend; per-molecule rows."""
    tables = dict(tables)
    tables["blend"] = sf.blend({name: tables[name] for name in weights}, weights)
    summary, per = {}, []
    for name, frame in tables.items():
        result = st.metrics(frame, queries)
        rows = st.per_query(frame, queries)
        result["all"]["mrr25_ci95"] = bootstrap(rows.rr, draws, seed)
        summary[name] = result
        per.append(rows.assign(model=name, cohort=label))
    return summary, pd.concat(per, ignore_index=True)


def reconcile_keys(tables):
    """Official metric keys of the emitted SMILES, as exp_075 did before exp_077 scored the blend.

    Same rule as sprint_inference.reconcile (highest score kept per key), returning the counts instead
    of writing a generically named file.
    """
    from .metric import smiles_to_inchikey14

    unique = pd.concat([frame.smiles for frame in tables.values()], ignore_index=True).drop_duplicates()
    mapping = {smiles: smiles_to_inchikey14(smiles) for smiles in unique}
    out, counts = {}, {}
    for name, frame in tables.items():
        frame = frame.copy()
        keys = frame.smiles.map(mapping)
        changed = int(keys.ne(frame.candidate_key).sum())
        frame["candidate_key"] = keys.fillna(frame.candidate_key)
        before = len(frame)
        frame = frame.sort_values(["molecule_id", "score", "candidate_key"], ascending=[True, False, True], kind="stable")
        frame = frame.drop_duplicates(["molecule_id", "candidate_key"]).reset_index(drop=True)
        out[name] = frame
        counts[name] = dict(changed_key_rows=changed, collapsed_rows=before - len(frame))
    return out, counts


def run(cfg, paths, out):
    """Score the selected exp_076 checkpoints on the held-out Enveda natural products and compare."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = sd.Cache(resolve(paths.WORK, cfg["cache"]))
    pool = sd.Pool(resolve(paths.WORK, cfg["pool"]))
    selection = sio.read_json(resolve(paths.WORK, cfg["selection_run"]) / "selection.json")
    weights = {name: float(selection["weights"][name]) for name in selection["selected_models"]}
    pair = resolve(paths.WORK, cfg["pair_run"])
    model_run = resolve(paths.WORK, cfg["model_run"])

    # Reference: the exp_077 report cohort, read from the same reconciled scores that gave 0.812.
    report_queries = pd.read_parquet(pair / "queries.parquet")
    report_queries = report_queries[report_queries.role.eq("report")].reset_index(drop=True)
    report_ids = set(report_queries.molecule_id)
    report_tables = {}
    for name in weights:
        frame = pd.read_parquet(pair / name / "scores.parquet")
        report_tables[name] = frame[frame.molecule_id.isin(report_ids)].reset_index(drop=True)

    # New cohort: held-out Enveda natural products, their Enveda spectra only, same checkpoints.
    np_queries, view, census = library_queries(cache, pool, cfg["library"], tuple(cfg["roles"]), cfg["candidate_ppm"])
    if np_queries.empty:
        raise ValueError(f"no held-out {cfg['library']} molecules in roles {cfg['roles']}")
    np_tables = {}
    for name in weights:
        model, model_cfg = st.load_model(model_run / name)
        np_tables[name] = st.score_model(model, view, pool, np_queries, model_cfg)
        del model
    np_tables, reconciliation = reconcile_keys(np_tables)
    sio.write_frame(out / SCORES_FILE, pd.concat([f.assign(model=n) for n, f in np_tables.items()], ignore_index=True))

    reachable = external_keys([dict(t, path=str(resolve(paths.WORK, t["path"]))) for t in cfg["external_pools"]])
    results, per = {}, []
    for label, queries, tables in (("report", report_queries, report_tables), ("enveda_np", np_queries, np_tables)):
        summary, rows = evaluate(tables, weights, queries, cfg["bootstrap_draws"], cfg["seed"], label)
        results[label] = dict(molecules=len(queries), as_scored=summary)
        honest_tables, honest_queries = honest(tables, queries, reachable)
        summary, honest_rows = evaluate(honest_tables, weights, honest_queries, cfg["bootstrap_draws"],
                                        cfg["seed"], label + "_honest")
        results[label]["honest"] = summary
        results[label]["answers_reachable_externally"] = int(honest_queries.answer_key.isin(reachable).sum())
        per += [rows, honest_rows]
    sio.write_frame(out / PER_MOLECULE_FILE, pd.concat(per, ignore_index=True))
    record = dict(verdict="SCORED", weights=weights, library=cfg["library"], roles=list(cfg["roles"]),
                  library_census=census, external_structures=len(reachable), reconciliation=reconciliation,
                  results=results)
    sio.write_json(out / METRICS_FILE, record)
    return record


def table(record):
    """Rows of MRR@25 for the results file: cohort, read, model, n, MRR, 95% interval, top-1, recall@25."""
    rows = []
    for cohort, block in record["results"].items():
        for read in ("as_scored", "honest"):
            for model, result in block[read].items():
                overall = result["all"]
                rows.append(dict(cohort=cohort, read=read, model=model, n=overall["n"], mrr25=overall["mrr25"],
                                 ci95=overall.get("mrr25_ci95"), top1=overall["top1"], recall25=overall["recall25"],
                                 C2_n=result["C2"]["n"], C2_mrr25=result["C2"]["mrr25"],
                                 C3_n=result["C3"]["n"], C3_mrr25=result["C3"]["mrr25"]))
    return pd.DataFrame(rows)
