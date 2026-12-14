"""Offline worker. Bundled with the competition metric and fitted retrieval policy."""
import json
import math
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from rdkit import rdBase

if __package__:
    from .metric import smiles_to_inchikey14
    from .open_rank import rescue
else:
    from metric import smiles_to_inchikey14
    from challenge import rescue


def rerank(text, record, lib, locked, cfg):
    keys = [smiles_to_inchikey14(s) for s in text.split(";")]
    if len(keys) != 25 or not all(keys) or len(set(keys)) != 25:
        raise ValueError("Expected exactly 25 distinct valid metric identities")
    if locked:
        return text, "extlib_protected"
    if not np.isfinite(lib) or not 0 <= lib < cfg["library_cutoff"]:
        return text, "reference_or_unknown"
    if not record:
        return text, "no_search_result"
    ranked = [(row["key"], row["prob"]) for row in record["candidates"]]
    if not ranked:
        return text, "empty_window"
    revised = rescue(keys, ranked, lib, cfg)
    if revised == keys:
        return text, "catalogue_winner_present"
    values = dict(zip(keys, text.split(";")))
    for key in set(revised).difference(keys):
        proposal = record["structures"][key]
        if smiles_to_inchikey14(proposal) != key:
            raise ValueError("Proposed identity failed independent check")
        values[key] = proposal
    return ";".join(values[k] for k in revised), "new_leader" if revised[0] != keys[0] else "new_tail"


def merge(run, job):
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError("Metric RDKit pin mismatch")
    work = Path(job["work"])
    source = work/"submission.csv"
    shutil.copyfile(source, work/"exp203_control.csv")
    ids = pd.read_csv(Path(job["paths"]["comp"])/"sample_submission.csv", dtype=str).molecule_id
    df = pd.read_csv(source, dtype=str, keep_default_na=False)
    if list(df.columns) != ["molecule_id", "smiles"] or not df.molecule_id.is_unique or set(ids) != set(df.molecule_id):
        raise ValueError("Control IDs or columns are invalid")
    ev = pd.read_parquet(work/"frozen_candidate_evidence.parquet", columns=["processed", "molecule_id", "library_max"])
    ev = ev[ev.processed.eq(True)].copy()
    ev["library_max"] = pd.to_numeric(ev.library_max, errors="coerce")
    lib = ev.groupby(ev.molecule_id.astype(str)).library_max.max().to_dict()
    locks = set(json.loads((run/"extlib_locks.json").read_text()))
    counts, changes = {}, []
    for index, (mid, text) in enumerate(df.itertuples(index=False, name=None)):
        if not job["live"] and mid not in lib:
            counts["preview_placeholder"] = counts.get("preview_placeholder", 0) + 1
            continue
        file = run/"proposals"/f"{mid}.json"
        info = json.loads(file.read_text()) if file.is_file() else None
        new, status = rerank(text, info, lib.get(mid, math.nan), mid in locks, job["rule"])
        counts[status] = counts.get(status, 0) + 1
        if text != new:
            df.at[index, "smiles"] = new
            changes.append(dict(molecule_id=mid, status=status, probability=info["candidates"][0]["prob"]))
    draft = work/"exp203_challenger.csv"
    df.to_csv(draft, index=False)
    if job["live"]:
        from validator import validate
        validate(draft, set(ids))
        if not df.smiles.str.count(";").eq(24).all():
            raise ValueError("Incomplete rows")
    report = dict(counts=counts, changes=changes, validated_full=job["live"], policy=job["rule"])
    (work/"exp203_comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Exp_203 decisions", counts, flush=True)
    if job["live"]:
        temporary = work/"exp203_final.tmp"
        shutil.copyfile(draft, temporary)
        temporary.replace(source)


if __name__ == "__main__":
    run = Path(__file__).parent
    merge(run, json.loads((run/"job.json").read_text()))
