"""Deterministic CPU regression checks for C2/C3 notebook helper modules."""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from casmi import c3_novelty as c3
from casmi import spectra_augment as sa
from casmi.metric import smiles_to_inchikey14


def test_seed_pool_exclusion_and_exact_new_structure():
    ethanol, ethylene_glycol = "CCCO", "OCCCO"
    # Use propanol (60 Da): production seed_index deliberately excludes masses under 50 Da.
    seed_key = smiles_to_inchikey14(ethanol)
    query_key = smiles_to_inchikey14(ethylene_glycol)
    seeds = pd.DataFrame([
        {"mass": Descriptors.ExactMolWt(Chem.MolFromSmiles(ethanol)),
         "smiles": ethanol, "canonical_key": seed_key},
        {"mass": Descriptors.ExactMolWt(Chem.MolFromSmiles(ethylene_glycol)),
         "smiles": ethylene_glycol, "canonical_key": query_key},
    ])
    index = c3.seed_index(seeds, {query_key})
    assert query_key not in set(index.canonical_key)
    result = c3.propose(index, Descriptors.ExactMolWt(Chem.MolFromSmiles(ethylene_glycol)),
                        ppm=20.0, seeds_per_move=20, sites_per_seed=20, candidate_cap=100)
    assert all(r["canonical_key"] not in set(index.canonical_key) for r in result)
    assert any(r["canonical_key"] == query_key for r in result), result
    stats = c3.measure(query_key, result)
    assert stats["recall100"] and stats["exact_rank"] is not None


def test_unreachable_mass_and_empty_reach():
    frame = pd.DataFrame({"mass": [46.0], "smiles": ["CCO"],
                          "canonical_key": [smiles_to_inchikey14("CCO")]})
    assert c3.propose(frame, float("nan"), ppm=20.0,
                      seeds_per_move=10, sites_per_seed=10, candidate_cap=100) == []
    z = c3.measure("not-present", [], top_n=25)
    assert z["recall25"] is False and z["mass_only_rr25"] == 0.0


def test_extra_spectra_filters_blocked_duplicate_and_caps():
    def row(key, peaks):
        return dict(canonical_key=key, normalized_smiles="CCO", adduct="[M+H]+",
                    precursor_mz=47.05, ms2_mzs=peaks,
                    ms2_normalized_intensities=[1.0] * len(peaks))
    base = pd.DataFrame([row("train", [20., 30.])])
    extra = pd.DataFrame([row("train", [20., 30.]), row("train", [40., 50.]),
                          row("train", [60., 70.]), row("blocked", [40., 50.])])
    out, audit = sa.clean_extra(extra, base, {"train", "blocked"}, {"blocked"},
                                sig_peaks=12, max_extra_per_key=1)
    assert len(out) == 1 and out.iloc[0].canonical_key == "train"
    assert audit["retained"] == 1


def test_paired_score_table_preserves_identity():
    base = pd.DataFrame({"canonical_key": ["a", "b"], "rr": [0.1, 0.25],
                         "reachable": [True, False]})
    extra = pd.DataFrame({"canonical_key": ["a", "b"], "rr": [0.5, 0.25],
                          "reachable": [True, False]})
    fold = pd.DataFrame({"canonical_key": ["a", "b"], "novelty": ["C2", "C3"]})
    joined, rows = sa.paired_results(base, extra, fold, {"a"}, seed=42, draws=40)
    assert len(joined) == 2
    by = {r["group"]: r for r in rows}
    assert abs(by["all"]["gain"] - 0.2) < 1e-8
    assert abs(by["np"]["gain"] - 0.4) < 1e-8
    assert by["C2"]["n"] == 1 and by["C3"]["n"] == 1
