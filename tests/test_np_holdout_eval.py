"""Tests for casmi.np_holdout_eval (exp_190)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from casmi import np_holdout_eval as ne, sprint_data as sd, sprint_io as sio, sprint_pipeline as sp


@pytest.fixture(autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


MOLECULES = ["C" * i for i in range(1, 26)] + ["CCCO", "CC(O)C", "COCC", "CCCCO", "CC(O)CC", "CCOCC"]


@pytest.fixture
def prepared(tmp_path):
    rows = []
    for index, smiles in enumerate(MOLECULES):
        key, _, mass, *_ = sd.chemistry(smiles)
        for library in ("fixture", "enveda-np-examples" if index % 2 else "fixture"):
            rows.append(dict(normalized_smiles=smiles, precursor_mz=mass + 1.007276, adduct="[M+H]+",
                             ms2_mzs=[15.001 + (library == "fixture") * 0.01, 25.123, 35.234],
                             ms2_normalized_intensities=[1.0, 0.5, 0.3], ingest_lib=library,
                             collision_energy_ev=[20], instrument_type="timsTOF"))
    train = tmp_path / "train.parquet"
    pd.DataFrame(rows).to_parquet(train)
    cfg = dict(max_peaks=8, min_peaks=3, batch_rows=16, max_input_rows=0, seed=42, split_mode="identity",
               candidate_ppm=10.0, queries_per_role=0)
    sd.prepare(train, tmp_path / "cache", cfg)
    cache = sd.Cache(tmp_path / "cache")
    pool = sd.build_pool(cache, None, tmp_path / "pool")
    return cache, pool, sd.queries(cache, pool, cfg), cfg


def model_cfg():
    return dict(width=24, layers=1, heads=3, dropout=0.0, max_peaks=8, min_peaks=3, frequencies=4,
                min_wavelength=0.02, max_wavelength=2000.0, temperature=0.1, batch_size=4, negatives=2,
                negative_pool=8, steps=2, validate_every=1, benchmark_steps=1, aux_weight=0.5, lr=0.001,
                weight_decay=0.01, grad_clip=1.0, candidate_ppm=10.0, spectra_limit=0, spectrum_batch=8,
                candidate_batch=16, require_gpu=False, seed=42)


def test_library_queries_hold_only_held_out_molecules_and_their_library_spectra(prepared):
    cache, pool, _, cfg = prepared
    queries, view, census = ne.library_queries(cache, pool, "enveda-np-examples", ("calibration", "report"), 10.0)
    roles = cache.mol.set_index("key").role
    assert set(queries.role) <= {"calibration", "report"}
    assert all(roles[k] != "train" for k in queries.molecule_id)
    assert sum(census.values()) == len(MOLECULES) // 2 and len(queries) == census["calibration"] + census["report"]
    for key, ids in view.groups.items():
        assert set(cache.spec.loc[ids, "ingest_lib"]) == {"enveda-np-examples"}
        assert set(cache.spec.loc[ids, "key"]) == {key}


def test_honest_drops_only_unreachable_answers():
    table = pd.DataFrame(dict(molecule_id=["a", "a", "b", "b"], candidate_key=["A", "X", "B", "A"],
                              smiles=["s1", "s2", "s3", "s1"], score=[2.0, 1.0, 2.0, 1.0]))
    queries = pd.DataFrame(dict(molecule_id=["a", "b"], answer_key=["A", "B"], role="report", neutral_mass=1.0,
                                in_database=True, in_window=True, novelty_proxy="C2", proxy_definition="x"))
    tables, honest_queries = ne.honest({"m": table}, queries, reachable={"B"})
    kept = tables["m"]
    assert list(kept.candidate_key) == ["X", "B", "A"]          # a's answer gone; A stays a decoy for b
    assert list(honest_queries.novelty_proxy) == ["C3", "C2"] and list(honest_queries.in_database) == [False, True]


def test_run_scores_the_selected_checkpoints_and_writes_named_outputs(prepared, tmp_path):
    cache, pool, queries, cfg = prepared
    qp = tmp_path / "queries.parquet"
    queries.to_parquet(qp)
    paths = SimpleNamespace(WORK=tmp_path, SCRATCH=tmp_path / "scratch")
    sp.train_pair(dict(cache=str(cache.folder), pool=str(pool.folder), queries=str(qp), backbones=["compact"],
                       seeds=[42, 1337], model=model_cfg(), stage_local=True), paths, tmp_path / "pair")
    selection = dict(selected_models=["compact_42", "compact_1337"], weights={"compact_42": 0.5, "compact_1337": 0.5})
    (tmp_path / "selection").mkdir()
    sio.write_json(tmp_path / "selection" / "selection.json", selection)
    reachable = sorted(cache.mol.key)[::3]
    pd.DataFrame(dict(canonical_key=reachable)).to_parquet(tmp_path / "coconut.parquet")
    config = dict(cache=str(cache.folder), pool=str(pool.folder), pair_run="pair", model_run="pair",
                  selection_run="selection", library="enveda-np-examples", roles=["calibration", "report"],
                  candidate_ppm=10.0, bootstrap_draws=20, seed=42,
                  external_pools=[dict(path="coconut.parquet", key_column="canonical_key")])
    record = ne.run(config, paths, tmp_path / "out")
    assert record["verdict"] == "SCORED" and record["external_structures"] == len(reachable)
    for cohort in ("report", "enveda_np"):
        block = record["results"][cohort]
        assert set(block["as_scored"]) == {"compact_42", "compact_1337", "blend"}
        for name in block["as_scored"]:
            assert block["honest"][name]["all"]["mrr25"] <= block["as_scored"][name]["all"]["mrr25"] + 1e-12
    assert (tmp_path / "out" / ne.METRICS_FILE).is_file() and (tmp_path / "out" / ne.PER_MOLECULE_FILE).is_file()
    rows = ne.table(record)
    assert set(rows.read) == {"as_scored", "honest"} and len(rows) == 12
