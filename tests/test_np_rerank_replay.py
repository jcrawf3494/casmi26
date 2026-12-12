"""Tests for casmi.np_rerank_replay (exp_196): rank 1 stays locked, only ranks 2-5 reorder."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
pytest.importorskip("rdkit")
from casmi import np_rerank_replay as rr  # noqa: E402

RERANK = dict(depth=5, margin=0.0, max_spectra=6, gate_top1=0.45, gate_lift=0.20)


def test_tail_order_locks_rank_one_and_sorts_the_tail():
    slots = [0, 1, 2, 3]
    scores = np.array([0.1, -2.0, 5.0, 1.0])
    order, changed = rr.tail_order(scores, slots, RERANK)
    assert order[0] == 0 and changed
    assert order == [0, 2, 3, 1]          # positions of slots, best tail score first


def test_tail_order_keeps_the_base_order_below_the_margin():
    slots = [0, 1, 2]
    scores = np.array([0.0, 1.0, 1.4])
    order, changed = rr.tail_order(scores, slots, dict(RERANK, margin=0.5))
    assert (order, changed) == ([0, 1, 2], False)
    order, changed = rr.tail_order(scores, slots, dict(RERANK, margin=0.3))
    assert (order, changed) == ([0, 2, 1], True)


def test_tail_order_needs_two_tail_candidates():
    assert rr.tail_order(np.array([0.0, 9.0]), [0, 3], RERANK) == ([0, 1], False)


def test_isomer_slots_takes_the_leaders_formula_group_once_per_key():
    parsed = [("K1", "CCCCO", "C4H10O"), ("K2", "Cc1ccccc1O", "C7H8O"), ("K3", "CCC(C)O", "C4H10O"),
              ("K3", "CCC(C)O", "C4H10O"), None]
    assert rr.isomer_slots(parsed, 5) == [0, 2]


def _lists(rows):
    frames = [pd.DataFrame(dict(query_id=q, rank=np.arange(1, len(keys) + 1),
                                smiles=[f"S{k}" for k in keys], candidate_key=list(keys)))
              for q, keys in rows.items()]
    return pd.concat(frames, ignore_index=True)


def test_per_query_and_paired_count_the_moves():
    labels = pd.DataFrame([dict(query_id="q0001", molecule_id="A", answer_key="A", role="report",
                                novelty_proxy="C2", in_database=True, in_window=True),
                           dict(query_id="q0002", molecule_id="B", answer_key="B", role="report",
                                novelty_proxy="C2", in_database=True, in_window=True),
                           dict(query_id="q0003", molecule_id="C", answer_key="C", role="report",
                                novelty_proxy="C3", in_database=False, in_window=False)])
    base = _lists({"q0001": ["X", "A", "Y"], "q0002": ["Z", "B", "W"], "q0003": ["P", "Q", "R"]})
    new = _lists({"q0001": ["X", "Y", "A"], "q0002": ["Z", "B", "W"], "q0003": ["P", "Q", "R"]})
    base_per, new_per = rr.per_query(base, labels), rr.per_query(new, labels)
    assert base_per.set_index("query_id").rr.round(4).tolist() == [0.5, 0.5, 0.0]
    summary, frame = rr.paired(base_per, new_per, ["q0001", "q0002"], draws=50, seed=42)
    overall = summary["all"]
    assert overall["n"] == 3 and overall["eligible"] == 2
    assert overall["mrr25_base"] == pytest.approx(1 / 3)
    assert overall["mrr25_rerank"] == pytest.approx((1 / 3 + 0.5) / 3)
    assert overall["delta"] == pytest.approx(-1 / 18)          # one answer from rank 2 to rank 3
    assert overall["answer_moved_down"] == 1 and overall["answer_moved_up"] == 0
    assert overall["answer_rank_unchanged"] == 1 and overall["answers_in_list"] == 2
    assert overall["worsened"] == 1 and overall["improved"] == 0
    assert summary["C3"]["n"] == 1 and summary["C3"]["delta"] == 0.0
    assert summary["eligible_only"]["n"] == 2
    assert set(frame.columns) >= {"query_id", "rr_base", "rr_rerank", "delta", "eligible"}


def test_spectra_for_queries_drops_label_columns():
    labels = pd.DataFrame([dict(query_id="q0001", molecule_id="K", answer_key="LFQSCWFLJHTTHZ",
                                role="report", novelty_proxy="C2", in_database=True, in_window=True)])
    frame = pd.DataFrame([dict(normalized_smiles="CCO", inchikey14="LFQSCWFLJHTTHZ",
                               molecular_formula="C2H6O", adduct="[M+H]+", precursor_mz=47.05,
                               collision_energy_ev=[20.0], ms2_mzs=[31.0], instrument_type="timsTOF",
                               ms2_normalized_intensities=[1.0]),
                          dict(normalized_smiles="c1ccccc1", inchikey14="UHOVQNZJYSORNB",
                               molecular_formula="C6H6", adduct="[M+H]+", precursor_mz=79.05,
                               collision_energy_ev=[20.0], ms2_mzs=[51.0], instrument_type="timsTOF",
                               ms2_normalized_intensities=[1.0])])
    path = Path(__import__("tempfile").mkdtemp()) / "export.parquet"
    frame.to_parquet(path, index=False)
    kept, counts = rr.spectra_for_queries(path, labels, workers=1)
    assert kept.molecule_id.tolist() == ["q0001"]
    assert "normalized_smiles" not in kept.columns and "inchikey14" not in kept.columns
    assert counts["queries_with_rows"] == 1 and counts["export_rows"] == 2


def test_spectra_for_queries_names_a_missing_column():
    labels = pd.DataFrame([dict(query_id="q0001", answer_key="LFQSCWFLJHTTHZ")])
    path = Path(__import__("tempfile").mkdtemp()) / "thin.parquet"
    pd.DataFrame([dict(normalized_smiles="CCO", adduct="[M+H]+")]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="instrument_type"):
        rr.spectra_for_queries(path, labels, workers=1)


# ---- integration: a tiny trained ranker reordering real lists ----

def rerank_lists_wrapper(lists, spectra, model, cfg):
    return rr.rerank_lists(lists, spectra, model, cfg, RERANK, "cpu")


def _tiny_ranker(tmp_path):
    """A small exp_178 checkpoint trained on synthetic timsTOF rows, as tests/test_timstof_isomer.py does."""
    import json

    import test_timstof_isomer as tti

    from casmi import timstof_isomer as ti
    path = tmp_path / "train.parquet"
    tti._rows().to_parquet(path)
    ti.train(tti._cfg(), path, tmp_path / "pkg")
    model, cfg = ti.load(tmp_path / "pkg" / ti.WEIGHTS_FILE)
    assert json.loads((tmp_path / "pkg" / ti.METRICS_FILE).read_text())["report"]["molecules"] == 1
    return model, cfg


def test_rerank_lists_locks_rank_one_and_keeps_the_candidate_set(tmp_path):
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    model, cfg = _tiny_ranker(tmp_path)
    family = ["CCCCO", "CCC(C)O", "CC(C)CO", "CCOCC"]              # C4H10O isomers
    other = ["Cc1ccccc1O", "CCCCCO"]                                # different formulas
    smiles = [family[0], other[0], family[1], family[2], family[3], *other] + ["CCCCCCO"] * 18
    from casmi import timstof_isomer as ti
    keys = [(ti.standard_structure(s) or ("?",))[0] for s in smiles]
    lists = pd.DataFrame(dict(query_id="q0001", rank=np.arange(1, len(smiles) + 1),
                              smiles=smiles, candidate_key=keys))
    spectra = pd.DataFrame([dict(molecule_id="q0001", adduct="[M+H]+", precursor_mz=200.0,
                                 collision_energy_ev=[20.0], ms2_mzs=np.array([60.0, 73.0, 90.0]),
                                 ms2_normalized_intensities=np.array([1.0, 0.5, 0.2]),
                                 instrument_type="timsTOF Pro")])
    new, report, decisions = rerank_lists_wrapper(lists, spectra, model, cfg)
    assert report["lists"] == 1 and report["eligible"] == 1
    assert new.query_id.tolist() == ["q0001"] * len(smiles)
    assert new.smiles.iloc[0] == smiles[0]                          # rank 1 locked
    assert sorted(new.smiles) == sorted(smiles)                     # candidate set unchanged
    assert new.smiles.iloc[5:].tolist() == smiles[5:]               # nothing below rank 5 moves
    assert set(new.smiles.iloc[1:5]) == set(smiles[1:5])            # the tail is a permutation of itself
    assert new.smiles.iloc[1] == smiles[1]                          # rank 2 is a different formula, so it stays
    decision = decisions[0]
    assert decision["slots"] == [0, 2, 3, 4] and decision["tail_group"] == 3


def test_rerank_lists_skips_a_list_without_spectra(tmp_path):
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    model, cfg = _tiny_ranker(tmp_path)
    smiles = ["CCCCO", "CCC(C)O", "CC(C)CO"] + ["Cc1ccccc1O"] * 22
    from casmi import timstof_isomer as ti
    keys = [(ti.standard_structure(s) or ("?",))[0] for s in smiles]
    lists = pd.DataFrame(dict(query_id="q0001", rank=np.arange(1, len(smiles) + 1),
                              smiles=smiles, candidate_key=keys))
    empty = pd.DataFrame(columns=["molecule_id", *rr.SPECTRUM_COLUMNS])
    new, report, decisions = rerank_lists_wrapper(lists, empty, model, cfg)
    assert report["no_usable_spectra"] == 1 and report.get("eligible", 0) == 0 and not decisions
    assert new.smiles.tolist() == smiles
