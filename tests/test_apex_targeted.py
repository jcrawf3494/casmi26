"""Regression checks for the Kaggle rank-one routes."""
from collections import Counter
import time

import numpy as np
import pandas as pd

from casmi import apex_board as board, apex_catalogue as catalogue, apex_families
from casmi import apex_fragments as frag, apex_targeted as targeted
from casmi.metric import smiles_to_inchikey14

from test_apex_families import ADDUCT, PARENT, PRODUCT, config, decoys, exact, measured


def test_exp163_measured_reference_promotions_are_recorded(tmp_path):
    cfg = config("exp_163")
    peaks = [20, 25, 30, 40, 50, 60, 70, 80]
    a, b = [measured(peaks, exact(smiles)) for smiles in (PARENT, PRODUCT)]
    pd.DataFrame([{"molecule_id": "second", **a}, {"molecule_id": "missing", **b}]).to_parquet(
        tmp_path / "test.parquet")
    pd.DataFrame([{"normalized_smiles": PARENT, **a}, {"normalized_smiles": PRODUCT, **b}]).to_parquet(
        tmp_path / "train.parquet")
    library = tmp_path / board.EDIT_LIBRARY
    pd.DataFrame([{"env": "[*:1]O", "sub_a": "[*:1]C", "sub_b": "[*:1]CC",
                   "delta": exact(PRODUCT) - exact(PARENT), "support": 10}]).to_parquet(library)
    ranks = {"second": [decoys()[0], PARENT, *decoys()[1:24]], "missing": decoys()}
    output = tmp_path / "submission.csv"
    pd.DataFrame([(mid, ";".join(ranking)) for mid, ranking in ranks.items()],
                 columns=["molecule_id", "smiles"]).to_csv(output, index=False)
    report = board.run(cfg, tmp_path, tmp_path, deadline=time.monotonic() + 20, library=library)
    assert report["novel_leaders"] == report["rank2_to_rank1"] == 1
    assert report["promotions_by_source"] == {"measured_reference": 2}
    ranked = board.read_candidates(output, set(ranks))
    assert ranked["second"] == [PARENT, *decoys()[:24]]
    assert ranked["missing"] == [PRODUCT, *decoys()[:24]]


def test_exp164_screens_the_whole_boundary_mass_tie(tmp_path, monkeypatch):
    cfg = {**config("exp_164"), "max_mass_candidates": 1, "forward_shortlist": 1}
    isomers = ["CC(C)O", "CCCO", "COCC"]
    path = tmp_path / "pool.parquet"
    pd.DataFrame([{"key": smiles_to_inchikey14(smiles), "smiles": smiles, "mass": exact(smiles),
                   "formula": "C3H8O"} for smiles in isomers]).to_parquet(path)
    spec = frag.Spectrum(np.array([25.0]), np.array([1.0]), ADDUCT, (20.0,),
                         exact(isomers[0]) + frag.PROTON + cfg["offsets_da"][ADDUCT])
    pool = catalogue.Catalogue(path)
    preferred = pool.smiles[-1]
    monkeypatch.setattr(catalogue, "fast_support", lambda smiles, *_: float(smiles == preferred))
    stats = Counter()
    ranks, scanned = catalogue.shortlist([], [[spec]], pool, cfg, tie_counts=stats)
    assert ranks == [preferred]
    assert scanned == 3
    assert stats["windows_with_cut_mass_tie"] == 1
    assert stats["candidates_recovered_from_mass_ties"] == 2
    ranks, scanned = catalogue.shortlist(
        [], [[spec]], pool, cfg, excluded=[smiles_to_inchikey14(preferred)], tie_counts=Counter())
    assert preferred not in ranks and scanned == 2


def test_exp164_rank_four_can_win_but_needs_unique_peaks(monkeypatch):
    cfg = config("exp_164")
    specs = [[object()], [object()]]
    candidates = decoys()[:5]
    matrices = [np.array([[support, 0.01], [support, 0.01]]) for support in (0, 1, 0.5, 3, 0.1)]
    coefficients = np.array([1.0, 0.0])
    monkeypatch.setattr(frag, "duel", lambda *_: 0.1)
    deadline = time.monotonic() + 20
    offer = targeted.multi_candidate_offer(candidates, specs, matrices, {}, coefficients, cfg, deadline)
    assert offer[0] == candidates[3]
    assert offer[2]["old_rank"] == 4
    monkeypatch.setattr(frag, "duel", lambda *_: None)
    assert targeted.multi_candidate_offer(candidates, specs, matrices, {}, coefficients, cfg, deadline) is None


def test_exp164_challenges_the_exp161_winner_and_validates_the_result(tmp_path, monkeypatch):
    cfg = config("exp_164")
    pd.DataFrame([{"molecule_id": "one", **measured([20, 30], exact(PRODUCT))}]).to_parquet(
        tmp_path / "test.parquet")
    output = tmp_path / "submission.csv"
    pd.DataFrame([{"molecule_id": "one", "smiles": ";".join(decoys())}]).to_csv(output, index=False)

    def family_offers(ranks, spectra, train, library, family_cfg, deadline):
        assert family_cfg == config("exp_161")
        assert ranks["one"] == decoys()
        return {"one": (PRODUCT, 0.5, {"old_rank": None})}, {"families_changed": 1}

    def targeted_offers(ranks, spectra, train, catalogue_path, edit_path, cfg, deadline):
        assert ranks["one"] == [PRODUCT, *decoys()[:24]]
        return {"one": (decoys()[2], 0.9, {"old_rank": 4, "source": "listed_fragments"})}, {}

    monkeypatch.setattr(apex_families, "family_offers", family_offers)
    monkeypatch.setattr(targeted, "targeted_offers", targeted_offers)
    report = board.run(cfg, tmp_path, tmp_path, deadline=time.monotonic() + 20)
    assert report["family_stage"]["changed"] == 1
    assert report["deeper_to_rank1"] == 1
    assert board.read_candidates(output, {"one"})["one"] == [decoys()[2], PRODUCT, *decoys()[:2], *decoys()[3:24]]
