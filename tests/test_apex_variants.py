"""Check the three comparisons on small slates, including the shared-control path."""
import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi import apex_board as board, apex_catalogue as cat, apex_families as families
from casmi import apex_targeted as target, apex_variants as variants
from test_apex_families import config, decoys, edited_pair, PARENT


def test_deep_fallback_keeps_shallow_winners_and_catalogue_vetoes(monkeypatch):
    cfg = config("exp_165")
    ranked = decoys()
    ranks = {mid: ranked for mid in ["deep", "shallow", "veto", "family"]}
    spectra = {mid: [mid] for mid in ranks}
    monkeypatch.setattr(board, "read_edits", lambda *_: (None, []))
    monkeypatch.setattr(board, "parent_requests", lambda *_: {})
    monkeypatch.setattr(board, "scan_references", lambda *a, **kw: ({}, set()))
    monkeypatch.setattr(cat, "Catalogue", lambda *_: SimpleNamespace(axis=[1]))
    monkeypatch.setattr(cat, "reference_examples", lambda *_: [])
    monkeypatch.setattr(cat, "fit_ranker", lambda *_: (np.array([1., 0.]), 1))
    monkeypatch.setattr(cat, "acquisition_views", lambda ss: [ss])
    monkeypatch.setattr(target, "expanded_candidates",
                        lambda _r, views, *a: {"novel": ("CO", "catalogue", 0)} if views[0][0] == "veto" else {})
    def features(smiles, views, _cfg):
        strength = {ranked[9]: 3, "CO": 2.9}.get(smiles, 0)
        if smiles == ranked[1] and views[0][0] == "shallow":
            strength = 2
        return np.array([[strength, 0.]])
    monkeypatch.setattr(target, "paired_features", features)
    # The novel structure fails its fragment check, but still vetoes a near-tied deep answer.
    monkeypatch.setattr(target.frag, "duel", lambda leader, candidate, *_: None if candidate == "CO" else 1)
    deep = {}
    offers, stats = target.targeted_offers(ranks, spectra, None, None, None, cfg, time.monotonic()+60,
                                         fallback=deep, fallback_locked={"family"})
    assert set(offers) == {"shallow"} and offers["shallow"][2]["old_rank"] == 2
    assert set(deep) == {"deep"} and deep["deep"][2]["old_rank"] == 10
    assert stats["deep_comparisons"] == 2


def test_family_lock_is_used_inside_joint_assignment(tmp_path):
    cfg = config("exp_161")
    parent, child, edit = edited_pair(cfg)
    pd.DataFrame([{"molecule_id": "p", **parent}, {"molecule_id": "c", **child}]).to_parquet(tmp_path/"test")
    pd.DataFrame([{"normalized_smiles": PARENT, **parent}]).head(0).to_parquet(tmp_path/"train")
    pd.DataFrame([edit]).to_parquet(tmp_path/"edits")
    ranks = {"p": [*decoys()[:3], PARENT, *decoys()[3:24]], "c": decoys()}
    spectra = board.test_spectra(tmp_path/"test", cfg)
    cache = {}
    args = ranks, spectra, tmp_path/"train", tmp_path/"edits", cfg, time.monotonic()+60
    normal, _ = families.family_offers(*args, cache=cache)
    locked, _ = families.family_offers(*args, cache=cache, locked={"p"})
    assert set(normal) == {"p", "c"} and not locked


def test_edge_weight_by_itself_can_change_family_and_overrides_are_recorded():
    cfg = config("exp_161")
    unary = {"a": {"old": 0.99, "new": 0.93}, "b": {"old": 0.99, "new": 0.93}}
    edges = {("a", "b"): {("new", "new"): 0.16}}
    control = {"a": "old", "b": "old"}
    assert families.solve_family(unary, edges, control, cfg) is None
    _, changes = families.solve_family(unary, edges, control, {**cfg, "edge_weight": 1.75})
    assert changes == {"a": "new", "b": "new"}
    earlier = [{"molecule_id": "a", "candidate": "CNO"}, {"molecule_id": "a", "candidate": "CCN"}]
    variants.mark_overrides(earlier, {"a": ["NCC", "CNO"]})
    assert [d["overridden"] for d in earlier] == [True, False]


@pytest.mark.parametrize("exp", ["exp_165", "exp_166", "exp_167"])
def test_final_csv_and_same_input_control(tmp_path, monkeypatch, exp):
    cfg = config(exp)
    ranked = decoys()
    pd.DataFrame([("m", ";".join(ranked))], columns=["molecule_id","smiles"]).to_csv(
        tmp_path/"submission.csv", index=False)
    monkeypatch.setattr(board, "test_spectra", lambda *_: {"m": []})
    def family(ranks, spectra, train, library, settings, deadline, *, locked, cache):
        if "m" in locked or exp == "exp_165":
            return {}, {}
        old_rank = 4 if settings["edge_weight"] == 1.75 else 3
        return {"m": (ranked[old_rank-1], 1, {"old_rank": old_rank})}, {}
    def targeted(ranks, *args, locks, fallback, cache, fallback_locked):
        if fallback is not None:
            assert "m" not in fallback_locked
            fallback["m"] = (ranked[9], 3, {"old_rank": 10, "source": "deep_listed_fragments"})
        elif ranks["m"][0] == ranked[0]:
            return {"m": (ranked[1], 2, {"old_rank": 2, "source": "measured_reference"})}, {}
        return {}, {}
    monkeypatch.setattr(families, "family_offers", family)
    monkeypatch.setattr(target, "targeted_offers", targeted)
    summary = variants.run(cfg, tmp_path, tmp_path, deadline=time.monotonic()+60, catalogue=None, library=None)
    assert summary["leaders_changed_vs_exp164"] == 1
    expected = {"exp_165": 9, "exp_166": 1, "exp_167": 3}[exp]
    assert board.read_candidates(tmp_path/"submission.csv", {"m"})["m"][0] == ranked[expected]
    rows = json.loads((tmp_path/(exp.replace("_","")+"_comparison.json")).read_text())
    assert rows[0]["rank_in_exp164"] == (3 if exp == "exp_166" else expected+1)
    assert summary["overridden_stage_choices"] == 0
