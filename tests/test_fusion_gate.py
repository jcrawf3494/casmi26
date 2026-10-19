"""exp_030 fusion-gate calibration (2026-10-19)."""
import numpy as np
import pandas as pd

from casmi import fusion_gate as fg, ranker_prod as rp

CFG = dict(tau_min=0.5, tau_max=1.0, tau_step=0.1, tau_never=1.01, lead_a_grid=[1, 3],
           lead_ranker_grid=[1, 3], baseline=dict(fusion_tau=0.7, fusion_lead_a=3, fusion_lead_ranker=3),
           scenario_weights={'in_library': 0.16, 'not_in_library': 0.45}, min_gain=0.005,
           decision_min_rows=2, tier='Better')


def table():
    # In-library rows: Layer A finds the answer first with a high score. Not-in-library rows: Layer A
    # still scores 0.8 on a wrong structure, while the ranker has the answer first.
    rows = []
    for i in range(4):
        rows.append(dict(scenario='in_library', answer=f'A{i}', layer_a=[f'A{i}', 'x', 'y'], top=0.95,
                         ranker=['r1', 'r2', f'A{i}']))
        rows.append(dict(scenario='not_in_library', answer=f'B{i}', layer_a=['p', 'q', 's', 't'], top=0.8,
                         ranker=[f'B{i}', 'u', 'v']))
    return pd.DataFrame(rows)


def test_fuse_order_matches_fuse_on_smiles():
    gate = dict(fusion_tau=0.7, fusion_lead_a=3, fusion_lead_ranker=3)
    a, r = ['CCO', 'CCN', 'CCC'], ['c1ccccc1', 'CCO', 'CCCl']
    assert rp.fuse(a, 0.9, r, gate) == rp.dedupe_candidates(rp.fuse_order(a, 0.9, r, gate))


def test_layer_a_view_removes_only_the_answer():
    ranked, top = fg.layer_a_view({'A': 0.9, 'B': 0.8, 'C': 0.1}, 'A', True, 10)
    assert ranked == ['B', 'C'] and top == 0.8
    ranked, top = fg.layer_a_view({'A': 0.9, 'B': 0.8}, 'A', False, 10)
    assert ranked == ['A', 'B'] and top == 0.9


def test_baseline_gate_buries_the_ranker_and_calibration_fixes_it():
    t = table()
    frame, _ = fg.sweep(t, CFG)
    base = frame[(frame.fusion_tau == 0.7) & (frame.fusion_lead_a == 3) & (frame.fusion_lead_ranker == 3)]
    assert base.iloc[0]['mrr_not_in_library'] == 0.25          # ranker's best guess lands at rank 4
    chosen = fg.choose(frame)
    assert 0.8 < chosen['fusion_tau'] <= 0.95                    # Layer A leads only on its 0.95 rows
    gain = fg.weighted_gain(t, chosen, CFG['baseline'], CFG['scenario_weights'], draws=200)
    assert gain['estimate'] > 0.3 and fg.decide(gain, CFG) == 'SUPPORTED'


def test_reciprocal_rank_and_routing_share():
    assert fg.reciprocal_rank(['a', 'b', 'c'], 'c') == 1 / 3
    assert fg.reciprocal_rank(['a'], 'z') == 0.0
    assert fg.routing_share([0.9, 0.5, None], 0.7) == 1 / 3
    assert np.isclose(fg.objective(np.array([[1.0], [0.5]]), ['in_library', 'not_in_library'],
                                   CFG['scenario_weights'])[0], 0.16 + 0.225)


def test_layer_a_scores_hold_out_the_query_library():
    from casmi import layer_a as la
    lib = pd.DataFrame([dict(normalized_smiles=s, precursor_mz=200.0, ionization_mode='positive', adduct='[M+H]+',
                             ingest_lib=lib_name, ms2_mzs=[50.0, 100.0], ms2_normalized_intensities=[1.0, 0.5])
                        for s, lib_name in (('CCO', 'libA'), ('CCO', 'libB'), ('CCN', 'libA'))])
    index = la.LibraryIndex(lib, {'CCO': 'K1', 'CCN': 'K2'}, ppm_window=10, cand_cap=None,
                            similarity='entropy', curate_top_n=128)
    query = lib.iloc[[0]].copy()
    scores = fg.layer_a_scores(index, list(query.itertuples(index=False)), {'match_same_adduct': True})
    assert set(scores) == {'K1'}          # libA held out: only libB's CCO spectrum remains
