"""Controlled evidence and end-to-end archive checks for Exp_202 and Exp_203."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from casmi.open_pack import _package
from casmi.open_rank import feature_rows, probabilities, rescue
from casmi.open_merge import rerank
from casmi.metric import smiles_to_inchikey14 as key

ROOT = Path(__file__).resolve().parents[1]
RULE = dict(library_cutoff=0.90, promotion_threshold=0.25, promotion_ratio=5, entry_positions=[2,4])
BASE = ["C"*n for n in range(1, 26)]


def test_rescue_preserves_or_promotes():
    incoming = [("N", .3), ("O", .2)]
    for lib in [np.nan, .90, 1.0]:
        assert rescue(BASE, incoming, lib, RULE) == BASE
    assert rescue(BASE, [("CC", .8), *incoming], .2, RULE) == BASE
    assert rescue(BASE, incoming, .2, RULE)[:4] == ["N", "C", "CC", "O"]
    assert rescue(BASE, [("N", .20), ("O", .18)], .2, RULE)[:4] == ["C", "N", "CC", "O"]
    assert rescue(BASE, [], .1, RULE) == BASE


def test_merge_invalid():
    with pytest.raises(ValueError):
        rerank(";".join(["CC"]*25), None, 0., False, RULE)
    with pytest.raises(ValueError):
        rerank(";".join(BASE), {"structures":{key("N"):"O"},
                 "candidates":[dict(key=key("N"),prob=.8)]}, .4, False, RULE)


def test_shortlist_and_bad_scores():
    idx, x = feature_rows([5, np.nan, 2, 1], [0, 0, 1, 10], [0]*4, [0]*4, 1)
    assert set(idx) == {0, 3}
    assert np.isclose(probabilities(x, [0]*7).sum(), 1)
    assert not len(feature_rows([],[],[],[],1)[0])


def test_embedded_merge(tmp_path):
    _, _, _, _, bundle = _package(ROOT)
    for dst, src in [("metric", "exp193_metric.py"), ("merge", "exp193_merge.py"),
                     ("challenge", "exp193_policy.py"), ("validator", "validator"),
                     ("search", "exp193_search.py")]:
        (tmp_path/(dst+".py")).write_text(bundle[src], encoding="utf8")
    command = """from search import PubChemSearch
import numpy as np
from metric import smiles_to_inchikey14 as key
from types import SimpleNamespace
p=PubChemSearch.__new__(PubChemSearch)
p.mass=np.array([100.,100.,100.]); p.nbits=2; p.bitorder='big'
p.buf=np.frombuffer(b'NON',dtype=np.uint8); p.off=np.arange(4)
p.lsid=p.lpmid=p.patents=np.zeros(3)
p.index=SimpleNamespace(get=lambda *a,**k:(np.array([[128],[64],[0]],dtype=np.uint8),None,np.zeros(3)))
cs,ss=p.search(100.,np.array([1.,0.],dtype=np.float32),key,dict(shortlist=10,weights=[1.]+[0.]*6))
assert list(ss.values()) == ['N','O'] and cs[0]['prob']>.25
"""
    subprocess.run([sys.executable, "-c", command], cwd=tmp_path, check=True)
    ids = ["unlocked", "measured", "reference", "missing"]
    text = ";".join(BASE)
    frame = pd.DataFrame(dict(molecule_id=ids, smiles=[text]*4))
    frame.to_csv(tmp_path/"submission.csv", index=False)
    frame.to_csv(tmp_path/"sample_submission.csv", index=False)
    frame.assign(processed=True, library_max=[.4,.4,.95,.4]).to_parquet(tmp_path/"frozen_candidate_evidence.parquet")
    (tmp_path/"extlib_locks.json").write_text(json.dumps(["measured"]))
    job = dict(paths=dict(comp=str(tmp_path)), work=str(tmp_path), live=True, rule=RULE)
    (tmp_path/"job.json").write_text(json.dumps(job))
    (tmp_path/"proposals").mkdir()
    for mid in ids[:-1]:
        info = dict(structures={key("N"):"N"}, candidates=[dict(key=key("N"),prob=.8)])
        (tmp_path/"proposals"/f"{mid}.json").write_text(json.dumps(info))
    subprocess.run([sys.executable, "merge.py"], cwd=tmp_path, check=True)
    result = pd.read_csv(tmp_path/"submission.csv")
    assert result.smiles.iloc[0] == ";".join(["N", *BASE[:-1]])
    assert result.smiles.iloc[1:].eq(text).all()
    assert (tmp_path/"exp203_control.csv").read_bytes() == (tmp_path/"sample_submission.csv").read_bytes()
    assert (tmp_path/"exp203_challenger.csv").read_bytes() == (tmp_path/"submission.csv").read_bytes()
