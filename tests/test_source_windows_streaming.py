"""Exercise the actual observer and the single-file legacy notebook repair."""
from pathlib import Path
from types import SimpleNamespace
import importlib
import inspect
import json
import os
import subprocess
import sys
import tracemalloc

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from casmi import baseline_audit as audit, sprint_io as io


def inputs(out, count=3, rows=20, include_answer=True):
    out.mkdir(parents=True, exist_ok=True)
    mass=46.041864812
    labels=pd.DataFrame(dict(molecule_id=[f'q{i}' for i in range(count)],
        answer_key=['LFQSCWFLJHTTHZ']*count, answer_smiles=['CCO']*count,
        exact_mass=[mass]*count))
    queries=labels[['molecule_id']].assign(precursor_mz=mass+1.007276466621,
        adduct='[M+H]+',ionization_mode='positive')
    io.write_frame(out/'labels.parquet',labels)
    io.write_frame(out/'queries.parquet',queries)
    io.write_json(out/'audit_config.json',dict(capture_ppm=40.,alternative_adducts=[],
        identity_budget_per_source_query=0,source_window_batch_rows=1024))
    smiles=np.array(['C']*rows,dtype=object)
    if include_answer:smiles[0]='CCO'
    return dict(P=SimpleNamespace(mass=np.full(rows,mass),smiles=smiles))


def legacy_module(tmp_path,monkeypatch):
    name='exp088_legacy_audit_fixture'
    fixture=Path(__file__).parent/'fixtures/legacy_source_windows.py'
    prefix='''from pathlib import Path
import numpy as np
import pandas as pd
from casmi import sprint_io as io, baseline_diagnostics as bd
from casmi.metric import smiles_to_inchikey14
from casmi.baseline_audit import source_store
'''
    (tmp_path/(name+'.py')).write_text(prefix+fixture.read_text(encoding='utf-8'),encoding='utf-8')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules,name,raising=False)
    return importlib.import_module(name)


def test_streaming_preserves_every_legacy_row_and_membership(tmp_path,monkeypatch):
    legacy=legacy_module(tmp_path,monkeypatch)
    original=tmp_path/'original';repaired=tmp_path/'repaired'
    scope=inputs(original);inputs(repaired)
    legacy.source_windows(scope,original);audit.source_windows(scope,repaired)
    for name in ['source_windows.parquet','source_membership.parquet']:
        pd.testing.assert_frame_equal(pd.read_parquet(original/name),pd.read_parquet(repaired/name))
    assert not (repaired/'source_windows.pending.parquet').exists()


def test_512_query_million_row_audit_has_bounded_python_memory(tmp_path,monkeypatch):
    out=tmp_path/'stress';scope=inputs(out,count=512,rows=2048,include_answer=False)
    real_writer=pq.ParquetWriter;writes=[]
    class Writer:
        def __init__(self,*args,**kwargs):self.inner=real_writer(*args,**kwargs)
        def __enter__(self):self.inner.__enter__();return self
        def __exit__(self,*args):return self.inner.__exit__(*args)
        def write_table(self,table,*args,**kwargs):
            writes.append(table.num_rows);return self.inner.write_table(table,*args,**kwargs)
    monkeypatch.setattr(pq,'ParquetWriter',Writer)
    tracemalloc.start()
    try:
        audit.source_windows(scope,out)
        _,peak=tracemalloc.get_traced_memory()
    finally:tracemalloc.stop()
    assert sum(writes)==512*2048 and max(writes)<=1024
    assert pq.read_metadata(out/'source_windows.parquet').num_rows==512*2048
    assert pq.read_schema(out/'source_windows.parquet').field('candidate_key').type.__str__()=='string'
    assert peak<64*1024*1024, f'Observer Python allocations grew to {peak/1024**2:.1f} MiB'
    print(f'512 queries / 1,048,576 rows: peak tracked Python allocations {peak/1024**2:.1f} MiB; max write {max(writes)} rows')


def test_failure_does_not_publish_incomplete_source_windows(tmp_path):
    scope=inputs(tmp_path/'failed');scope['P'].smiles=np.array(['C'])
    with pytest.raises(ValueError,match='alignment'):
        audit.source_windows(scope,tmp_path/'failed')
    assert not (tmp_path/'failed/source_windows.parquet').exists()
    assert pq.read_metadata(tmp_path/'failed/source_windows.pending.parquet').num_rows==0


def test_v4_checks_published_streaming_helper_and_child_imports_it(tmp_path):
    notebook=json.loads((Path(__file__).parents[1]/'notebooks/exp_088_hard-baseline-replay_v4.ipynb').read_text(encoding='utf-8'))
    workflow=''.join(notebook['cells'][4]['source'])
    checks=workflow.split('from casmi import baseline_audit as audit\n',1)[1].split('_HEARTBEAT_STOP=',1)[0]
    out=tmp_path/'checked';out.mkdir()
    ns=dict(audit=audit,Path=Path,OUT=out,CONFIG=dict(source_window_batch_rows=1024),
            sio=io,CASMI_CODE_INFO=dict(commit='fixture'))
    original=Path(audit.__file__).read_text(encoding='utf-8')
    exec(compile(checks,'notebook_shared_helper_checks','exec'),ns)
    assert Path(audit.__file__).read_text(encoding='utf-8')==original
    assert ns['SOURCE_PREFLIGHT']['original_cell48_assertion_retained']
    inputs(out,count=4,rows=256,include_answer=False)
    script="""import sys,numpy as np
from pathlib import Path
from types import SimpleNamespace
from casmi import baseline_audit as a
a.source_windows(dict(P=SimpleNamespace(mass=np.full(256,46.041864812),smiles=np.array(['C']*256))),Path(sys.argv[1]))
import pyarrow.parquet as pq
print('CHILD_ROWS',pq.read_metadata(Path(sys.argv[1])/'source_windows.parquet').num_rows)
"""
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).parents[1]/'src'))
    result=subprocess.run([sys.executable,'-c',script,str(out)],env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert 'CHILD_ROWS 1024' in result.stdout
