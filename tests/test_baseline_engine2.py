import ast
import base64
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import zipfile
import pandas as pd
import pytest
from casmi import baseline_audit as audit, baseline_engine2 as coverage


def inner():
    for c in audit.cells():
        if c['cell_type']=='code':
            for a in ast.walk(ast.parse(''.join(c['source']))):
                if isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_B64' for t in a.targets):
                    return json.loads(base64.b64decode(ast.literal_eval(a.value)))
    raise AssertionError('No frozen engine')


def runner(text):
    for n in ast.walk(ast.parse(text)):
        if isinstance(n,ast.Constant) and isinstance(n.value,str) and 'subs, recs, S = E.main(' in n.value:return n.value
    raise AssertionError('No engine child')


def fake_engine(mode):
    return '''import numpy as np
from types import SimpleNamespace
RANK=SimpleNamespace();CFG=SimpleNamespace();POOL={'smiles':['CC','CO']}
def find(n):return '/fake/'+n
def canon_key(s):return 'key_'+s
def main(*a,**kw):
    records=[dict(mid='a',cand=np.array([0,1]),target=30.),dict(mid='b',cand=np.array([],int)),dict(mid='c',cand=np.array([],int),target=100.)]
    scores={'a':np.array([.8,.2])}
    mode=MODE
    if mode=='missing_record':records.pop()
    if mode=='missing_score':scores={}
    if mode=='nan_score':scores['a'][0]=np.nan
    return {},records,{'pv':scores,'ours':scores}
def blend_scores(a,b,w):return a
'''.replace('MODE',repr(mode))


def execute(tmp_path, source, mode='good'):
    work=tmp_path/'work';work.mkdir();out=tmp_path/'audit';out.mkdir();comp=tmp_path/'input';comp.mkdir()
    pd.DataFrame({'molecule_id':['a','b','c']}).to_parquet(comp/'test.parquet')
    (work/'casmi_engine.py').write_text(fake_engine(mode),encoding='utf8')
    child=work/'eng_runner.py';child.write_text(source,encoding='utf8')
    dest=work/'eng_lists.json'
    result=subprocess.run([sys.executable,str(child),str(comp/'test.parquet'),'unused_train','unused_sample',str(dest)],
        cwd=work,env=dict(os.environ,CASMI_AUDIT_OUT=str(out)),capture_output=True,text=True,encoding='utf8',timeout=60)
    return result,out,comp,json.loads(dest.read_text()) if dest.exists() else {}


def test_successful_empty_responses_preserve_original_nonempty_rankings(tmp_path):
    source=''.join(inner()['cells'][32]['source']);patched=coverage.adapt(source)
    original_root=tmp_path/'original';original_root.mkdir();fixed_root=tmp_path/'fixed';fixed_root.mkdir()
    before,_,_,old=execute(original_root,runner(source));assert before.returncode==0
    result,out,comp,eng=execute(fixed_root,runner(patched))
    assert result.returncode==0,result.stderr
    assert eng['a']==old['a'] and set(old)=={'a'} and set(eng)=={'a','b','c'}
    assert eng['b']==dict(smiles=[],keys=[],diagnostic_empty_reason='no_neutral_mass')
    assert eng['c']==dict(smiles=[],keys=[],diagnostic_empty_reason='empty_mass_window')
    receipt=coverage.verify({'rr':result,'ENG':eng},out,comp)
    assert receipt['scored_ids']==['a'] and set(receipt['empty_reasons'])=={'b','c'}
    # The unchanged original completeness assertion now passes all three responses.
    active={'a','b','c'};assert active <= set(map(str,eng))


@pytest.mark.parametrize('mode',['missing_record','missing_score','nan_score'])
def test_real_incomplete_execution_is_rejected_immediately(tmp_path,mode):
    source=coverage.adapt(''.join(inner()['cells'][32]['source']))
    result,out,comp,eng=execute(tmp_path,runner(source),mode)
    assert result.returncode!=0
    with pytest.raises(RuntimeError,match='subprocess failed'):coverage.verify({'rr':result,'ENG':eng},out,comp)


def test_missing_or_inconsistent_receipt_is_not_accepted(tmp_path):
    source=coverage.adapt(''.join(inner()['cells'][32]['source']))
    result,out,comp,eng=execute(tmp_path,runner(source))
    record=json.loads((out/'engine2_coverage.json').read_text());record['attempted_ids'].pop()
    (out/'engine2_coverage.json').write_text(json.dumps(record))
    with pytest.raises(RuntimeError,match='entire diagnostic cohort'):coverage.verify({'rr':result,'ENG':eng},out,comp)
    (out/'engine2_coverage.json').unlink()
    with pytest.raises(RuntimeError,match='receipt missing'):coverage.verify({'rr':result,'ENG':eng},out,comp)


def test_preflight_real_source_and_unexpected_source():
    assert all(coverage.preflight(audit.cells()).values())
    with pytest.raises(ValueError):coverage.adapt('pass')
    source=''.join(inner()['cells'][32]['source'])
    with pytest.raises(ValueError):coverage.adapt(source.replace('if mid not in bl:', 'if mid not in unknown:'))


def test_failure_archive_excludes_input_and_does_not_claim_success(tmp_path):
    out=tmp_path/'audit';work=tmp_path/'working';out.mkdir();work.mkdir()
    (out/'input').mkdir();(out/'input/train.parquet').write_bytes(b'private raw input')
    (out/'trace').mkdir();(out/'trace/partial.parquet').write_bytes(b'partial candidates')
    (work/'eng_lists.json').write_text('{}')
    package=audit.archive_failure(out,work,RuntimeError('fixture'))
    with zipfile.ZipFile(package) as z:
        assert not any('train.parquet' in n for n in z.namelist())
        assert 'audit/trace/partial.parquet' in z.namelist() and 'work/eng_lists.json' in z.namelist()
        assert json.loads(z.read('audit/failure.json'))['complete'] is False
    assert not (out/'evidence.json').exists()
