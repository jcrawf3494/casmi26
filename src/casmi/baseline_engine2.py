"""Diagnostic Engine2 completeness: distinguish an attempted empty slate from failure.

The frozen child deliberately omits records without ranker scores. Those are
legitimate only when its complete candidate slate was empty. Emit explicit empty
lists for those records, preserving all original nonempty lists and downstream
fusion behavior. The original cell48/50 completeness assertions remain intact.
"""
import ast
from pathlib import Path
import pandas as pd
from . import sprint_io as io

REVISION = 1

# This code runs inside the already-generated Engine2 subprocess, after E.main.
# No labels, candidate additions, model changes or new dependencies.
CONTRACT = '''
    import pandas as _audit_pd
    _audit_expected = set(_audit_pd.read_parquet(test, columns=['molecule_id']).molecule_id.astype(str))
    _audit_records = [str(r['mid']) for r in recs]
    assert len(_audit_records) == len(set(_audit_records)), 'Engine2 duplicate molecule records'
    assert set(_audit_records) == _audit_expected, 'Engine2 did not attempt the full input cohort'
    _audit_scores = set(map(str, bl))
    assert _audit_scores <= _audit_expected, 'Engine2 returned unexpected molecule scores'
    _audit_empty = {}
'''
EMPTY_BRANCH = '''        if mid not in bl:
            assert len(r['cand']) == 0, 'Engine2 omitted scores for a nonempty candidate slate'
            _audit_reason = 'no_neutral_mass' if 'target' not in r else 'empty_mass_window'
            res[str(mid)] = dict(smiles=[], keys=[], diagnostic_empty_reason=_audit_reason)
            _audit_empty[str(mid)] = _audit_reason
            continue'''
RECEIPT = '''
    assert set(res) == _audit_expected, 'Engine2 final response coverage differs'
    _audit_receipt = dict(complete=True, test_path=os.path.realpath(test), input_ids=sorted(_audit_expected),
        attempted_ids=sorted(_audit_records), response_ids=sorted(res),
        scored_ids=sorted(_audit_scores), empty_reasons=_audit_empty)
    _audit_path = os.path.join(os.environ['CASMI_AUDIT_OUT'], 'engine2_coverage.json')
    with open(_audit_path+'.pending', 'w') as _audit_handle:
        json.dump(_audit_receipt, _audit_handle, indent=2)
    os.replace(_audit_path+'.pending', _audit_path)
'''


def adapt(text):
    """Change only the eng_runner.py string literal; fail on unexpected source."""
    literals = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'write' and node.args:
            value = node.args[0]
            if isinstance(value, ast.Constant) and isinstance(value.value, str) and 'subs, recs, S = E.main(' in value.value:
                literals.append(value)
    if len(literals) != 1: raise ValueError('Unrecognized frozen Engine2 child; stop before inference')
    node = literals[0]; source = node.value
    anchor = '    res = {}\n'
    old = '        if mid not in bl:\n            continue'
    write = "    json.dump(res, open(out, 'w'))"
    if source.count(anchor) != 1 or source.count(old) != 1 or source.count(write) != 1:
        raise ValueError('Unexpected Engine2 result-building contract')
    source = source.replace(anchor, CONTRACT+anchor, 1).replace(old, EMPTY_BRANCH, 1)
    source = source.replace(write, RECEIPT+write, 1)
    # Do not let NaN scores or ranker/slate misalignment masquerade as completion.
    order = "        order = np.argsort(-bl[mid], kind='mergesort')[:80]"
    if source.count(order) != 1: raise ValueError('Unexpected Engine2 score ordering')
    source = source.replace(order, "        assert len(bl[mid]) == len(r['cand']) and np.isfinite(bl[mid]).all(), 'Invalid Engine2 scores'\n"+order, 1)
    compile(source, 'engine2_diagnostic_contract', 'exec')
    literal = ast.get_source_segment(text, node)
    if text.count(literal) != 1: raise ValueError('Ambiguous Engine2 source literal')
    result = text.replace(literal, repr(source), 1); compile(result, 'engine2_diagnostic_cell32', 'exec')
    return result


def verify(scope, out, diagnostic):
    """Run immediately after Engine2, before PubChem/main/forward-model costs."""
    rr = scope.get('rr')
    if rr is None or rr.returncode != 0:
        raise RuntimeError('Engine2 subprocess failed; refusing to continue the expensive baseline')
    path = Path(out) / 'engine2_coverage.json'
    if not path.is_file(): raise RuntimeError('Engine2 completion receipt missing; refusing to continue')
    record = io.read_json(path)
    expected = set(pd.read_parquet(Path(diagnostic) / 'test.parquet', columns=['molecule_id']).molecule_id.astype(str))
    if record.get('complete') is not True or any(set(record[k]) != expected for k in ('input_ids', 'attempted_ids', 'response_ids')):
        raise RuntimeError('Engine2 did not complete the entire diagnostic cohort')
    if Path(record['test_path']).resolve() != (Path(diagnostic) / 'test.parquet').resolve():
        raise RuntimeError('Engine2 receipt refers to another input')
    eng = scope.get('ENG', {})
    if set(map(str, eng)) != expected: raise RuntimeError('Loaded Engine2 responses differ from completed cohort')
    scored = set(record['scored_ids']); empty = record['empty_reasons']
    if scored & set(empty) or scored | set(empty) != expected:
        raise RuntimeError('Engine2 scored/empty accounting differs')
    for mid, reason in empty.items():
        if reason not in ('no_neutral_mass', 'empty_mass_window') or eng[mid]['smiles'] or eng[mid]['keys']:
            raise RuntimeError('Engine2 empty response is inconsistent')
    for mid in scored:
        # All candidates can fail canonicalization, but both arrays must still align.
        if len(eng[mid]['smiles']) != len(eng[mid]['keys']): raise RuntimeError('Engine2 candidate/key mismatch')
    print('ENGINE2_COVERAGE:', len(expected), 'attempted;', len(scored), 'scored;', len(empty), 'explicit empty responses', flush=True)
    return record


def preflight(reference_cells):
    """Compile the exact source adaptation before reference filtering or models."""
    import base64
    import json
    found=[]
    for cell in reference_cells:
        if cell['cell_type'] != 'code': continue
        for node in ast.walk(ast.parse(''.join(cell['source']))):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_B64' for t in node.targets):
                found.append(json.loads(base64.b64decode(ast.literal_eval(node.value))))
    if len(found)!=1: raise ValueError('Expected one frozen baseline notebook')
    cells=found[0]['cells'];adapt(''.join(cells[32]['source']))
    if 'Engine 2 did not cover all active molecules' not in ''.join(cells[48]['source']):
        raise ValueError('Unexpected original Engine2 completeness assertion')
    if 'assert processed <= set(map(str, eng))' not in ''.join(cells[50]['source']):
        raise ValueError('Unexpected original same-run coverage receipt')
    return dict(engine2_adapter_compiled=True,original_cell48_assertion_retained=True,original_cell50_assertion_retained=True)
