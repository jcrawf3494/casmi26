"""exp_202: the builder adds one cell and leaves every inherited cell byte for byte."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import exp202_notebook as builder  # noqa: E402


def notebook(*sources):
    return {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {},
                       'outputs': [], 'source': [s]} for s in sources],
            'metadata': {}, 'nbformat': 4, 'nbformat_minor': 5}


def write(tmp_path, nb):
    path = tmp_path / 'scored.ipynb'
    path.write_text(json.dumps(nb), encoding='utf-8')
    return path


def test_cell_goes_before_the_final_checks(tmp_path):
    scored = write(tmp_path, notebook('a = 1', '# Final checks: everything', 'b = 2'))
    report = builder.build(scored, tmp_path / 'out.ipynb', '# exp_202 · mine')
    assert report['inserted_at'] == 1
    assert report['placement'] == 'before the final checks'
    cells = json.loads((tmp_path / 'out.ipynb').read_text())['cells']
    assert ''.join(cells[1]['source']).startswith('# exp_202')
    assert ''.join(cells[2]['source']) == '# Final checks: everything'


def test_cell_goes_last_when_there_is_no_final_checks_cell(tmp_path):
    scored = write(tmp_path, notebook('a = 1', 'b = 2'))
    report = builder.build(scored, tmp_path / 'out.ipynb', '# exp_202 · mine')
    assert report['inserted_at'] == 2
    assert 'no final-checks cell' in report['placement']


def test_every_inherited_cell_is_byte_identical(tmp_path):
    sources = ['a = 1', '# Final checks: go', 'b = 2']
    scored = write(tmp_path, notebook(*sources))
    builder.build(scored, tmp_path / 'out.ipynb', '# exp_202 · mine')
    cells = json.loads((tmp_path / 'out.ipynb').read_text())['cells']
    kept = [''.join(c['source']) for c in cells if '# exp_202' not in ''.join(c['source'])]
    assert kept == sources


def test_a_second_insert_is_refused(tmp_path):
    scored = write(tmp_path, notebook('a = 1'))
    out = tmp_path / 'out.ipynb'
    builder.build(scored, out, '# exp_202 · mine')
    with pytest.raises(AssertionError, match='already at'):
        builder.build(out, tmp_path / 'again.ipynb', '# exp_202 · mine')


def test_an_empty_notebook_is_refused(tmp_path):
    scored = write(tmp_path, notebook())
    with pytest.raises(AssertionError, match='no cells'):
        builder.build(scored, tmp_path / 'out.ipynb', '# exp_202 · mine')


def test_the_real_cell_is_what_the_builder_defaults_to():
    assert builder.DEFAULT_CELL.is_file()
    assert builder.CELL_MARKER in builder.DEFAULT_CELL.read_text(encoding='utf-8')
