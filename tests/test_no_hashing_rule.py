"""rules.md §0.9 is enforced here, not only written down.

J, 2026-11-01, after exp_042 wrote a digest-named run folder and printed four `hashing input`
lines eight days after the rule was decided: "just make sure it is a rule. THAT IS FOLLOWED."
So the rule gets a test. Anything that hashes, digests or checksums our own files, runs or
artifacts fails here, and the only exceptions are the three carve-outs §0.9 names.
"""
import ast
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src' / 'casmi'

# §0.9 carve-out (c), the two code-version stamps, and nothing else. Each is allowed to stamp
# OUR OWN SOURCE, never the contents of a data file, a model file or an artifact.
STAMP_CARVE_OUTS = {
    'stamp.py': 'the 12-character cell-00 code version the §1.3b staleness check depends on',
    'external_pool.py': 'key_fingerprint: the metric source + RDKit version in canonical_keys.meta.json',
}
HASH_MODULES = {'hashlib', 'zlib', 'crc32c', 'xxhash', 'cryptography', 'Crypto', 'nacl'}
HASH_CALLS = {'sha1', 'sha224', 'sha256', 'sha384', 'sha512', 'md5', 'blake2b', 'blake2s',
              'hexdigest', 'file_digest', 'crc32', 'adler32'}
# Phrases that mean a digest is being used as a name or an assertion, not merely mentioned.
BANNED_STRINGS = ('.sha256', '.md5', 'hashing input')


def _modules_imported(tree):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(a.name.split('.')[0], node.lineno) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.append((node.module.split('.')[0], node.lineno))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id == '__import__' and node.args
              and isinstance(node.args[0], ast.Constant)):
            out.append((str(node.args[0].value).split('.')[0], node.lineno))
    return out


def _docstring_nodes(tree):
    """Docstrings describe the rule as often as they break it, so they are immune like comments."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = (node.body or [None])[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                out.add(id(first.value))
    return out


def _offences(tree):
    """Banned constructs in a parsed module or cell, as (line, what). Comments are immune."""
    bad = []
    docstrings = _docstring_nodes(tree)
    for module, line in _modules_imported(tree):
        if module in HASH_MODULES:
            bad.append((line, f'imports {module}'))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = (node.func.attr if isinstance(node.func, ast.Attribute)
                    else node.func.id if isinstance(node.func, ast.Name) else None)
            if name in HASH_CALLS:
                bad.append((node.lineno, f'calls {name}()'))
        elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
              and id(node) not in docstrings):
            for phrase in BANNED_STRINGS:
                if phrase in node.value:
                    bad.append((node.lineno, f'string {node.value[:40]!r} contains {phrase!r}'))
    return bad


@pytest.mark.parametrize('path', sorted(SRC.glob('*.py')), ids=lambda p: p.name)
def test_src_module_does_not_hash_our_files_or_runs(path):
    offences = _offences(ast.parse(path.read_text(encoding='utf-8')))
    if path.name in STAMP_CARVE_OUTS:
        pytest.skip(f'§0.9 carve-out (c): {STAMP_CARVE_OUTS[path.name]}')
    assert not offences, (
        f'rules.md §0.9: {path.name} ' + '; '.join(f'line {ln}: {what}' for ln, what in offences)
        + '. Name a run ckpts/<exp_id>/<revision>/<YYYYMMDD-HHMM> and record input PATHS. '
          'If you believe a run cannot be identified without a digest, say so and stop (§0.9).')


def test_run_directory_is_never_named_after_a_digest():
    # The one concrete failure that started this: a run folder named from a content digest.
    source = (SRC / 'experiment_validation.py').read_text(encoding='utf-8')
    assert 'digest[:20]' not in source and 'digest[:' not in source
    for module in ('experiment_validation.py', 'next72.py'):
        text = (SRC / module).read_text(encoding='utf-8')
        assert "%Y%m%d-%H%M" in text, f'{module} must name runs by timestamp (§0.9)'


def test_the_three_carve_outs_are_still_present_and_are_only_these():
    # (a) InChIKey14 and (b) Morgan fingerprints are chemistry, not integrity checks, and the
    # rule is not an excuse to remove them. (c) is the two source stamps.
    assert 'inchikey' in (SRC / 'metric.py').read_text(encoding='utf-8').lower()
    assert 'Morgan' in (SRC / 'ownweights.py').read_text(encoding='utf-8')
    assert 'def key_fingerprint' in (SRC / 'external_pool.py').read_text(encoding='utf-8')
    hashing_modules = sorted(
        p.name for p in SRC.glob('*.py')
        if any('imports' in what for _, what in _offences(ast.parse(p.read_text(encoding='utf-8')))))
    assert hashing_modules == sorted(STAMP_CARVE_OUTS), (
        f'only the §0.9 carve-outs may import a hash module; found {hashing_modules}')


# Notebooks are gated by the precheck, not here: §0.9 leaves already-executed notebooks exactly
# as they are, and several pre-rule notebooks that have not been re-run still hash in their own
# cells (exp_004/005/014/015/016/022/023/028/033). Failing the whole suite on those would say
# nothing about the code being written now. `notebook-precheck` pass 8 is the gate that fires on
# the notebook about to be run, which is where the rule has to bite.
