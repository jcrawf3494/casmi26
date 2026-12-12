"""Build four local ablations from the supplied locked-fusion notebook."""
from __future__ import annotations

import ast
import base64
from copy import deepcopy
import codecs
import json
import lzma
import re
from pathlib import Path


OPTIONAL = {
    18: ("fragment check", ("spectral_parallax_report.json",)),
    20: ("provenance", ()),
    22: ("mass prior and merge", ()),
    24: ("network rerank", ()),
    25: ("network anchors", ("n1c_dl1_audit.json",)),
    26: ("dual-mode mass", ()),
    28: ("external library", ("apex_extlib_audit.json",)),
    30: ("P5 tail", ("p5tail_audit.json",)),
    31: ("fragment tail", ("fr3to25_audit.json",)),
    33: ("adduct prior", ("aprior_audit.json",)),
    34: ("uniqueness", ("uniq_audit.json",)),
    35: ("NPX", ("npx_audit.json",)),
    36: ("NP family", ("npf_audit.json",)),
    37: ("synthetic-library demotion", ("e180x_audit.json",)),
    47: ("analog", ("analog_audit.json",)),
    49: ("virtual tier", ("vt_audit.json",)),
    51: ("virtual and analog agreement", ()),
    55: ("formula, analog insertion and six scorers", ("e160_0524_strat_k1_6p_h1n1_audit.json",
                                                      "ice_work/ice_out.json", "gl_work/gl_out.json")),
    58: ("weak-group rollback", ()),
}
PINS_QWEN = (22123236, 23768389)
PREVIEW_FIGURES = {7, 8, 9, 10, 39, 40, 41, 42, 43, 44}
SETUP = """import base64 as _swing_b64
import json as _swing_json
import lzma as _swing_lzma
import sys as _swing_sys
from pathlib import Path as _swing_path

_swing_src = _swing_path('/kaggle/working/locked_fusion_variant_code')
for _filename, _code in _swing_json.loads(_swing_lzma.decompress(_swing_b64.b85decode(PAYLOAD))).items():
    _file = _swing_src / _filename
    _file.parent.mkdir(parents=True, exist_ok=True)
    _file.write_text(_code, encoding='utf-8')
_swing_sys.path.insert(0, str(_swing_src))
from locked_fusion_support import locked_fusion_runtime as _swing
SWING_REFERENCES = {}
SWING_RECEIPTS = []
SWING_RUNTIME_READY = _swing.preflight(SWING_CONFIG, SWING_REFERENCE)
print("Variant helper loaded", SWING_CONFIG['exp_id'])
"""
BOOT_QWEN = """from pathlib import Path
import json
import os
import sys
from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
import driver
root = Path(__file__).parent
driver.prepare()
config = json.loads((root / "worker_config.json").read_text())
assets = json.loads((root / "packages.json").read_text())
config.update(qwen_pkg=assets["qwen"], edit_pkg=assets["edit"])
path = root / "worker_config.json"
path.write_text(json.dumps(config), encoding="utf-8")
os.execv(sys.executable, [sys.executable, str(root / "generator.py"), str(path)])
"""


def _source(cell):
    return "".join(cell["source"])


def _encode(body):
    return base64.b85encode(lzma.compress(body.encode())).decode()


def _unpack(source, method):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != method:
            continue
        argument = node.args[0]
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            encoded = argument.value
        elif method == "b64decode" and isinstance(argument, ast.Name):
            encoded = next(ast.literal_eval(x.value) for x in tree.body if isinstance(x, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == argument.id for t in x.targets))
        else:
            continue
        if method == "b85decode":
            return lzma.decompress(base64.b85decode(encoded)).decode()
        return codecs.decode(base64.b64decode(encoded), "zlib").decode()
    raise ValueError(f"Compressed source using {method} unavailable")


def _replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one anchor: {old!r}")
    return source.replace(old, new, 1)


def _cell(kind, text, ident):
    result = dict(cell_type=kind, id=ident, metadata={}, source=text.splitlines(keepends=True))
    if kind == "code":
        ast.parse(text)
        result.update(execution_count=None, outputs=[])
    return result


def _extlib_receipt(source):
    source = _replace(source, "  new_smiles_list = []\n", "  new_smiles_list = []\n  _measured_keys = {}\n")
    source = _replace(source, "            hits_count += 1\n", "            hits_count += 1\n"
                      "            if match_k14 and cand_mw is not None and best_q_nm > 0.0:\n"
                      "              _measured_keys[mid] = match_k14\n")
    return _replace(source, "  os.replace(tmp_path, sub_path)\n",
                    "  os.replace(tmp_path, sub_path)\n  globals()['SWING_REFERENCES'].update(_measured_keys)\n")


def _analog_receipt(source):
    source = _replace(
        source, "_an2_elig[:int(round(0.5 * len(_an2_elig)))]:",
        "_an2_elig[:int(round(SWING_CONFIG['analog_fraction'] * len(_an2_elig)))]:",
    )
    source = _replace(source, "                _an2_elig.sort(reverse=True)\n",
                      "                _an2_elig.sort(reverse=True)\n"
                      "                _an2_original = {mid for _, mid, _, _ in "
                      "_an2_elig[:int(round(0.5 * len(_an2_elig)))]}\n")
    source = _replace(source, "        _an2_chosen = {}\n        _an2_audit =",
                      "        _an2_chosen = {}\n        _an2_applied = {}\n        _an2_audit =")
    source = _replace(
        source, "                        if _is_rerun:\n                            _ranked = _an2_out + _ranked[25:]\n",
        "                        if _is_rerun:\n"
        "                            _old_rank = next((i for i, s in enumerate(_ranked[:25], 1)\n"
        "                                              if _identify(s)[0] == _ka_can or s == _sa_use), None)\n"
        "                            _an2_applied[_mid] = {'smiles': _sa_use, 'rank_before_insert': _old_rank,\n"
        "                                                   'added_by_widening': _mid not in _an2_original}\n"
        "                            _ranked = _an2_out + _ranked[25:]\n",
    )
    return _replace(source, "        _audit['an2'] = _an2_audit\n",
                    "        _audit['an2'] = _an2_audit\n        _audit['an2_live_applied'] = _an2_applied\n")


def _record_restores(source):
    source = _replace(source, "    new, changed, r1, missing = [], 0, 0, 0\n",
                      "    new, changed, r1, missing = [], 0, 0, 0\n    restored = set()\n")
    source = _replace(source, "            if lst:\n                y = ';'.join(lst)\n",
                      "            if lst:\n                y = ';'.join(lst)\n                restored.add(m)\n")
    return _replace(source, "    print('[strat] applied:',",
                    "    globals()['SWING_RESTORED'] = restored\n    print('[strat] applied:',")


def _pair_verification(source):
    for old, new in PAIR_EDITS:
        source = _replace(source, old, new)
    return source


PAIR_EDITS = (
    ("_root = _ig_Path(str(globals().get('ROOT', '/kaggle/working')))", "_root = SWING_PAIR_ROOT"),
    ("_test_df = _ig_pd.read_parquet(_test_pq)", "_test_df = _ig_pd.read_parquet(_root / 'verification.parquet')\n"
      "        _test_df = _test_df[_test_df.molecule_id.astype(str).isin(SWING_PAIRS)]"),
    ("_site_dir = str(_root / 'ice_site')", "_site_dir = str(ROOT / 'ice_site')"),
    ("        # 6. STRICT sum_lam", """        accepted = SWING_VERIFY(
            SWING_PAIRS, [_ice_out, _gl_out, _v10_out, _v9_out, _cp_out, _v11_out],
            _audit['pos_lams'], _gl_fuse.rerank_multi, lambda smi: _identify(smi)[1],
            lambda smi: _identify(smi)[0],
        )
        _audit.update(status='checked_pairs', accepted=len(accepted))
        return accepted

        # 6. STRICT sum_lam"""),
    ("\n_run_e143()\n", "\nSWING_PAIR_WINNERS = _run_e143()\n"),
)


def _qwen_code(repo):
    # Keep the worker entrypoints under version control and reuse the project package.
    worker = json.loads((repo / "configs" / "exp_198_qwen_worker_sources.json").read_text(encoding="utf-8"))
    modules = (
        'casmi/metric.py',
        'casmi/submission.py',
        'casmi/sprint_io.py',
        'casmi/sprint_data.py',
        'casmi/sprint_models.py',
        'casmi/sprint_train.py',
        'casmi/sprint_fusion.py',
        'casmi/sprint_pipeline.py',
        'casmi/formula_model.py',
        'casmi/formula_v2.py',
        'casmi/structure_decoder.py',
        'casmi/class3_bench.py',
        'casmi/class3_judge.py',
        'casmi/edit_pilot.py',
        'casmi/qwen_generator.py',
        'casmi/__init__.py',
    )
    result = {name: (repo / "src" / name).read_text(encoding="utf-8") for name in modules}
    result.update(worker)
    result["worker_boot.py"] = BOOT_QWEN
    for name, source in result.items():
        ast.parse(source, filename=name)
    return result


def _wrapped(text, label, audits):
    return (f"_swing.optional(_swing_lzma.decompress(_swing_b64.b85decode({_encode(text)!r})).decode(),"
            f" globals(), {label!r}, {audits!r})")


def _reference_requirements(source):
    """Read the actual worker version asserted by the frozen baseline."""
    tree = ast.parse(_unpack(source, "b85decode"))
    packed = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "FROZEN_B64" for t in node.targets))
    baseline = json.loads(base64.b64decode(packed))
    versions = {match for cell in baseline["cells"]
                for match in re.findall(r"assert meta\['rdkit'\] == '([0-9.]+)'", _source(cell))}
    if len(versions) != 1:
        raise ValueError("The frozen baseline does not declare one simulator RDKit version")
    return {"forward_worker_rdkit": versions.pop(),
            "unresolved_assets": ["embedded upstream analog weights", "inherited external scorer attachments"]}


def _run_if_ready(source, label):
    return (f"if SWING_RUNTIME_READY:\n"
            f"    exec(compile(_swing_lzma.decompress(_swing_b64.b85decode({_encode(source)!r})).decode(),"
            f" {label!r}, 'exec'), globals())")


def _header(config, mode):
    return f"""# {config['exp_id']} · {config['title']}

J · December 12, 2026

Hypothesis. {config['hypothesis']}

Inputs are the original 0.526 notebook attachments with their exact version pins.
{('This variant also uses the pinned Exp_123 v2 and edit-pilot packages.' if mode == 'qwen' else '')}
The inherited source and author credits follow below. Kaggle first inspects mounted inputs and worker pins.

GPU. Kaggle offline T4. Use two T4 GPUs for Qwen. The original 12-query preview took
45.8 minutes. Full scored runtime remains unmeasured here. The same cap applies to each
forward worker. CPU execution is impractical. L4 and A100 timings are unavailable.

Outputs are the submission CSV and optional-stage receipts. No leaderboard score or
molecule-disjoint benchmark has been measured for this variant. A preview with a blocked preflight
writes the input report and skips inference.

Verdict.
"""


def build_locked_fusion(base_path, repo, destination, specs):
    """Materialize guarded drafts without executing any notebook or external model."""
    base_bytes = base_path.read_bytes()
    base = json.loads(base_bytes)
    qwen_code = _qwen_code(repo) if any(config["mode"] == "qwen" for config in specs) else {}
    runtime_code = {
        f"locked_fusion_support/{name}.py": (repo / "src" / "casmi" / f"{name}.py").read_text(encoding="utf-8")
        for name in ("locked_fusion_runtime", "metric", "submission")
    }
    runtime_code["locked_fusion_support/__init__.py"] = ""
    source = {i: _source(c) for i, c in enumerate(base["cells"], 1)}
    assert len(source) == 61 and "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)" in source[4]
    assert "ENABLE_EXTLIB2 = False" in source[4] and "EXTLIB_CROSS_ADDUCT = False" in source[4]
    six = _unpack(source[55], "b64decode")
    assert "_bgt = min(1500.0," in six and "[0.25, 0.25, 0.22, 0.10, 0.10, 0.08]" in six
    reference = _reference_requirements(source[12])
    extlib = _extlib_receipt(_unpack(source[28], "b85decode"))
    peer_pass = _pair_verification(six)
    ast.parse(extlib)
    ast.parse(peer_pass)
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    for config in specs:
        mode = config["mode"]
        exp_id = config["exp_id"]
        notebook = deepcopy(base)
        notebook["metadata"].pop("papermill", None)
        kaggle = notebook["metadata"]["kaggle"]
        kaggle.update(isGpuEnabled=True, isInternetEnabled=False)
        data = kaggle["dataSources"]
        if mode == "qwen":
            data.extend({"sourceType": "datasetVersion", "sourceId": pin} for pin in PINS_QWEN
                        if all(entry["sourceId"] != pin for entry in data))
        config_code = (f"SWING_CONFIG = {config!r}\n"
                       f"SWING_REFERENCE = {reference!r}\n"
                       "print('Configuration loaded', SWING_CONFIG['exp_id'])")
        setup = SETUP.replace("PAYLOAD", repr(_encode(json.dumps(runtime_code))))
        cells = [_cell("markdown", _header(config, mode), exp_id + "-header"),
                 _cell("code", config_code, exp_id + "-config"), _cell("code", setup, exp_id + "-setup")]
        for i, original in enumerate(base["cells"], 1):
            if i in PREVIEW_FIGURES:
                continue
            text = source[i]
            kind = original["cell_type"]
            if mode == "npx" and i == 4:
                text = _replace(text, "NPX_RANK1 = True", "NPX_RANK1 = False")
            if mode in {"shield", "qwen"} and i == 28:
                text = extlib
            if i == 55 and mode == "shield":
                text = _replace(
                    six,
                    "            _ord_fc = _fc_evidence_order(_rows_fc, _neutral_masses.get(_mid), None, lock_r1=False, is_virt=None, w_spec=0.0)",
                    "            _lead_key = _identify(_top25[0])[0]\n"
                    "            _shielded = bool(_lead_key and SWING_REFERENCES.get(_mid) == _lead_key)\n"
                    "            _ord_fc = _fc_evidence_order(_rows_fc, _neutral_masses.get(_mid), None, "
                    "lock_r1=_shielded, is_virt=None, w_spec=0.0)\n"
                    "            if _shielded:\n"
                    "                _audit['measured_leads_protected'] = _audit.get('measured_leads_protected', 0) + 1",
                )
            if i == 55 and mode == "analog":
                text = _analog_receipt(six)
            if i == 58 and mode == "analog":
                text = _record_restores(text)
            if i == 60:
                text = _replace(text, "assert _v66ag_analog.is_file(), 'V66AG analog channel did not finish'\n"
                                "_v66ag_n_analog = len(_v66ag_json.loads(_v66ag_analog.read_text()))\n"
                                "assert _v66ag_n_analog > 0, 'V66AG analog channel returned no candidates'",
                                "try:\n    _v66ag_n_analog = len(_v66ag_json.loads(_v66ag_analog.read_text()))\n"
                                "except (OSError, ValueError) as _analog_error:\n"
                                "    _swing.record(globals(), 'analog final audit', 'unavailable', reason=str(_analog_error))\n"
                                "    _v66ag_n_analog = 0")
            if kind == "code":
                ast.parse(text, filename=f"inherited-{i}")
            if i in OPTIONAL:
                text = "if SWING_RUNTIME_READY:\n    " + _wrapped(text, *OPTIONAL[i])
            elif kind == "code":
                text = _run_if_ready(text, f"inherited-{i}")
            cells.append(_cell(kind, text, f"{exp_id}-base-{i}"))
            if i == 55 and mode == "analog":
                cells.append(_cell("code", "if SWING_RUNTIME_READY:\n    _swing.analog_diagnostics(_swing.observe_analog_fusion, globals())",
                                   f"{exp_id}-fusion-ranks"))
            if i == 58 and mode == "analog":
                cells.append(_cell("code", "if SWING_RUNTIME_READY:\n    _swing.analog_diagnostics(_swing.finish_analog_receipt, globals())",
                                   f"{exp_id}-analog-receipt"))
            if i == 28 and mode == "qwen":
                code = (f"if SWING_RUNTIME_READY:\n    SWING_QWEN_CODE = _swing_json.loads(_swing_lzma.decompress("
                        f"_swing_b64.b85decode({_encode(json.dumps(qwen_code))!r})))\n    _swing.start_qwen(globals())")
                cells.append(_cell("code", code, f"{exp_id}-start"))
            if i == 58 and mode == "qwen":
                code = f"if SWING_RUNTIME_READY:\n    _swing.finish_qwen(globals(), {PAIR_EDITS!r})"
                cells.append(_cell("code", code, f"{exp_id}-admit"))
        cells.append(_cell("code", "if SWING_RUNTIME_READY:\n    _swing.finalize(globals())\nelse:\n    print('Preflight finished without running inference. See the experiment preflight JSON.')", exp_id + "-final"))
        if sum(len(_source(cell).encode()) for cell in cells) >= 1_000_000:
            raise ValueError(f"{exp_id} exceeds the Kaggle source budget")
        notebook.update(cells=cells, nbformat_minor=max(5, notebook["nbformat_minor"]))
        name = destination / f'{exp_id.replace("_", "")}_{config["slug"]}.ipynb'
        rendered = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")) + "\n"
        if len(rendered.encode("utf-8")) >= 1_000_000:
            raise ValueError(f"{exp_id} exceeds the serialized notebook budget")
        name.write_bytes(rendered.encode("utf-8"))
        written.append(name)
    print("Reference input", base_path.name, "bytes", len(base_bytes))
    return written
