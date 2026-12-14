"""Generate a local Kaggle comparison from user-provided source. Do not publish upstream weights."""
import ast
import hashlib
import json
from pathlib import Path
from .locked_fusion_build import _cell, _encode, _replace, _source, _unpack


def _worker(code):
    code = _replace(code, "from challenge import Candidate, catalogue_rows",
                    "from challenge import feature_rows, probabilities")
    code = _replace(code, "self.bitorder = self.index", """self.patents = np.load(directory / "pc_lpatent.npy", mmap_mode="r")
        if len(self.patents) != len(self.mass):
            raise ValueError("Misaligned patents")
        self.bitorder = self.index""")
    code = _replace(code, "def search(self, mass, logits, key_fn, limit=55):",
                    "def search(self, mass, logits, key_fn, rule):")
    a, b = code.index("        docs = "), code.index("        return candidates, structures")
    code = code[:a]+"""        idx, x = feature_rows(scores, self.lsid[lo:hi], self.lpmid[lo:hi], self.patents[lo:hi], rule["shortlist"])
        probability = probabilities(x, rule["weights"])
        candidates, structures = [], {}
        for i in np.argsort(-probability, kind="stable"):
            row = lo + idx[i]
            smi = self.buf[int(self.off[row]):int(self.off[row+1])].tobytes().decode("ascii")
            key = key_fn(smi)
            if key and key not in structures:
                structures[key] = smi
                candidates.append(dict(key=key, prob=float(probability[i])))
                if len(candidates) == 25:
                    break
"""+code[b:]
    code = _replace(code, 'smiles_to_inchikey14, job["limit"]', 'smiles_to_inchikey14, job["rule"]')
    return _replace(code, '[asdict(c) for c in candidates]', 'candidates')


def _package(root):
    prior = json.loads((root/"notebooks/exp_193_pubchem_challenger_kaggle.ipynb").read_text("utf8"))
    cells = prior["cells"]
    setup = _source(cells[2])
    archive = json.loads(_unpack(setup, "b85decode"))
    src = root/"src/casmi"
    payload = {"exp193_search.py": _worker(archive["exp193_search.py"]),
               "exp193_policy.py": (src/"open_rank.py").read_text("utf8"),
               "exp193_metric.py": (src/"metric.py").read_text("utf8").replace(
                   "mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)",
                   "Chem.RemoveStereochemistry(mol)\n        mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)"),
               "exp193_merge.py": (src/"open_merge.py").read_text("utf8"),
               "validator": (src/"submission.py").read_text("utf8").replace("from .metric", "from metric")}
    for k, code in payload.items():
        ast.parse(code, filename=k)
    lines = setup.splitlines()
    lines[2] = "_EXP192_CELL_ARCHIVE = _ajson.loads(_alz.decompress(_ab64.b85decode("+repr(_encode(json.dumps(payload)))+")))"
    setup = _replace("\n".join(lines), '"pc_lpmid.npy",', '"pc_lpmid.npy", "pc_lpatent.npy",')
    setup = _replace(setup, '"search.py": "exp193_search.py",', '"validator.py": "validator", "search.py": "exp193_search.py",')
    setup = setup.replace("Exp_193", "Exp_203")
    start = _source(cells[4]).split("# Exp_193 search starts")[1].split("\n", 1)[1]
    start = _replace(start, 'if not IS_RERUN:\n    targets = targets[:12]', '')
    start = _replace(start, 'limit=EXP193_CONFIG["limit"],', '')
    end = _source(cells[-1])
    end = end[end.index("end = EXP193_START"):]
    end = _replace(end, "    rc = None", '    raise RuntimeError("Search timed out. Control retained.")')
    end = _replace(end, "if not any(", """summary = json.loads((EXP193_RUN/"search_report.json").read_text())
if summary["searched"] + len(summary["skipped"]) != summary["targeted"]:
    raise RuntimeError("Incomplete search. Control retained.")
if not any(""")
    return prior, setup, start, end, payload


def assemble(root, cfg, source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != cfg["sha256"]:
        raise ValueError("Unexpected 0.526 source revision")
    prior, setup, start, end, payload = _package(root)
    report = json.loads((root/"experiments/exp_202.json").read_text("utf8"))
    params = json.loads((root/"configs/exp_202.json").read_text("utf8"))
    rule = {k:params[k] for k in ("library_cutoff","shortlist","promotion_ratio")}
    rule.update(report["policy"], weights=report["weights"])
    config = dict(rule=rule, seed=cfg["seed"], search_end_hours=cfg["search_hours"],
                  final_end_hours=cfg["end_hours"])
    intro = """# Exp_203 · Independent mass-window retrieval alongside the 0.526 pipeline
J and Codex · 2026-12-13 · idea_234 · local experiment, eligibility review outstanding.

Hypothesis. A separately trained listwise search can recover answers the original 25 missed. Search all molecules. After rollback, protect strong references and changed ExtLib leaders. When the catalogue winner is absent, add up to two outsiders, allowing a sufficiently confident winner to lead.

Inputs are the supplied six-scorer source, its original datasets, and the Exp_193 search mounts. Exp_202 provides seven coefficients trained on 123 competition molecules, using Gluzdov's fold-safe FPNet, Özer's code and PubChem documentation. No panel labels are embedded. Inherited analog and scorer training recipes still need verification before prize use. Official identities use RDKit 2026.03.3. The original isolated forward workers require 2025.03.6.

Offline dual T4 only. Good and recommended preview runs full retrieval plus the original 12-query smoke comparison. Allow 1–3 h. Full comparison targets 6–8.8 h. Single T4, L4, A100 and CPU cannot run the dual-device schedule. Times are estimates.

Review exp203_comparison.json, exp203_control.csv and exp203_challenger.csv. The preview leaves the original submission file alone. Only a complete validated scoring run replaces it. The preview has placeholders for unprocessed control rows and provides no accuracy estimate.

Verdict pending. Keep the current scored result until verified."""
    notebook = json.loads(source.read_text("utf8"))
    kg = notebook["metadata"]["kaggle"]
    kg.update(isInternetEnabled=False, isGpuEnabled=True)
    for d in prior["metadata"]["kaggle"]["dataSources"]:
        if d not in kg["dataSources"]:
            kg["dataSources"].append(d)
    old = notebook["cells"]
    cells = []
    def add(code, name, kind="code"):
        cells.append(_cell(kind, code, "open-"+name))
    add(intro, "intro", "markdown")
    add(f"import time, random, numpy as np\nEXP193_START=time.monotonic()\nCONFIG={config!r}\nEXP193_CONFIG=CONFIG\nrandom.seed(CONFIG['seed'])\nnp.random.seed(CONFIG['seed'])\nprint(CONFIG)", "config")
    add(setup+"\ntorch.manual_seed(CONFIG['seed'])\ntorch.backends.cudnn.deterministic=True\ntorch.backends.cudnn.benchmark=False\nprint('Offline dependencies ready')", "setup")
    for i, c in enumerate(old):
        if i in (0,1):
            continue
        text = _source(c)
        if i == 27:
            add(_source(prior["cells"][19]), "before")
        if i == 54:
            body = _unpack(text, "b64decode")
            a, b = body.index("        _pool_p, = "), body.index("        _spec = _ig_ilu.spec_from_file_location('casmi_mass_conv_e143'")
            body = body[:a]+"""        _pool_p = exp193_control_assets["pool"] / "pool_meta.parquet"
        _annot_p = exp193_control_assets["prior"] / "pubchemlite_annotations.parquet"
        _chem_p = exp193_control_assets["models"] / "code/casmi/chem.py"
"""+body[b:]
            ast.parse(body)
            text = body
        if i == 60:
            text = text.replace("All code is unchanged from the public notebooks it comes from.", "Original sources and credits follow. Exp_203 changes mount resolution and adds retrieval.")
        add(text, str(i), c["cell_type"])
        if i == 5:
            add(start, "start")
        if i == 27:
            add(_source(prior["cells"][21]), "locks")
    add(end+"\nprint('Paired run complete', time.monotonic()-EXP193_START, 'seconds')", "finish")
    notebook["cells"] = cells
    notebook.update(nbformat=4, nbformat_minor=5)
    encoded = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")).encode()
    if len(encoded) >= 1000000:
        raise ValueError(f"Kaggle notebook too large: {len(encoded)}")
    dest = root/cfg["output"]
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(encoded)
    return len(encoded), len(kg["dataSources"]), payload


def cpu_smoke(root, cfg, payload, panel):
    """Use a copy of the project's reduced search fixture, with synthetic patent counts."""
    import shutil
    import subprocess
    import sys
    from tempfile import TemporaryDirectory
    import time
    import numpy as np
    import pandas as pd
    with TemporaryDirectory() as td:
        run = Path(td)
        prior = shutil.copytree(panel/"fixture", run/"fixture")
        np.save(prior/"pc_lpatent.npy", np.zeros_like(np.load(prior/"pc_lsid.npy")))
        for f, key in (("search", "search"), ("metric", "metric"), ("challenge", "policy")):
            (run/(f+".py")).write_text(payload["exp193_"+key+".py"], encoding="utf8")
        (run/"proposals").mkdir()
        notebook = json.loads((root/cfg["output"]).read_text("utf8"))
        tree = ast.parse(_source(notebook["cells"][1]))
        settings = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
                                         and n.targets[0].id == "CONFIG"))
        inputs = dict(prior=prior, comp=prior, pool=panel/"casmi26-v2-pool",
                      models=panel/"casmi26-v4b-models", fold=panel)
        targets = pd.read_csv(prior/"sample_submission.csv", dtype=str).molecule_id.tolist()
        job = dict(paths={k:str(v.resolve()) for k,v in inputs.items()}, targets=targets,
                   deadline=time.monotonic()+180, rule=settings["rule"])
        (run/"job.json").write_text(json.dumps(job))
        cmd = "import json,search; search.run_search(json.load(open('job.json')),device='cpu')"
        result = subprocess.run([sys.executable, "-c", cmd], cwd=run, capture_output=True,
                                timeout=200, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr[-1800:])
        found = json.loads((run/"proposals"/(targets[0]+".json")).read_text())
        if not found["candidates"]:
            raise ValueError("CPU fixture returned no candidates")
        return len(found["candidates"])
