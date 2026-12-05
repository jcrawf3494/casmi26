"""Assemble Kaggle workbooks locally from J's supplied Apex notebook and our overlay cells."""
import argparse
import ast
import copy
import json
import re
from pathlib import Path

from casmi_code import find_cell


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "exp161_joint-families_v3": "exp_161_apex-joint-families.ipynb",
    "exp163_targeted-rank-one_v2": "exp_163_apex-targeted-rank-one_v2.ipynb",
    "exp164_family-catalogue": "exp_164_apex-family-catalogue.ipynb",
    "exp165_deep-fallback": "exp_165_apex-deep-fallback.ipynb",
    "exp166_catalogue-first": "exp_166_apex-catalogue-first.ipynb",
    "exp167_family-weight": "exp_167_apex-family-weight.ipynb",
    "exp170_ms-gpt": "exp_170_apex-ms-gpt.ipynb",
    "exp171_frigid": "exp_171_apex-frigid.ipynb",
    "exp172_mass-lm": "exp_172_apex-mass-lm.ipynb",
    "exp173_combined-generators": "exp_173_apex-combined-generators.ipynb",
    "exp174_linked-off": "exp_174_apex-linked-off.ipynb",
    "exp175_extlib2": "exp_175_apex-extlib2.ipynb",
    "exp176_extlib2-cross-adduct": "exp_176_apex-extlib2-cross-adduct.ipynb",
}

# Edits to the inherited Apex cells, read from the overlay's CONFIG['apex_edits'] (Exp_174 onward).
APEX_EDIT_KEYS = {"linked_analogues", "extlib2", "cross_adduct"}
LINKED_CALL = "\n_i1_root = str(globals().get('ROOT', '/kaggle/working'))\ntry:\n    i1_run(_i1_root)\n"
LINKED_OFF = ("\n# Switched off by CONFIG['apex_edits']: the submission written by the stage before stands.\n"
              "print('[i1] linked-neighbour analogues switched off; the pipeline submission is kept', flush=True)\n")
EXT2_LOAD = "      meta2_df = pd.read_parquet(ext2_meta_hits[0])\n"
EXT2_SCREEN = (
    "      # Host rule 750330: drop NIST-derived rows; skip Source C when its provenance cannot be read.\n"
    "      _ext2_prov = [c for c in meta2_df.columns if any(t in str(c).lower() for t in EXT2_PROVENANCE_TERMS)]\n"
    "      if not _ext2_prov:\n"
    "        raise ValueError('Source C has no provenance column, so NIST rows cannot be excluded')\n"
    "      _ext2_nist = np.zeros(len(meta2_df), dtype=bool)\n"
    "      for _ext2_col in _ext2_prov:\n"
    "        _ext2_nist |= meta2_df[_ext2_col].astype(str).str.contains('nist', case=False, na=False).to_numpy()\n"
    "      print(f'[apex-extlib] Source C compliance (rule 750330): columns={_ext2_prov} '\n"
    "            f'excluded_rows={int(_ext2_nist.sum())} of {len(meta2_df)}')\n"
)
EXT2_LOOP = "      for idx in range(n2):\n        try:\n"
EXT2_SKIP = "          if _ext2_nist[idx]:\n            continue\n"
EXTLIB2_CHECK = '''# [cell 00c] ExtLib2 attachment and NIST screen (host rule 750330), checked before Apex runs
import glob as _ext2_glob
import pyarrow.parquet as _ext2_parquet
EXT2_PROVENANCE_TERMS = ('source', 'library', 'origin', 'collection', 'provenance')
_ext2_files = {name: sorted(_ext2_glob.glob(f'/kaggle/input/**/{name}', recursive=True), key=len)
               for name in ('ext2_meta.parquet', 'ext2_offsets.npy', 'ext2_mz_flat.npy', 'ext2_in_flat.npy')}
_ext2_missing = [name for name, hits in _ext2_files.items() if not hits]
assert not _ext2_missing, f'Attach casmi26-extlib2 (Add Input); missing {_ext2_missing}'
_ext2_table = _ext2_parquet.read_table(_ext2_files['ext2_meta.parquet'][0])
_ext2_needed = {'ionization_mode', 'precursor_mz'} - set(_ext2_table.column_names)
assert not _ext2_needed, f'ExtLib2 metadata lacks {sorted(_ext2_needed)}'
_ext2_prov = [c for c in _ext2_table.column_names if any(t in c.lower() for t in EXT2_PROVENANCE_TERMS)]
_ext2_frame = _ext2_table.select(_ext2_prov).to_pandas() if _ext2_prov else None
EXT2_NIST_ROWS = (int(sum(_ext2_frame[c].astype(str).str.contains('nist', case=False, na=False).sum() for c in _ext2_prov))
                  if _ext2_prov else None)
if not _ext2_prov:
    print('[cell 00c] WARNING: ExtLib2 has no provenance column, so Apex will skip Source C (NIST cannot be excluded)')
print(f"[cell 00c done] ExtLib2 {_ext2_files['ext2_meta.parquet'][0]} · rows {_ext2_table.num_rows} · "
      f"provenance columns {_ext2_prov} · NIST rows removed at load {EXT2_NIST_ROWS}")
del _ext2_table, _ext2_frame
'''


def source(cell):
    return "".join(cell["source"])


CODE_PREFLIGHT = '''
# Inspect the attached package now. The inherited Apex code manages its own import paths.
from pathlib import Path as _CasmiBundlePath
from zipfile import ZipFile as _CasmiZipFile

def _apex_code_preflight():
    required = set(CASMI_MODULES) | {"apex_fragments"}
    seen = []
    for root in _attached("casmi26-code"):
        archives = glob.glob(os.path.join(root, "**", "casmi.zip"), recursive=True)
        packages = glob.glob(os.path.join(root, "**", "casmi", "metric.py"), recursive=True)
        if archives:
            with _CasmiZipFile(archives[0]) as archive:
                names = set(archive.namelist())
                info = json.loads(archive.read("casmi/code_info.json")) if "casmi/code_info.json" in names else {}
            missing = {module for module in required if f"casmi/{module}.py" not in names}
        elif packages:
            package = _CasmiBundlePath(packages[0]).parent
            info_path = package / "code_info.json"
            info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
            missing = {module for module in required if not (package / f"{module}.py").is_file()}
        else:
            seen.append(f"{root}: no casmi.zip or casmi package")
            continue
        if not missing and info.get("commit"):
            print(f"[Apex preflight] code commit {info['commit']} from {root}")
            return root
        seen.append(f"{root}: commit {info.get('commit', 'unknown')}, missing {', '.join(sorted(missing))}")
    raise RuntimeError(
        f"Attach a casmi26-code version containing {', '.join(sorted(required))}. "
        "Attach the version published by the GitHub Action after the code PR merges. "
        + " | ".join(seen)
    )

APEX_CODE_INPUT = _apex_code_preflight()
'''


def move_code_preflight(notebook):
    """Keep the generated installer in place at runtime, with an early attachment check."""
    index = find_cell(notebook)
    cell = notebook["cells"][index]
    definitions, command = source(cell).split("\nCASMI_CODE_INFO = ", 1)
    preflight_id = f"{cell['id']}-preflight" if "id" in cell else "apex-preflight"
    notebook["cells"].insert(1, {
        "cell_type": "code",
        "metadata": {},
        "id": preflight_id,
        "execution_count": None,
        "outputs": [],
        "source": (definitions + "\n" + CODE_PREFLIGHT).splitlines(keepends=True),
    })
    command = command.replace("_attached('casmi26-code')[0]", "APEX_CODE_INPUT", 1)
    cell["source"] = ("# [cell 00] Load the verified casmi package\nCASMI_CODE_INFO = "
                      + command).splitlines(keepends=True)
    ast.parse(source(notebook["cells"][1]))
    ast.parse(source(cell))


def guard_parallax_preview(notebook):
    """Skip the inherited Parallax stage when the fast commit omits neural features."""
    matching = [cell for cell in notebook["cells"]
                if cell["cell_type"] == "code" and "PARALLAX_DIAGNOSTICS = apply(" in source(cell)]
    if len(matching) != 1:
        raise ValueError("Expected one inherited Parallax cell")
    cell = matching[0]
    before = "    elif _remaining < 180:\n"
    guard = ('    elif not RUN_PIPELINE:\n'
             '        PARALLAX_DIAGNOSTICS = {"status": "skipped_fast_commit", "control_retained": True}\n'
             '        (ROOT / "spectral_parallax_report.json").write_text('
             'json.dumps(PARALLAX_DIAGNOSTICS, indent=2), encoding="utf-8")\n')
    text = source(cell)
    if guard in text:
        return
    if text.count(before) != 1:
        raise ValueError("The inherited Parallax runtime condition differs from the supplied notebook")
    cell["source"] = text.replace(before, guard + before, 1).splitlines(keepends=True)
    ast.parse(source(cell))


def replace_once(text, old, new, what):
    if text.count(old) != 1:
        raise ValueError(f"{what}: expected exactly one match in the supplied Apex notebook")
    return text.replace(old, new, 1)


def apex_edits(overlay):
    """Read CONFIG['apex_edits'] from the overlay's config cell; an empty dict for older overlays."""
    tree = ast.parse(source(overlay["cells"][2]))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "APEX_BOARD_CONFIG" for t in node.targets):
            edits = ast.literal_eval(node.value).get("apex_edits", {})
            unknown = set(edits) - APEX_EDIT_KEYS
            if unknown:
                raise ValueError(f"Unknown apex_edits {sorted(unknown)}")
            return edits
    raise ValueError("The overlay config cell must assign APEX_BOARD_CONFIG")


def code_cell(cells, marker, what):
    matching = [cell for cell in cells if cell["cell_type"] == "code" and marker in source(cell)]
    if len(matching) != 1:
        raise ValueError(f"Expected one inherited {what} cell")
    return matching[0]


def apply_apex_edits(notebook, edits):
    """Switch inherited Apex stages as CONFIG['apex_edits'] says; each edit must match exactly once."""
    cells = notebook["cells"]
    if edits.get("linked_analogues", True) is False:
        cell = code_cell(cells, "def i1_run(", "linked-analogue")
        text = source(cell)
        head = replace_once(text, LINKED_CALL, "\0", "linked-analogue call").split("\0")[0]
        cell["source"] = (head + LINKED_OFF).splitlines(keepends=True)
    config = code_cell(cells, "ENABLE_EXTLIB2 = ", "configuration")
    text = source(config)
    for key, flag in (("extlib2", "ENABLE_EXTLIB2"), ("cross_adduct", "EXTLIB_CROSS_ADDUCT")):
        if key in edits:
            pattern = re.compile(rf"^{flag} = (True|False)\b", re.M)
            if len(pattern.findall(text)) != 1:
                raise ValueError(f"Expected one {flag} line in the Apex configuration")
            text = pattern.sub(f"{flag} = {bool(edits[key])}", text, count=1)
    config["source"] = text.splitlines(keepends=True)
    if edits.get("extlib2"):
        cell = code_cell(cells, "def _apex_extlib_overlay(", "external library")
        text = replace_once(source(cell), EXT2_LOAD, EXT2_LOAD + EXT2_SCREEN, "Source C load")
        text = replace_once(text, EXT2_LOOP, EXT2_LOOP + EXT2_SKIP, "Source C row loop")
        cell["source"] = text.splitlines(keepends=True)
        cells.insert(2, {"cell_type": "code", "metadata": {}, "id": "apex-extlib2-check",
                         "execution_count": None, "outputs": [],
                         "source": EXTLIB2_CHECK.splitlines(keepends=True)})
    for cell in cells:
        if cell["cell_type"] == "code":
            ast.parse(source(cell))


def assemble(base, overlay):
    cells = base["cells"]
    # Also accept the actual scored Exp_164 download, retaining its upstream edits and input pins.
    if source(cells[0]).startswith("# exp_164 ") and "Apex v2450" in source(cells[3]):
        cells = cells[3:]
    linked = [index for index, cell in enumerate(cells)
              if cell["cell_type"] == "code" and "def i1_run(" in source(cell)
              and "submission_pre_i1.csv" in source(cell)]
    if linked != [44] or "Apex v2450" not in source(cells[0]):
        raise ValueError("Use the supplied Apex v2450 linked-analogues notebook")
    loader = find_cell(overlay)
    header, loader_cell, config, *tail = overlay["cells"]
    if loader != 1:
        raise ValueError("The overlay must start with its header, generated loader, and config")
    combined = copy.deepcopy(base)
    # Upstream code runs verbatim through the final linked-analogue stage. Load our own
    # package afterward because the upstream kernel sets its own module search paths.
    combined["cells"] = copy.deepcopy([header, config, *cells[:linked[0] + 1], loader_cell, *tail])
    combined["metadata"].pop("papermill", None)
    kaggle = combined["metadata"]["kaggle"]
    kaggle.update(isInternetEnabled=False, isGpuEnabled=True)
    for index, cell in enumerate(combined["cells"]):
        cell["metadata"].pop("papermill", None)
        if "id" not in cell and combined.get("nbformat_minor", 0) >= 5:
            cell["id"] = f"apex-board-{index}"
        if cell["cell_type"] == "code":
            cell.update(execution_count=None, outputs=[])
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="exp161_joint-families_v3")
    parser.add_argument("--mined-edits-version-id", type=int,
                        help="Kaggle datasetVersion ID for the already-published edit table")
    parser.add_argument("--edit-pilot-version-id", type=int,
                        help="Kaggle datasetVersion ID for the already-published structure catalogue")
    parser.add_argument("--code-version-id", type=int,
                        help="Kaggle datasetVersion ID for casmi26-code (e.g. 23412992, used by Exp_165/166)")
    args = parser.parse_args()
    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for tag, name in VARIANTS.items():
        if tag != args.variant:
            continue
        overlay = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
        combined = assemble(base, overlay)
        guard_parallax_preview(combined)
        if tag == "exp161_joint-families_v3":
            header, config = combined["cells"][:2]
            header["source"] = (source(header).replace("· v1", "· v3", 1)
                                + "\n## Changelog\n\n"
                                + "- v3 (2026-12-03) verifies code attachments before the baseline runs.\n"
                                + "- v2 (2026-12-03) skips Parallax during the fast commit.\n"
                                ).splitlines(keepends=True)
            config["source"] = source(config).replace("'revision': 'v1'", "'revision': 'v3'", 1).splitlines(keepends=True)
        move_code_preflight(combined)
        apply_apex_edits(combined, apex_edits(overlay))
        data_sources = combined["metadata"]["kaggle"]["dataSources"]
        for version_id in (args.mined_edits_version_id, args.edit_pilot_version_id, args.code_version_id):
            if version_id is not None and not any(src["sourceId"] == version_id for src in data_sources):
                data_sources.append({"sourceType": "datasetVersion", "sourceId": version_id})
        for cell in overlay["cells"]:
            if cell["cell_type"] == "code":
                ast.parse(source(cell))
        output = args.out / f"{tag}.ipynb"
        output.write_text(json.dumps(combined, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        manifest[tag] = str(output.resolve())
        print(output.resolve())
    prefix = args.variant.split("_", 1)[0]
    (args.out / f"{prefix}_notebooks.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
