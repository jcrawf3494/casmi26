---
name: notebook-precheck
description: Pre-flight check of a Jupyter/Colab notebook (.ipynb) for programming errors BEFORE it is run — undefined variables, missing imports, names used before definition, cross-cell ordering bugs, syntax errors, and semantic slip-ups. Always use this skill whenever the user asks to double-check, lint, verify, or sanity-check a notebook, asks "will this run?", mentions NameError / undefined variable / missing import problems, or uploads an un-run notebook for checking. Also use it as a self-check immediately after writing or heavily editing any notebook, before telling the user it is ready to run.
---

# Notebook Precheck (CASMI 2026)

Goal: catch the "simple" mistakes that waste GPU sessions — calling things that were
never imported, using variable names that were never made, cells that only work because
they were run out of order — BEFORE the notebook burns an hour of A100 time.
This is the pre-run counterpart to `notebook-review` (which audits notebooks AFTER
execution). Two parts, always in this order: the deterministic script, then your own
semantic pass. Never skip either.

## Part 1 — Run the deterministic checker (always first)
```bash
python scripts/check_notebook.py <path/to/notebook.ipynb>        # human-readable
python scripts/check_notebook.py <path/to/notebook.ipynb> --json # structured
```
What it catches, cross-cell and in Restart-&-Run-All order:
- **ERROR** — syntax errors; names used but never defined anywhere in the notebook
  (missing imports get a suggested import line, e.g. `np` → `import numpy as np`);
  module-level use of a name before any definition.
- **WARNING** — names defined only in a LATER cell (works if cells were executed out of
  order, breaks a fresh top-to-bottom run — the classic Colab trap); unknown names after
  a `from x import *`.
- **NOTE** — shadowed builtins (`list = [...]`), duplicate imports across cells,
  imported-but-unused modules.
- **ERROR, rules.md §0.9** — anything that hashes, digests or checksums our own files, runs or
  artifacts: importing `hashlib`/`zlib`/`cryptography`, calling `sha256`/`md5`/`blake2b`/
  `hexdigest`/`crc32`, a run path sliced out of a digest (`digest[:20]`), a `.sha256` marker, or
  a `print('hashing input', ...)` pass. Cell 00 is skipped, because the generated package copy
  carries the §0.9 carve-outs (the cell-00 source stamp and `external_pool.key_fingerprint`);
  comments and docstrings that merely describe the rule do not fire. Added 2026-11-01 after
  exp_042 wrote a digest-named run folder eight days after the rule was decided; `src/casmi/`
  is held to the same rule by `tests/test_no_hashing_rule.py`.
It understands IPython syntax (`!pip`, `%cd`, `x = !ls`, `%%` cell magics are skipped and
reported as skipped) and Python 3 comprehension scoping.

**Interpret, don't parrot.** Before reporting any finding to the user, verify it against
the source. Known false-positive sources the script cannot see — check these before
calling something an ERROR:
- names created dynamically (`exec`, `globals()[...]`, `%run other.ipynb`, `%store -r`)
- names injected by a `%%` cell magic or by Colab itself
- names from a `*` import (script already downgrades these to WARNING)
If one of these applies, report it as "cannot verify statically" — not as clean, not as
broken. If the script exits with errors, the verdict is FIX FIRST regardless of how good
the rest looks.

## Part 2 — Semantic pass (what static analysis can't see)
Read the notebook top to bottom as if executing it fresh, and check:
For newly authored experiments/new output designs, also verify rules.md §1c: saved artifact
filenames use `expNNN_<description>.<extension>`, including bundle contents, and producer,
reader, CONFIG, header and download instructions agree. Fixed names such as `submission.csv`
need a documented consumer and technical reason. This is a semantic review requirement;
the deterministic checker does not enforce these filenames. Do not fail or rename already-made
notebooks/artifacts solely for their legacy output names. Shared repository ledgers and the
established `exp_NNN_...ipynb` notebook names are retained.

1. **Right name, wrong variable.** Defined-but-wrong references: using `df` where `df_test`
   was meant, `result` overwritten in a loop then used as if per-item, stale variables
   reused after their meaning changed.
2. **Attribute/method typos** (`np.aray`, `.groupby` on a numpy array) and API misuse
   that parses fine but crashes at runtime.
3. **Dict/config keys and column names.** Every `CONFIG[...]` key exists in CONFIG; every
   dataframe column referenced matches the schema established earlier in the notebook or
   in the competition docs (`ms2_mzs`, `ms2_normalized_intensities`, `precursor_mz`,
   `collision_energy_ev`, `normalized_smiles`, `inchikey14`, `adduct`, `molecule_id`...).
4. **Paths** — consistent with `casmi.paths`; no hardcoded `/content/...`; outputs point
   at permanent Drive locations (rules.md §4), not runtime-local scratch.
5. **Order-of-operations traps**: files read before the cell that creates them, models
   used before load, pip install after the import it enables, Drive mounted after first use.
5b. **Runtime contract (rules.md §1.3a).** The deterministic script's pass 5 flags as ERROR:
   no `runs_on` in CONFIG; either platform marker (`/var/colab/hostname`,
   `KAGGLE_KERNEL_RUN_TYPE`) missing; the platform inferred from `/kaggle/input`
   (`exists`/`isdir`), since Colab mounts Kaggle datasets there; the platform inferred from
   whether `google.colab` imports (`try: import google.colab ... except ImportError`), since the
   Kaggle image ships it; and no `assert paths.ENV == CONFIG['runs_on']`. By hand, also check
   that the header's `Runs on:` line matches `runs_on`, that nothing branches on platform, and
   that `google.colab` is only imported after the guard. Searching `/kaggle/input` with
   `glob` for an attached Dataset is fine. The fix is always the guard from docs/ENV.md
   "Runtime contract", never a reordering of the old checks.
5b1. **Kaggle auth (rules.md §1.3c).** The script flags as ERROR any `kaggle.json`,
   `KAGGLE_KEY` or `KAGGLE_USERNAME` in the notebook's own code. The fix is the canonical cell in
   docs/ENV.md "Kaggle API authentication": `KAGGLE_API_TOKEN` set before `import kaggle`.
5b2. **Cell 00 (rules.md §1.3b).** New notebooks have a generated **loader** cell 00
   (`# [cell 00] casmi loader`); the script runs `tools/casmi_code.py check` on it and flags as
   ERROR: no cell 00 in a notebook that imports `casmi`, a loader that is not the first code cell
   or is for the wrong platform, a `casmi` import missing from `CASMI_MODULES`, a listed module not
   in `src/casmi/`, and on Kaggle a `CASMI_ATTACH` without `casmi26-code` or a header
   `Attach on Kaggle:` line that differs from it. The fix is `python tools/casmi_code.py cell
   <notebook>` (plus `--attach ...` on Kaggle), never a hand edit. Old notebooks with an embedded
   stamped cell 00 are still checked for staleness as before (fix: `python -m casmi.stamp
   <notebook>`); do not convert them. The script ignores cell 00's text for every other check.
5c. **Third-party API drift.** A name that exists in a library's docs may not exist in the
   version the runtime installs, and a static check cannot see that. Cross-check every
   third-party import against [docs/ENV.md](docs/ENV.md), which records what Colab's Python
   version actually resolves and the shims that follow — e.g. matchms renamed
   `ModifiedCosine` to `ModifiedCosineGreedy` in 0.32.0, and Colab's Python 3.13 installs
   0.33.1, so a direct `from matchms.similarity import ModifiedCosine` is an ImportError at
   cell-run time. Flag it as an ERROR and give the alias from ENV.md as the fix. If an import
   is not covered there, say so rather than assuming it resolves.
6. **Cheap-to-catch runtime hazards**: division by a possibly-empty list's length, iterating
   a dict while mutating, `.append` on the wrong accumulator, tqdm around a generator that
   gets exhausted twice.
7. **Project-rules quick pass** (flag, don't block, unless rules.md says MUST): hypothesis
   header present, every cell ends with a print (rules.md §2), seeds set, RDKit pinned.

## Report format
1. **Verdict first**: `READY TO RUN` / `REVIEW WARNINGS` / `FIX FIRST`.
2. **Findings table**: severity · cell · line · issue · exact fix. Merge script + semantic
   findings; mark which came from the script and which from review.
3. **Corrected cells**: for every ERROR, provide the fixed cell (or the exact line to add
   and where — missing imports go in the setup cell per project convention, not scattered).
4. One line on anything you could NOT verify statically and why.
Keep it tight: a precheck that takes longer to read than the notebook defeats the purpose.
