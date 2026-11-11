# exp_081 namespace failure and repair

Author: J · 2026-11-09

The supplied fork-of-notebookdade458e72.log and download (12).txt show the same failure: at about 3144 seconds the read-only source-neighborhood observer called baseline_diagnostics.neutral_mass, which attempted a lazy relative import of sprint_data. By then the upstream engine had legitimately loaded its own casmi package from v43_v4code. That package has no sprint_data module, causing ModuleNotFoundError. This is our adapter bug; upstream Engine 2 and PubChem completed successfully before it.

Permanent repair: import the adduct constants when our diagnostic module is first loaded, before the subprocess releases the casmi import name to the upstream package. Numerical mass constants and model/inference code remain the same. The regression fixture now installs an actual upstream-only casmi package before running the observer; the earlier fixture did not model this part of the real environment. All 13 diagnostic tests pass with this stronger simulation.

The runtime ended. Logs cannot restore arrays or prediction JSON. If the failed Kaggle version retained its Output files, those remain potential recovery inputs; their availability has not been inspected. Otherwise use a fresh Kaggle session. This failure does not call for rerunning the separate 074 Drive preparation.

For an immediate fix using the currently attached code, add this cell after Setup [cell 02] and before Workflow [cell 03], then Run All in a fresh session. It patches only the extracted helper source; the subprocess will import the repaired file. It is harmless when the permanent fix is already present.

```python
# exp_081 repair: bind our adduct constants before upstream imports its casmi.
import ast
import importlib
from pathlib import Path
from casmi import baseline_diagnostics as diagnostics

module_path = Path(diagnostics.__file__)
source = module_path.read_text(encoding="utf-8")
old = "    from .sprint_data import ADDUCTS,SHIFTS\n"

if old in source:
    anchor = "SCHEMA = 1"
    assert anchor in source, "Unexpected helper layout; stopping before editing."
    repaired = source.replace(old, "", 1).replace(
        anchor, "from .sprint_data import ADDUCTS, SHIFTS\n\n" + anchor, 1
    )
    ast.parse(repaired)
    module_path.write_text(repaired, encoding="utf-8")
    importlib.invalidate_caches()
    importlib.reload(diagnostics)

assert "sprint_data" not in diagnostics.neutral_mass.__code__.co_names
assert abs(diagnostics.neutral_mass(101.007276, "[M+H]+") - 100.0) < 1e-8
print("081 namespace fix ready. Run the original [cell 03] next.")

```
