# Proposed rule: one platform per notebook (for J's approval)

Nothing in the repo has been changed yet. This file is the audit and the proposed rule.

## Why exp_009 failed

The repo has flipped its "where am I running?" check twice, and each flip fixed one platform by breaking the other.

| Date | Rule in force | What broke |
|---|---|---|
| session 2 | "Detect Colab first with `import google.colab`" (HANDOFF.md, precheck) | Fixed a Colab VM that had `/kaggle/input` |
| 2026-10-08 | "Detect Kaggle first with `/kaggle/input`" (rules.md §1.3, ENV.md, paths.py, template) | exp_006 had crashed on Kaggle because Kaggle ships `google.colab` |
| 2026-10-09 | (same) | exp_009 on Colab: `/kaggle/input` exists there, so the check said "Kaggle" and the assert fired |

Both checks use a signal that exists on both platforms:

- `import google.colab` succeeds on Kaggle (the Kaggle image is built from Colab's).
- `/kaggle/input` exists on Colab. Colab mounts Kaggle datasets there by default (kagglehub's Colab cache uses `DEFAULT_COLAB_CACHE_MOUNT_FOLDER = "/kaggle/input"`; checked in kagglehub source).

Two signals exist on only one platform each:

- **Colab:** `/var/colab/hostname`. `google.colab.drive.mount` checks for this file and raises "Mounting drive is unsupported in this environment" when it is missing. That is the exact error exp_006 hit on Kaggle, so we know Kaggle doesn't have the file.
- **Kaggle:** the `KAGGLE_KERNEL_RUN_TYPE` env var. kagglehub uses it as its "am I in a Kaggle notebook" check.

## Other problems of the same kind in the repo now

1. **`src/casmi/paths.py`** uses `/kaggle/input` to decide `ENV`. On a Colab VM that has `/kaggle/input`, every Colab notebook gets `paths.ENV='kaggle'`, with `COMP=/kaggle/input/...` and `CKPTS=/kaggle/working/ckpts`. Because `mkdir(parents=True)` creates that folder, outputs would land on throwaway VM disk instead of Drive. This affects exp_003, 004, 005, 007, 008 and 009 whenever the synced Drive copy is the 10-08 version.
2. **`notebooks/templates/exp_template.ipynb`** has the same `/kaggle/input` check, so every new notebook starts out with this bug.
3. **The precheck script still enforces the old "Colab first" rule** (`check_notebook.py` pass 5). It contradicts rules.md, and it missed exp_009 because it only matches `os.path.exists(...)` and exp_009 calls `os.path.isdir(...)`.
4. **The docs contradict each other.** HANDOFF.md and notebook-precheck/SKILL.md §5b say Colab first. rules.md, ENV.md and the notebook-authoring skill say Kaggle first.
5. **exp_003, 004 and 008 have a dead Kaggle branch** that hardcodes `/kaggle/input/casmi26-repo/casmi26/src`. exp_006 v4/v5 showed this path is wrong, and those notebooks never run on Kaggle anyway.
6. **exp_005 and 007** use `import google.colab` to detect Colab. On Kaggle they would try to mount Drive instead of showing their "don't run on Kaggle" message.
7. **exp_003** still imports `ModifiedCosine` directly. This was known and is listed in ENV.md.

Every notebook failure logged so far falls into one of three groups:
- **Wrong platform guess:** exp_006 v3, exp_006 v6, exp_009.
- **Kaggle path guessed instead of found:** exp_006 v2, v4 and v5.
- **Library API that changed or was never tested:** exp_003 (matchms rename) and exp_007 (`python -m kaggle`).

## The rule (would become rules.md §1.3a; §1.3's detection bullets would be replaced)

**§1.3a Runtime contract — every notebook runs on exactly one platform.**

1. **Declare it.** `CONFIG` has `runs_on='colab'` or `runs_on='kaggle'`, and the header's Runtime plan names the same platform. A notebook never branches on platform. If you need both, write two notebooks.
2. **Verify it with the two unique markers only.** Cell 02 opens with the canonical guard from docs/ENV.md, copied verbatim:
   ```python
   ON_COLAB = os.path.exists('/var/colab/hostname')
   ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))
   assert (ON_COLAB, ON_KAGGLE) == ((True, False) if CONFIG['runs_on'] == 'colab' else (False, True)), ...
   ```
   Never use `/kaggle/input`, `/content`, `/kaggle/working` or `import google.colab` as a platform signal. They exist on both platforms.
3. **`casmi.paths` uses the same two markers**, and cell 02 asserts `paths.ENV == CONFIG['runs_on']`. If an old copy of `paths.py` is on Drive or in the `casmi26-repo` Dataset, the run stops with a clear error instead of quietly writing to the wrong place.
4. **Kaggle paths are found by searching, never written out by hand.** This is already in ENV.md and gets promoted to a rule.
5. **The precheck enforces 1–3.** ERROR if `runs_on` is missing, if the guard is missing, or if any platform condition uses `/kaggle/input` or `google.colab`.
6. **One place to change it.** The guard text lives in docs/ENV.md and the template. Changing it means updating ENV.md, paths.py, the template and the precheck in the same commit. That stops the flip-flop above from happening again.

## What I'd change once you approve (one PR)

- `src/casmi/paths.py`: switch to the two markers. Add a test that fakes each platform.
- `rules.md` §0.4 and §1.3, `docs/ENV.md`, `HANDOFF.md`, notebook-authoring and notebook-precheck SKILL.md: make all of them say the same thing.
- `check_notebook.py` pass 5: rewrite it to check rules 1, 2 and 5. Add tests.
- Template: use the new guard and add `runs_on`.
- `exp_009` → `_v2` with the drop-in cell 02 below (minus the paths override, which won't be needed once paths.py is fixed).
- exp_003, 004, 005, 007, 008: these runs are finished, so I'd leave them alone and just record in ENV.md that they use the old guard. Each gets fixed when it's next re-run. Re-versioning five finished notebooks for a cell nobody is running would add churn and no value.
