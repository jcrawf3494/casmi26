# exp_047 v2 — The formula filter priced by its own oracle (idea_114)

**Ceiling INCONCLUSIVE (+0.0173 [0.0132, 0.0213] against a 0.02 bar). The deployable arm scored
nothing because its input does not exist, and that number must not be read as a result.**

- Author: J · notebook `exp_047_formula-window_v2__20261102-1836.ipynb` · casmi stamp
  `e9a64ada7fe3` · Colab **CPU**, tier Better, **2.6 min** end to end.
- Run artifacts: `ckpts/exp_047/v2/20261102-1834` — a plain timestamp, no digest, no
  `hashing input` lines (§0.9).
- Path B. Eligibility: competition train table (§5 exemption); COCONUT CC0 / CC BY 4.0
  host-cleared 743234, registered; our own exp_027 path-B weights. No NIST, no competitor assets.
- The true `molecular_formula` column is read **only** for the oracle arm's truth and never
  reaches a query feature (cell 05 says so in the code and joins it separately through
  `normalized_smiles`).

## The query draw held
2,447 queries of 2,500 NP-eligible holdout keys (53 dropped for no usable adduct), **621 of them
reachable** in the pool against `decision_min_queries` 300. The arm comparison is paired over all
2,447, since an arm can change a rank without the answer being reachable. v1 shared exp_048 v1's
whole-fold draw and reached 71, under the floor.

Pool 654,295 after honest restriction; coverage of the whole held-out fold in the pool 0.0904,
which is the `enveda-180` effect exp_042 measured and the reason for the NP-eligible draw.

## Numbers as printed

| arm | MRR@25 | paired gain vs mass | 95% CI | verdict |
|---|---|---|---|---|
| mass (today) | 0.0997 | — | — | baseline |
| **oracle** (true formula) | **0.1170** | **+0.0173** | [0.0132, 0.0213] | **INCONCLUSIVE** (ceiling) |
| predicted (top-5 hypotheses) | 0.0000 | −0.0997 | [−0.1102, −0.0891] | REJECTED — **no input, see below** |

Window behaviour, oracle arm: median window **11** pool rows against the mass window's **70**
(shrink 0.2532), 430 queries with an empty window, and the answer lost in **1 of 2,447**
(0.0004). Unusable pool formulas 0.0058.

## What the ceiling says
The filter works exactly as idea_114 predicted and it is still not worth a bar. A *perfect*
formula oracle cuts three quarters of the candidate window away and almost never takes the answer
with it — one molecule in 2,447 — and the score moves **+0.0173**. The pre-registered bar is 0.02,
the point estimate misses it, and the 95% interval cannot clear it (`verdict` in
`formula_window.report` returns SUPPORTED only when the interval's **low** edge beats the bar).

So the wrong-formula part of the mass window is not the pure noise exp_043 v2's isomer result
suggested it might be. Removing all of it buys under two points.

## Why the predicted arm is not a measurement
`CONFIG['formula_report'] = 'exp_018/v2'` and cell 05 printed:

```
!! no single report_formulas.parquet under exp_018/v2 (found 0) — the predicted arm will be EMPTY, not equal to the oracle
```

**exp_018 v2 has never been run** (v1 REJECTED 2026-10-14 at 5/300 enumeration retention; v2
repaired and unrun), so no hypothesis table exists. `fw.hypotheses` returned `{}`, every query got
an empty formula list, all 2,447 windows were empty, `lost_answer` was 573 of 573 reachable, and
the arm scored 0.0. The −0.0997 gain is the cost of having no candidates at all. The notebook was
built to report this as empty rather than silently equal to the oracle, and it did.

## Decision this drives
The run was designed to answer one question before any formula model is trained — PROJECT_STATE's
own words: *"Read the oracle first: it prices the entire formula lever in minutes on CPU without
training anything, and if the ceiling is small then exp_018 does not need re-running at all."*

The ceiling is small. `formula_window.py` guarantees the predicted arm is **bounded above by the
oracle**, and a real predictor is not perfect, so the deployable value of a repaired exp_018 v2
sits strictly under +0.0173 — chasing it is days of work for a lever already priced below the bar.

**idea_114 is left OPEN pending J's call**, because the interval's top edge (0.0213) does touch the
bar and that is J's judgement, not a reviewer's. The recommendation on the record is to close it.

Assumptions that stay CONFIG inputs rather than findings: `candidate_ppm` 20, `formula_top_k` 5,
`gain_bar` 0.02, fold 4 held out, one pool, one scorer, one query mix. These are filter values,
not hidden-test estimates — the `scope` string in `metrics.json` says the same.
