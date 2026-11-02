# exp_047 v2 — The formula filter priced by its own oracle (idea_114)

**Printed verdict: ceiling INCONCLUSIVE (+0.0173 [0.0132, 0.0213] against a 0.02 bar, averaged over
all 2,447 queries). Read on the molecules whose answer is reachable, which is what the test's own
chemistry looks like, the ceiling is +0.074 — about 3.7x the bar. The deployable arm scored nothing
because its input does not exist, and that number must not be read as a result.**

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

## What the ceiling says — read given reach (corrected 2026-11-02, before merge)
The first draft of this file read +0.0173 as "small" and recommended closing idea_114. **That was
wrong**, and the error is mechanical. `paired_gain` averages over all 2,447 queries, but a query whose
answer is not in its mass window scores 0 under every arm (`evaluate` gives reciprocal rank 0 when the
key is absent), so those queries contribute exactly 0 to the paired difference and only dilute it.
`lost_answer` for the empty predicted arm counts every mass-reachable query, so **573** of 2,447 had
the answer in the window. Conditioned on those:

| arm | MRR given reach |
|---|---|
| mass | 0.0997 x 2447/573 = **0.426** |
| oracle | 0.1170 x 2447/573 = **0.500** |
| gain | **+0.074**, CI approx. [0.057, 0.091] (the printed interval rescaled) |

The mass figure reproduces exp_048 v2's independently measured base ranking given reach, **0.4256**,
which is the check that the rescaling is right rather than double-counting. On the test's own
chemistry COCONUT holds 236/240 of `enveda-np-examples` (exp_042), so the class-2 test population is
close to fully reachable and the given-reach number is the one that transfers. **+0.074 is ~3.7x
the 0.02 bar.** The same arithmetic means a +0.02 bar applied to this CV mix (~23-27% reachable)
demands roughly +0.075-0.085 of ranking given reach from *any* ranking lever, which is why the
ideation thread flags the bar as too harsh for ranking levers generally.

What the oracle does to the window: median **70 → 11** pool rows (shrink 0.2532), the answer lost in
**1 of 2,447**. So wrong-formula candidates cost the scorer about 0.07 of ranking given reach. They
are not the whole loss — 0.50 → 1.0 remains with a perfect formula, and that is same-formula isomers —
but they are a real lever, not noise.

Caveats that hold: this is an **oracle ceiling**, and a real predictor recovers only a fraction of it,
set by its top-k formula recall. The 573 reachable molecules come from the CV libraries, not from
`enveda-np-examples`, so ranking given reach on the test's chemistry may differ.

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
The pre-registered reading was *"if the ceiling is small then exp_018 does not need re-running at
all"*. Read given reach, **the ceiling is not small**, so that condition is not met: the formula
lever is worth a predictor, and **exp_018 v2 (repaired, unrun) is the run that prices the deployable
arm.** `formula_window.py` bounds the predicted arm above by the oracle, so a predictor's value is
somewhere under +0.074 given reach, set by how often its top-5 contains the true formula.

**idea_114 stays OPEN.** The printed `verdict_ceiling` stays INCONCLUSIVE — that is what the code
returned on the mix and it is not edited — but the recommendation is reversed from the first draft:
do not close it; run exp_018 v2 and re-run this notebook's predicted arm against its report.

Assumptions that stay CONFIG inputs rather than findings: `candidate_ppm` 20, `formula_top_k` 5,
`gain_bar` 0.02, fold 4 held out, one pool, one scorer, one query mix. These are filter values,
not hidden-test estimates — the `scope` string in `metrics.json` says the same.
