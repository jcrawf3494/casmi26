# exp_047 — What a molecular formula is worth as a candidate filter (idea_114)

Author: J

## v3 — executed 2026-11-07 — ceiling REJECTED, deployable **REJECTED and NEGATIVE**

**Printed verdict: `verdict_ceiling` REJECTED, `verdict_deployable` REJECTED. The oracle ceiling
reproduces v2 almost exactly (+0.0166 raw, **+0.0694 given reach**), but the deployable arm fed
exp_018 v3's real hypotheses is **negative** — −0.0072 raw and **−0.0299 given reach**, with the
whole 95% interval below zero. A hard formula window at 0.83 top-5 recall costs more than the
filter buys. idea_114's deployable form is closed; the ceiling stands as a target for a
*non-filtering* use of the formula.**

- Author: J · notebook `exp_047_formula-window_v3__20261107-1928.ipynb` · code
  `casmi26-code v11 a17707b6bec8` · Colab, tier Better, **4.0 min** end to end, all 8 code cells
  ran in order with no traceback.
- Run artifacts: `ckpts/exp_047/v3/20261107-1924` — plain timestamp, no digest (§0.9).
- Path B. Eligibility: competition train table (§5 exemption); COCONUT CC0 / CC BY 4.0,
  host-cleared 743234, registered; our own exp_027 path-B weights; exp_018 v3's own-trained formula
  scorer. No NIST, no competitor assets.
- Hypothesis input: `formula_report` = `exp_018/v3`, resolved to
  `ckpts/exp_018/v3/20261107-0518/report_formulas.parquet`, **3,988 molecules** — a real table this
  time, which is the one thing v2 did not have.

### The draw and the input both held

3,905 queries of the 3,988 drawn keys (83 dropped for no usable adduct), drawn from the
intersection of the NP-eligible holdout with exp_018's report keys as designed
(`formula_report_keys_only: True`). **936 reachable** against `decision_min_queries` 300, coverage
0.2397 — so unlike v1 (71 reachable) this run can decide, and the reach n is ~1.6× v2's 573.

Pool 654,295 after the honest restriction; coverage of the whole held-out fold in the pool 0.0904;
unusable pool formulas 0.0058. Queries with a truth formula 3,887, with a predicted one 3,905.

**Top-5 formula recall on this query set 0.8302**, against the 0.8235 exp_018 v3 reported on its own
4,000 keys. The hypotheses transferred as advertised; nothing about this result is a broken input.

### Numbers as printed

Raw, paired over all 3,905 queries:

| arm | MRR@25 | paired gain vs mass | 95% CI | verdict |
|---|---|---|---|---|
| mass (today) | 0.1030 | — | — | baseline |
| **oracle** (true formula) | 0.1196 | **+0.0166** | [0.0137, 0.0198] | REJECTED vs 0.02 (ceiling) |
| **predicted** (exp_018 v3 top-5) | 0.0958 | **−0.0072** | [−0.0117, −0.0028] | **REJECTED — negative** |

Given reach (n=936, the units exp_054 established, printed by the run itself this time):

| arm | MRR given reach | paired gain | 95% CI | vs the 0.0203 reach bar |
|---|---|---|---|---|
| mass | 0.4295 | — | — | baseline |
| **oracle** | 0.4989 | **+0.0694** | [0.0568, 0.0821] | clears it ~3.4× — but it is a ceiling |
| **predicted** | 0.3997 | **−0.0299** | [−0.0508, −0.0126] | **fails; whole interval below zero** |

Window behaviour:

| arm | median window | median mass window | shrink | empty windows | answer lost | lost share |
|---|---|---|---|---|---|---|
| oracle | 11 | 72 | 0.2645 | 646 | 1 | 0.0003 |
| predicted | 16 | 72 | 0.3462 | 514 | **152** | **0.0389** |

### Why the deployable arm loses, and why more recall will not save it

Two mechanisms, both visible in the table above.

1. **The answer is thrown away when the formula model is wrong.** Top-5 recall 0.8302 means ~17% of
   queries get a window that *cannot* contain the truth: `lost_answer` 152 (3.9% of all queries),
   against 1 query for oracle. Each of those goes to reciprocal rank 0 from a reach-conditioned base
   of 0.43. That is the dominant term and it is a cliff, not a gradient.
2. **The window it does build is looser.** Median 16 pool rows against oracle's 11 (shrink 0.3462 vs
   0.2645), because a top-5 union of formulas admits candidates from four wrong formulas as well as
   the right one. So the arm collects well under the oracle's gain even on the queries it gets right.

The break-even arithmetic is the part that closes the row. Writing `r` for top-k recall, the filter
is worth zero when the gain it earns on the hits equals the base ranking it destroys on the misses:

```
r x 0.0694  =  (1 - r) x 0.4295     ->     r ~= 0.861
```

So a **hard** formula window needs roughly **86% top-k recall merely to break even**, and about
**92%+** to clear the +0.0203 reach bar — and that is the optimistic version, which credits the
predicted arm with the oracle's tight window. The measured 0.8302 sits below break-even, which is
exactly where the arm landed. **A few points of formula-model improvement cannot fix this**: another
+4 points of recall on exp_018 still leaves a hard filter at or below zero. The defect is the
instrument, not the model feeding it.

For the record, the reach-restricted prediction from (1) and (2) alone — `0.83 x 0.069 −
0.17 x 0.43` ≈ −0.016 — is in the right place and the right sign, with the remaining gap explained
by the looser window. The arm failed for the reason the mechanism says it should, not for an
unexplained reason.

### What stands and what closes

- **The oracle +0.0694 given reach stands**, and is now measured twice on independent draws
  (v2: +0.074 on n=573 rescaled by hand; v3: +0.0694 on n=936 computed in-run). Wrong-formula
  candidates really do cost ~0.07 of ranking given reach. The lever is real.
- **The hard filter is the wrong way to pull it, at any formula accuracy we are near.** idea_114's
  deployable form closes REJECTED. No further revision of this notebook is proposed.
- **What the ceiling now licenses is a non-destructive use of the same signal**, which this run does
  not measure: formula agreement as a ranking feature or rank boost rather than a candidate window
  (no lost-answer tail by construction), or a window gated on formula confidence that falls back to
  the mass window when the model is unsure (`empty_windows` 514 says a sizable abstain population
  already exists). Both are scoring-only and cost minutes. Neither is built; neither is approved.
- **exp_018 v3 is not invalidated.** It cleared its own gate and its export was correct. What this
  run establishes is that formula top-5 accuracy of 0.82–0.83 is **not** the operating point at
  which a hard window pays, which is a fact about the filter, not about the formula model.

### Caveats that hold

One pool, one scorer, one query mix, so these are filter values and not hidden-test estimates. The
oracle arm reads the true `molecular_formula` for its truth only and never as a query feature. The
936 reachable molecules come from the CV libraries, not from `enveda-np-examples`, so ranking given
reach on the test's own chemistry may differ. The run's own `scope` line says the same.

One cosmetic defect, worth a note and no more: the final cell printed
`[final cell done] 4.0 min; verdict INCONCLUSIVE` while `metrics.json` carries
`verdict_ceiling: REJECTED` / `verdict_deployable: REJECTED`. `n72.finish` does not know about the
dual-verdict keys and fell back to its default. The archived metrics are correct; only that one log
line is misleading.

## v2 — executed 2026-11-02 — ceiling INCONCLUSIVE (oracle); predicted arm a NULL INPUT, not a measurement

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

### The query draw held
2,447 queries of 2,500 NP-eligible holdout keys (53 dropped for no usable adduct), **621 of them
reachable** in the pool against `decision_min_queries` 300. The arm comparison is paired over all
2,447, since an arm can change a rank without the answer being reachable. v1 shared exp_048 v1's
whole-fold draw and reached 71, under the floor.

Pool 654,295 after honest restriction; coverage of the whole held-out fold in the pool 0.0904,
which is the `enveda-180` effect exp_042 measured and the reason for the NP-eligible draw.

### Numbers as printed

| arm | MRR@25 | paired gain vs mass | 95% CI | verdict |
|---|---|---|---|---|
| mass (today) | 0.0997 | — | — | baseline |
| **oracle** (true formula) | **0.1170** | **+0.0173** | [0.0132, 0.0213] | **INCONCLUSIVE** (ceiling) |
| predicted (top-5 hypotheses) | 0.0000 | −0.0997 | [−0.1102, −0.0891] | REJECTED — **no input, see below** |

Window behaviour, oracle arm: median window **11** pool rows against the mass window's **70**
(shrink 0.2532), 430 queries with an empty window, and the answer lost in **1 of 2,447**
(0.0004). Unusable pool formulas 0.0058.

### What the ceiling says — read given reach (corrected 2026-11-02, before merge)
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

### Why the predicted arm is not a measurement
`CONFIG['formula_report'] = 'exp_018/v2'` and cell 05 printed:

```
!! no single report_formulas.parquet under exp_018/v2 (found 0) — the predicted arm will be EMPTY, not equal to the oracle
```

**exp_018 v2 has never been run** (v1 REJECTED 2026-10-14 at 5/300 enumeration retention; v2
repaired and unrun), so no hypothesis table exists. `fw.hypotheses` returned `{}`, every query got
an empty formula list, all 2,447 windows were empty, `lost_answer` was 573 of 573 reachable, and
the arm scored 0.0. The −0.0997 gain is the cost of having no candidates at all. The notebook was
built to report this as empty rather than silently equal to the oracle, and it did.

### Decision this drives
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
