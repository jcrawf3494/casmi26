# testingsizepop.md — how much of our labelled data the CV actually tests on

- **Date:** 2026-10-21 · **Author:** J
- **Scope:** what the 900-molecule honest-CV query set is drawn from, what is excluded and why,
  which of those exclusions are defensible, and what using more would cost and buy.
- **Status:** an account of the current harness plus a recommendation. **Nothing has been run and
  nothing has been changed.** Every existing bar in `PROJECT_STATE.md` stands exactly as recorded.
- **Everything below is traced to code or to a printed run output**, with the source named. Where a
  number is a projection rather than a measurement it says so.

---

## 1. What we hold

From exp_031 v3's cell 03, printed in the executed run:

- **274,186 labelled structures** (canonical metric keys; exp_004 v3 canonicalized 275,810 raw
  structures into 274,186 keys, with 1,539 keys covering more than one raw `inchikey14`).
- **2,505,977 spectra.**
- **11 source libraries** in `ingest_lib`.

The candidate pool the honest CV searches is **654,295 structures**: 219,349 train (folds 0–3) plus
**434,946** from COCONUT. COCONUT itself is 454,845 metric keys in the 150–1,200 Da slice
(exp_005 v2).

## 2. How 274,186 becomes 900

Straight out of cell 05 of `exp_031_ranker-source-bias_v4.ipynb` and
`exp_032_analog-union-pool_v3.ipynb` — the same cell, byte for byte, in both:

| step | molecules left | mechanism | is it a real reason? |
| --- | --- | --- | --- |
| all labelled structures | 274,186 | | |
| fold 4 only | 54,837 | `TRAIN.fold == CONFIG['heldout_fold']` | **Yes** — folds 0–3 trained the ranker |
| report half | 27,418 | `HELD[1::2]` after a seeded shuffle | **Yes** — the other half picked exp_027's checkpoint |
| drop enveda-180-only | 9,383 | `exclude_libraries: ['enveda-180']` | **Yes, deliberate** — enveda-180 is drug-like, the test is NP-like |
| cap 300 per class | **900** | `select_per_class: 300` | **No** — runtime only |

The three counts 27,418 / 9,383 / 900 are printed by both runs, so the funnel is not inferred.

**So we score 900 of 274,186 labelled molecules (0.33%), and 900 of the 9,383 that are already
eligible (9.6%).** The training side is not the problem: 219,349 molecules go into the ranker. The
loss is entirely on the measurement side.

**`select_per_class` is a cap, not a design.** `ranker_prod.selection_queries` takes
`min(len(class), select_per_class)` per exp_004 novelty stratum; `CONFIG['best_overrides']` already
sets it to `10**9` at `tier='Best'`, which takes everything. Nothing scientific excludes the other
8,483 molecules.

## 3. Two ways the query mix is unrepresentative

### 3a. The library skew (known — idea_082)

The 900 are **467 `pluskal_ms2`, 433 `gnps`, and 5 `enveda-np-examples`** (the per-library counts
sum past 900 because a structure usually sits in several libraries). `enveda-np-examples` is the
only library matching both the test's instrument and its chemistry, and it contributes five
molecules. This has already cost us a forecast: exp_030 predicted 0.19 and the board gave 0.237.

### 3b. The stratum distortion (not previously written down)

`select_per_class: 300` forces a **33/33/33** novelty split onto a population that exp_004 built as
**75/15/10** (`c2_fraction: 0.15`, `c3_fraction: 0.10`; the run printed C3 at 27,423 structures =
10.0%). So in every bar set on the 900:

- C3 is **oversampled ~3.3×**
- C2 is **oversampled ~2.2×**
- C1 is **under-represented ~2.25×**

And the stratum being oversampled is not even the stratum it is named after. exp_004's own
`results.md` records that **13,874 keys (5%) are acyclic and therefore never C3-eligible**, because
the C3 holdout works on Murcko-scaffold components. So the C3 third of every query set is drawn from
ring-containing structures only. That compounds the distortion rather than offsetting it.
(Confirmed from exp_004's results.md by the Analog channel thread.)

And the label buys nothing in return. In the honest-pool harness, `analog_pool.honest_frame` (and
`pool_cv.restrict_pool`) remove **every** held-out structure from the train side **regardless of its
novelty class** — the word `novelty` does not appear in `pool_cv.py` or `analog_pool.py` at all
(verified independently by the Analog channel thread). A C1 query and a C3 query are treated
identically: both are reachable only if COCONUT holds them.

**Consequence: exp_037's flat novelty cut (reach walls 0.767 / 0.790 / 0.787) is close to a
tautology, not a finding.** There is no mechanism in that harness for the strata to differ. We are
paying a distorted sample for a label that cannot pay us back.

## 4. What exp_041 settled, and why it points at coverage

exp_041 ran on 2026-10-21 (Analog channel thread, PR #101). On the seven libraries above the
30-molecule floor:

- **coverage spans 4.61×** — `pluskal_ms2` 0.176 to `mona` 0.810
- **ranking-given-reach spans only 1.32×** — 0.667 to 0.879
- on the log scale, where the two factors multiply: **1.528 against 0.276**

So exp_037's five-fold hit-rate spread across libraries is **COCONUT's coverage, not spectrum
quality**. Once reachable, `pluskal_ms2` actually ranks *better* (0.805) than `mona` (0.706).
idea_099 (query-side spectrum triage) is closed REJECTED.

Reachability per library on the honest pool, which reads directly as COCONUT coverage:

| library | reachable |
| --- | --- |
| enveda-np-examples | 5/5 |
| mona | 0.810 |
| msdial | 0.779 |
| riken | 0.760 |
| massbank | 0.675 |
| spectraverse | 0.375 |
| gnps | 0.370 |
| pluskal_ms2 | 0.176 |
| enveda-180 | 0/15 |

Read alongside exp_037: the reach wall is **0.781** of the whole budget, re-rankable headroom is
0.107, and ranks 1–2 carry 85% of the score. **Reach is the term that matters, and reach is now
known to be a pool property.**

## 5. Why coverage can be measured on everything, with no model

Under the exp_029/031/032 construction the deployment pool is *train minus the held-out fold, plus
the external source exactly as it is*, and holding a fold out removes exactly those structures' own
keys. So:

> a held-out structure is reachable **if and only if COCONUT holds its key**

exp_031 printed precisely that: "252 are reachable and 252 are reachable only through COCONUT."
Reach is therefore a **set membership over 274,186 structures**, independent of which fold was held
out, needing no spectra, no ranker and no mass window.

**The dominant term in the score can be measured at 300× the sample size of every bar we have set on
it, in minutes of CPU.** It also reaches all ~250 `enveda-np-examples` molecules instead of 5, and
it can report `enveda-180` at full n instead of 15.

## 6. Recommendation — three steps, cheapest first

### Step 1 — reweight what we already have. Free.

`pool_cv.library_mrr` takes a weights map and re-reads the saved per-molecule reciprocal ranks in
exp_031's `arm_report.parquet` and exp_032's `propagation_report.parquet`. No re-scoring, no new
run: it gives every number we already have a test-chemistry reading, on the same molecules, for all
three channels.

Caveat to carry: any such weighting is a **declared assumption** about the test's library
composition, not a measurement of it. The crude number must stay printed beside it, and where the
weighted number leans on a library under 30 molecules the weight exceeds the evidence under it —
that is the defect, not the result.

### Step 2 — census coverage on all 274,186, per library and per class. Minutes of Colab CPU.

No model, no spectra arrays, nothing new attached: exp_004's key cache plus the COCONUT key set.
It extends exp_041's own verdict rather than repeating it, at full precision, and it answers the
one question nothing has measured — **which chemistry the pool is missing**.

It should include an agreement check: the census must reproduce exp_031's own `in_pool` column on
exp_031's own 900 molecules (coverage 0.280). If it cannot, the identity in §5 is wrong and nothing
else is citable.

### Step 3 — then raise the cap to the whole eligible report half (9,383). Hold until step 2 reports.

- Ranker arm: exp_031 took 12.6 min for 900 → **~2.2 h** for 9,383.
- Propagation: exp_028 measured 1.94 s/molecule → **~5.1 h**, checkpointed and resumable.
- Precision: √(9383/900) = **3.23× tighter intervals**.

That tighter interval has a concrete job waiting for it. **exp_034's oracle ceiling was
+0.0241, CI [0.0169, 0.0320]** — it straddled the +0.020 bar and was called INCONCLUSIVE for no
reason but n. At 9,383 that half-width projects to roughly ±0.005, which decides it.

## 7. Do not rebuild the mix by resampling

Raising `select_per_class` keeps the current 900 **inside** the new set, molecule for molecule, so
nothing already measured is invalidated and every head-to-head stays comparable. Turning on
`library_floor` (idea_082) does *not* have that property — it changes the rng draw sequence, so
exp_031 v3 and exp_032 v2 would have to be re-run just to compare against the new numbers.

**Fix the mix by weighting at read time, not by re-drawing.**

There is a sharper reason not to reach for `library_floor` here, and it settles the question rather
than trading off against it: **the floor is only an instrument while the cap binds.**
`selection_queries` reallocates the class budget across the headline libraries only when a class has
more keys than the budget; once `select_per_class` exceeds the class size, the floor path takes
every key, exactly as the plain path does. So if we lift the cap, `library_floor` becomes a **no-op
on the chosen set** — it cannot add a molecule that lifting the cap has not already taken. It would
still consume the rng differently, so it is not free to leave switched on.

The floor is therefore the right instrument in exactly one situation: a scored run that is *not*
meant to be comparable with exp_031 v3 or exp_032 v2 and that keeps a binding budget on purpose, for
instance to hold a run short while still forcing the thin libraries in. It is not the instrument for
the mix problem we actually have.

And be honest about the limit: **no re-sampling of fold 4 fixes `enveda-np-examples`.** The report
half holds roughly 25 of them, full stop. Only rotating the report fold accumulates that library,
and a *scored* bar on a rotated fold needs a ranker per fold — a different and much more expensive
decision. Step 2 is the exception, because reach needs no ranker and sees all ~250 at once.

## 8. One asset we are currently throwing away

The ~18,000 `enveda-180`-only molecules dropped from each fold's report half (~180,000 across the
whole population) are correctly excluded from a test-chemistry bar: enveda-180 is drug-like, and
exp_005 v2 measured COCONUT's coverage of it at **0.0003**.

But that figure is exactly what makes them valuable. Against a COCONUT-only pool they are molecules
whose answer is absent **by nature rather than by our deletion** — which is precisely the objection
`PROJECT_STATE.md` records against our own class-3 holdout ("ours is absent by deletion and a real
class-3 molecule is absent because nobody has isolated it"). exp_041 saw this in miniature:
enveda-180 scored **0/15** reachable.

That is on the order of **180,000 labelled examples of "unreachable"**, and the class-3 router
(idea_090) needs exactly that label, against a base rate it currently has no honest sample of.

**Proposed as a new idea row. No ID reserved here** — idea_101 (the coverage census) and idea_102
(the novelty gap not being believable) were taken while this was being written, and the ledger's
next free ID must be re-read against `origin/main` immediately before any push.

## 9. Summary of what is excluded, in one place

| excluded | how many | why | keep excluding? |
| --- | --- | --- | --- |
| folds 0–3 | 219,349 | trained the ranker | yes — rotating costs a ranker per fold |
| the selection half of fold 4 | 27,418 | picked exp_027's checkpoint | yes |
| enveda-180-only molecules | ~18,000 per fold half | drug-like; test is NP-like | yes for bars — **but mine them for the C3 router (§8)** |
| the rest of the eligible report half | 8,483 | `select_per_class` runtime cap | **no — this is the one to lift** |

## 10. What this document does not claim

- It does not re-score anything or change any query set; every bar in `PROJECT_STATE.md` stands.
- The per-library structure counts in §2 come from printed run outputs; a **full per-library census
  of train has never been written down in this repo**, which is itself part of why the mix question
  took this long to ask precisely.
- The runtime and precision figures in §6 are **projections** off measured rates (12.6 min/900,
  1.94 s/molecule, 1/√n scaling), not measurements of the larger run.
- exp_041's numbers in §4 are relayed from the Analog channel thread's reading of J's executed run
  (PR #101), not independently recomputed here.
- The ~250 and ~18,000 figures for `enveda-np-examples` and `enveda-180` are derived from the
  funnel counts, not read off a library census — step 2 would replace them with measured values.
