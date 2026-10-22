# Class-3 generation: scouting report and costed plan

Author: J · 2026-10-21 · Track owner: the C3 thread (the C2 ranking track — idea_082, idea_080,
idea_077, idea_085 — stays with the analog-channel thread and is not touched here)

Scope: class 3 is **absent from both PubChem and COCONUT** (host, 742274), so no database reaches
it. Reported share 39% (DancingLumberjack, 742088 — unverified by us). Our m3 is exactly 0 and we
have no machinery at all. Nothing here has been run; every number below is either arithmetic over
numbers already in this repo, or a pre-registered bar.

---

## 1. What the metric actually pays, read off `src/casmi/metric.py`

| Property | Consequence for generation |
|---|---|
| Match = exact `InChIKey14` after `RemoveStereochemistry` → tautomer canonicalize | **No partial credit.** A candidate one atom off scores the same as benzene. Fingerprint-space "closeness" is worth nothing at the metric. |
| Stereochemistry is **stripped before** matching | We never have to get stereo right. For natural products this is a large search-space reduction that no experiment here has exploited — a polyol skeleton with 6 stereocentres is one key, not 64. Any enumerator must dedupe on the metric key, not on SMILES. |
| Tautomers are canonicalized away | Enol/keto, lactam/lactim, and ionisation variants collapse. Same point: dedupe on the key. |
| 25 ranked slots, `1/rank` | The slot a candidate occupies is worth as much as the candidate. See §2. |
| >25 guesses raises `ParticipantVisibleError`; unparseable guesses merely burn a rank (verified against the v13 scorer) | A generated block is safe to append; it is **not** safe to interleave without evidence. |

Conversion rate, from the recorded decomposition (`p` = 16/45/39, `m1` = 0.9306 from exp_002 v4,
LB 0.237 from exp_028 path B ⇒ implied **m2 = 0.196**):

> **+0.01 of m3 is worth +0.0039 of leaderboard. m3 = 0.10 is worth +0.039.**

## 2. The binding constraint is slot allocation, not the generator

This is the finding that should drive the plan, and it is pure arithmetic. If a generated list is
appended to the **tail** of the existing 25 — the only placement that costs nothing — its ceiling is
set by the slot, not by how good the generator is:

| Placement | m3 per unit of generation recall (flat ordering) | with perfect ordering (answer always at generator-rank 1) |
|---|---|---|
| slots 4–25 | 0.090 | 0.250 |
| slots 8–25 | 0.068 | 0.125 |
| slots 11–25 | 0.059 | 0.091 |
| slots 16–25 | 0.050 | 0.063 |
| slots 21–25 | 0.044 | 0.048 |

So a generator with **40% recall** confined to slots 11–25 with flat ordering yields m3 = 0.024, i.e.
**+0.009 leaderboard.** Even perfect recall in slots 11–25 cannot reach m3 = 0.10.

**The ordering assumption is now measured (exp_037, merged in #99).** §2's two columns were bounds
because nothing had printed where our hits actually land. exp_037 did, on the same 900 honest
queries: **rank 1 carries 64.8% of the score, ranks 1–2 carry 85.2%, and the whole 11–25 tail carries
1.9%** (hit rate 0.2189, mean rank of a hit 5.12). Read with `sub-1021-1`'s −0.001, that is two
independent measurements of the same quantity, and the project has retired tail-filling as a class of
idea (`idea_100`). **For this track the consequence is sharp: a generated candidate that does not land
in the top 3 buys nothing.** Stage 2's gate is therefore top-3 reach, not 25-slot coverage.

**Confirmed on the hidden test, 2026-10-21.** `sub-1021-1` changed **only slots 21–25** and moved
the leaderboard 0.237 → 0.236, so the entire tail is worth about **±0.002** and the sign of that one
was negative. The board resolves it finely enough to see (one molecule moving from rank 21 to 22 is
0.0022), so this is a measurement, not noise swamping a real effect. The table above predicted slots
21–25 at m3 ≤ 0.044 per unit recall; the leaderboard now says the same thing directly. **§2 is no
longer only arithmetic — tail placement is measured to be nearly worthless on the real test set.**

**Reconciling with PR #88, which reached the tail from the other side.** That thread's reading is
"all 25 slots are provably wrong today for a class-3 molecule, so giving its tail to generated
candidates costs ~0 — a far lower bar than exp_019 and exp_020 were judged against." The cost claim is
right and worth keeping. The inference about the bar is not: cost ~0 and **value ≤ 0.059 per unit
recall** are both true at once, so shipping a generator into the tail is safe and nearly worthless.
The table above is what bounds it.

**Consequence: the +0.039 J is aiming at is unreachable from the tail. Generated candidates have to
take lead slots on the molecules we believe are class 3, which means a class-3 detector is a
prerequisite, not a refinement.** That is also the direct answer to "focus on the scoring method":
the scoring problem has two halves, and the half nobody here has built is *which molecules to score
with the generator at all*.

### 2b. What the detector has to be worth

Giving a molecule's top-3 slots to the generator destroys its retrieval score. The average
retrieval RR of a **non**-class-3 molecule is `(0.16×0.9306 + 0.45×0.196)/0.61` = **0.389**. So with
router precision π and generator top-3 MRR `g3` on true class-3 molecules, the handover pays when
`π·g3 > (1−π)·0.389`:

| g3 (generator MRR@3 on true C3) | required router precision π | lift needed over the 0.39 base rate |
|---|---|---|
| 0.10 | 0.795 | 2.04× |
| 0.15 | 0.721 | 1.85× |
| 0.20 | 0.660 | 1.69× |
| 0.30 | 0.564 | 1.45× |
| 0.50 | 0.437 | 1.12× |

Net leaderboard, flagging a fraction `f` of all molecules:

| f | π = 0.6 | π = 0.7 | π = 0.8 |
|---|---|---|---|
| 0.10 | +0.003 | +0.009 | +0.016 |
| 0.20 | +0.005 | +0.019 | +0.033 |
| 0.39 | +0.010 | +0.036 | +0.063 |

(at g3 = 0.30; halve g3 to 0.20 and every cell drops by roughly the amount shown for one step of π.)

**What exp_037 also says in this track's favour.** Its verdict is `binding: reach` — the reach wall is
**0.7811** of the RR budget, against 0.1074 that re-ranking can reach. 78% of the score sits on
molecules no re-ordering can touch. For class 2 that is an argument about pools; for class 3,
generation is the *only* reach instrument there is, because no database holds the answer by
definition. The headline constraint in this project is the one thing this track addresses.

**Two pre-registered gates fall out of this, and they are the whole plan:**
- **Router gate: precision ≥ 0.70 on the flagged set at recall ≥ 0.30**, against the 0.39 base rate.
- **Generator gate: g3 ≥ 0.20**, MRR@3 on molecules that are genuinely absent from the pool.

Below either, class-3 work cannot beat the 0.237 we already have, whatever is built.

## 3. Why exp_019 and exp_020 failed — specifically, because a third attempt must not repeat them

**exp_020 (one-edit graph proposals, 8/100 C3 before ranking) did not measure the mechanism; it
measured a broken enumerator.** The audit reproduced it on a 31-atom analog with RDKit 2026.03.3:
at `max_raw=256` the enumerator returned 264 atom-edit candidates and **zero** mass-compatible
proposals, where complete enumeration returned 314 candidates and **28** mass-compatible ones. Early
stopping fires *before* the bond-edit loop and *before* mass filtering, so the cap starved exactly
the edits that can hit a target mass. Median proposals per query was 0. **8/100 is a floor on a
defect, not an estimate of one-step reach.** `exp_020_analog-graph-edits_v2.ipynb` carries the repair
and has never been run, so the cheapest evidence in this whole plan is already written.

**exp_019 (fingerprint→SMILES decoder, empty for 300/300) failed at the decoder, not the
conditioning.** Oracle proposal recall was 0.02 *with ground-truth fingerprints* — the decoder could
not reconstruct a molecule from its own true fingerprint — and it saw ~30k structures at tier Better.
That is a capacity/grammar failure. It says a learned decoder is the expensive, uncertain path and
should not be first.

## 4. Approaches we have not explored at all

New idea IDs reserved in `ideas.md` as **093–097**. The metric-scouting thread opened PR #88 at the
same time and took 087–090, so this plan's router is **their idea_090**, which both threads reached
independently; the slot arithmetic in §2b is the bar it has to hit and is recorded against their row.
Their `idea_087` (fingerprint the tautomer-canonical structure, not the stored SMILES) is a
prerequisite for stage 2 here, not an independent cleanup: a generator has no reason to emit the
tautomer the ranker learned, so the mismatch hits a generated candidate at least as hard as a pool
one. Their `idea_089` (fill the tail for scaffold diversity) applies to whatever stage 2 produces.

- **idea_098 — virtual library + the ranker we already own.** The reframing, and the reason this
  track may be much cheaper than it looks: `casmi26-ranker-b` already scores (spectrum, structure)
  pairs and reaches honest MRR-given-reach 0.398 (exp_031 v3). A generated structure is just a
  structure. So **class 3 decomposes into reach × ranking exactly as class 2 does, and we already own
  the ranking half.** Build the generated candidates *offline* into a mass-indexed virtual pool and
  the existing fusion machinery ranks them with no new model. Risk, and it is measurable with the
  cell exp_031 already has: the ranker scores external candidates −0.508 sd below train ones in the
  same window, so a *generated* candidate may be discounted harder still.
- **Two free diagnostics now sit in front of this plan (PR #94's idea_091 and idea_092), and both
  should run before stage 1 is interpreted.** `idea_091` prints the rank histogram of our hits, which
  **replaces §2's flat-vs-perfect ordering bounds with the measured distribution** — the single
  cheapest way to tighten every number in this document, and it needs no compute because exp_031 v3
  and exp_032 v2 already saved per-molecule reciprocal ranks. `idea_092` (cross-spectrum agreement) is
  the confidence signal the router is missing: exp_028's gate routed 400/400 molecules identically, so
  the project has no working confidence signal at all, and a router built without one is unlikely to
  clear the π ≥ 0.70 gate. **Stage 1 should consume both rather than rediscover them.**
- **idea_090 — the class-3 router**, §2b. Tabular model over features every notebook already
  computes: Layer A top similarity, ranker top score and top-1-minus-top-5 gap, ±ppm window density,
  fraction of peaks a pool candidate explains. Trained and evaluated on the honest-pool CV, where
  "absent from the pool" is ground truth (`casmi.pool_cv.assert_honest` already enforces the
  invariant). **It has standalone value before any generator exists:** exp_028's three order probes
  spanned 0.019–0.022 of leaderboard (0.237 / 0.218 / 0.215) on a *global* order, so a per-molecule
  Layer-A-first vs ranker-first choice is a cheap LB probe that validates the router against the
  hidden test with no generation at all.
- **idea_094 — peak → substructure labelling, then formula-constrained reassembly.** Learn which
  substructure each fragment subformula implies (supervised, 2.5M train spectra with known
  structures — competition data only), then assemble the labelled substructures into a whole molecule
  satisfying the precursor formula. A different generation paradigm from both a decoder and an edit
  enumerator, and spectrum-driven, so unlike idea_069 it can reach a skeleton no pool neighbour has.
- **idea_095 — a forward model as a *search objective*, not a reranker.** idea_072 proposes
  simulating generated candidates to rerank them. The unexplored version is to make the simulator the
  objective and run discrete search (annealing / genetic operators on the molecular graph) against the
  observed spectrum under a fixed formula. This is the bold option. It is also the only one that pays
  even if class 3 fails, because the same simulator reranks class-2 slates.
- **idea_096 — transductive use of the test set.** The test is ~400 natural-product molecules,
  probably from a handful of organisms, so **test molecules are biosynthetic relatives of each
  other.** If two test molecules differ by exactly 162.0528 Da (hexose) or 14.0157 (CH2), each is a
  structural hypothesis for the other, and a class-1 or class-2 molecule we solve becomes a seed for
  a class-3 neighbour. Uses only the test *input*, no labels, costs nothing, and nothing in the
  ledger does it.
- **Stereo/tautomer collapse** (§1) is not a separate idea but a correction to apply everywhere: any
  enumerator must dedupe on the metric key, and exp_020-style enumerators that spend their cap on
  stereoisomers are wasting it.

Already in the ledger and still live: idea_069 (biosynthetic-neighbourhood generation at scale with a
mass index — the correct version of exp_020), idea_070 (localise the mass shift from the spectrum,
which turns "which analog" into "which position"), idea_071 (retrain the decoder on COCONUT
structures), idea_072 (forward-model reranking), idea_011 / idea_030 (DiffMS, test-time LM — both
blocked on weight provenance and both expensive).

## 5. Costed plan

| Stage | What | Hardware / cost | Elapsed | Gate (pre-registered) | Kill criterion |
|---|---|---|---|---|---|
| **0** | **Run `exp_020_v2` as written** (built, unrun, carries the enumerator repair — honest one-step reach under complete enumeration), **and audit exp_019's target preparation** (idea_097): if its decoder was trained or scored against stereo-bearing or arbitrary-tautomer SMILES, part of the 0.02 oracle recall is metric misalignment rather than capacity, and that must be known before anyone writes off a decoder. | Colab CPU High-RAM, ~30 min + a grep | 1 day | C3 proposal recall **≥ 0.15** at a tractable slate | <0.05 ⇒ edit-based enumeration is dead; skip to stage 3 |
| **1** | **exp_038, the pool-failure router** (idea_090) — **BUILT 2026-10-22, label decided by J (§5b option 1).** `src/casmi/router.py` + `notebooks/exp_038_pool-failure-router.ipynb`: logistic router on deployable query features, trained to predict pool failure (answer absent from the full train + COCONUT pool), with `enveda-180` supplying the pool-absent chemistry. Primary arm is a **library holdout** (train on some libraries, evaluate on others) so the number is cross-library transfer, not random CV; a leave-one-library-out table and a within-library permutation null sit under it. Refuses a holdout-restricted pool, and drops any feature constant on the instrument-matched libraries, so exp_041's two failure modes cannot recur. | Colab CPU, ~15 min | 1 day | **π ≥ 0.70 at recall ≥ 0.30**, lift ≥ 1.8, beating the permutation null, on a held-out library | precision interval entirely under 0.70 ⇒ lead slots cannot be handed over, the track caps at the 1.9% tail, and the effort belongs on the C2 pool |
| **2** | **exp_039, virtual pool + existing ranker** (idea_098 + idea_069 at scale). One-step transformations over train ∪ COCONUT scaffolds, mass-indexed at ±5 ppm, deduped on the metric key; scored with `casmi26-ranker-b` unchanged. Honest holdout: structures removed from train pool *and* COCONUT. Also reports the generated-vs-train standardised score gap, and requires PR #88's idea_087 fingerprint fix first. | Colab CPU High-RAM for the index (1–3 h), T4 for scoring | 1 week | **g3 ≥ 0.20** MRR@3 on genuinely-absent structures | g3 < 0.10 ⇒ the ranker cannot score generated candidates; a new scorer is required, go to stage 3 |
| **3** | **exp_040, competition-only forward model** (idea_095), trained on 2.5M train spectra, used first as a reranker over stage 2's candidates and then as a search objective. Only if stage 2 misses on *scoring* rather than on *reach*. | A100, ~2–3 weeks of build + runs | 3 weeks | beats the ranker by ≥ 0.03 g3 on the same candidates | — |
| **4** | Deploy: `exp_028` v4 with a router-gated generated channel. Needs stage 1 **and** stage 2 passed. | Kaggle offline | 3 days | LB > 0.237 | — |

### 5b. What exp_037 and exp_041 do to stage 1 — the label problem

exp_037 found the **novelty cut is flat**: C1/C2/C3 `from_reach` 0.767 / 0.790 / 0.787. The **library
cut is not**: hit rate runs `pluskal_ms2` 0.141 against `mona` 0.571, `riken`/`massbank` 0.532,
`msdial` 0.519, `gnps` 0.303 — five-fold, on one pool and one ranker. Read literally that is close to
fatal for this plan, because a router that cannot separate novelty cannot hand over lead slots, and
without lead slots the track is capped at the 1.9% tail.

**Corrected 2026-10-22 by exp_041 (#101), including a correction to the fix this plan shipped in
#100.** My reading below — that the exp_004 strata are strata of *train* structures — reached the
right conclusion by the weaker route. exp_041's audit gives the decisive mechanism: **the word
`novelty` does not appear in `pool_cv.py` or `analog_pool.py` at all.** `restrict_pool` and
`honest_frame` remove **every** held-out structure identically, whatever its exp_004 label, so the
label has no operational effect on the pool, the window or the scoring. exp_037's flat cut was
therefore "close to a tautology rather than a result", and the residual +0.061 gap is a sampling
difference between three arbitrary subsets of fold 4. exp_041 is explicit for this track: *"Do not
size a router on it."* It also confirms `confounded` is **false**, so the hazard §5b was built around
did not materialise — that specific worry is retired.

**And the fix in #100 does not survive the same audit.** #100 relabelled stage 1 onto the honest-pool
construction. But the honest pool makes a held-out structure unreachable *by uniform deletion* — the
very property exp_041 shows carries no novelty signal. Swapping exp_004 labels for honest-pool labels
swaps one novelty-blind label for another. **Stage 1 as currently written cannot be validated.**

**The original reading, kept because it is still true and still the weaker of the two:** The exp_004 novelty strata are strata of *train* structures, which COCONUT holds, so a
"C3" row there is scaffold-novel **retrieval**, not de novo reach. **The CV contains no genuinely
absent molecule at all.** So the flat novelty cut does not show that true class 3 is undetectable; it
shows that the label this plan was going to train a router on **is not the thing the router needs to
detect**. Two consequences, and the second is the load-bearing one:

1. **Stage 1 cannot be validated on the exp_004 strata.** It has to take its labels from the
   honest-pool construction — structures removed from train *and* COCONUT, with
   `pool_cv.assert_honest` enforcing it — which is the construction stage 2 already uses. This is a
   redesign of stage 1, not a tuning change, and it is the single most important thing exp_037 changed
   here.
2. **The confounding hazard is real and now has an instrument.** Even on honest labels, a router can
   learn "this spectrum came from a poor library" and pass CV while failing a hidden test drawn from a
   different mix. exp_041's question 2 is exactly this test and prints `confounded` by name, so stage 1
   waits for it rather than guessing.

#### The label problem, stated plainly

A class-3 router needs a population of molecules that are **genuinely absent from the pool**. We have
three candidates and none is adequate as things stand:

| Candidate label | Why it fails |
|---|---|
| exp_004 novelty strata | Novelty-blind harness: the label has no operational effect (exp_041). Two experiments have now reported a novelty cut that could not have shown anything. |
| Honest-pool holdout (#100's fix) | Unreachable by *uniform deletion*, applied identically regardless of label — novelty-blind in the same way. |
| `enveda-180` | Genuinely unreachable **by nature** rather than by our deletion, so the only real candidate. **Not a small one:** COCONUT holds 50 of its 182,939 structures (exp_005 v2), so ~182,889 are naturally pool-absent, on the **same instrument as the test**. The 0/15 in exp_041 is how many reached its query sample, not the population. Its real limitation is chemical: it is **drug-like** and almost certainly PubChem-present, so it differs from true class 3 in chemistry and in PubChem status. |

#### The reframe that makes one option work

The router does not need to predict the competition's *class 3*. It needs to predict **whether our
deployment pool will fail on this molecule** — and our pool is train ∪ COCONUT, with no PubChem in it.
Pool failure, not official class, is the operational quantity, and it is the one a lead-slot decision
actually turns on. That distinction matters because `enveda-180` exhibits pool failure **naturally, at
scale, on the test's own instrument**, which no deletion-based harness can.

So the three ways forward, now in the order I would take them:

1. **Use `enveda-180` as the pool-failure label**, with per-library validation and the chemistry
   caveat recorded. ~182,889 naturally pool-absent structures, instrument-matched, no new harness.
   Its weakness is nameable and testable rather than hidden: train on drug-like pool failure, deploy
   on NP-like pool failure. **Recommended.**
2. **Build a harness where the exp_004 label does something** — exp_041's own recommendation. Worth
   stating its ceiling honestly: a harness built by deleting structures we hold can only ever
   *simulate* absence, and the thing we need to detect is absence by nature. It buys a cleaner
   number on a less relevant quantity, and costs more than the 1 h stage 1 was priced at.
3. **Drop the lead-slot handover**, accept the 1.9% tail cap, and redirect the track's effort to the
   C2 pool work that exp_041's POOL verdict favours.

Option 1 is a recommendation, not a decision taken: it changes what stage 1 measures, so it is J's.

**Decided 2026-10-22: J chose option 1.** Stage 1 is built as `exp_038` on the pool-failure label,
with the drug-like/NP-like domain shift recorded as a caveat the run cannot close, not as a hidden
risk. `src/casmi/router.py` makes the two exp_041 failure modes impossible to repeat by construction:
`pool_failure_labels` refuses any pool small enough to have been holdout-restricted (so absence is
always natural, never deletion-made), and `deployable_features` drops any feature without spread on
the instrument-matched libraries (so a CV-only signal like `timstof_share` cannot reach the fit). The
primary arm is `library_holdout`, and the gate is PASS only if the precision interval's whole lower
bound clears 0.70 at recall ≥ 0.30 with lift ≥ 1.8, beating a within-library permutation null; KILL
if the interval is entirely under 0.70. The honest limit, stated so the result is read right: our
pool-failure positives are drug-like (`enveda-180`) and `enveda-np-examples` is 0.983 covered, so
there is no held NP-like pool-failure set to evaluate on — a PASS is cross-library transfer among the
libraries we have, and whether it survives to NP-like test chemistry is an LB question, not a CV one.

#### One thing that moved the track's way

exp_041's verdict is **POOL**: coverage spans **4.61×** across libraries (`pluskal_ms2` 0.176 to
`mona` 0.810) while ranking-given-reach spans only **1.32×** (0.667 to 0.879). That names the cause of
exp_037's 0.781 reach wall — it is a reach problem, not a ranking one — and reach for class 3 is what
generation is for. exp_041 also notes that **every reach bar in this project is pessimistic**, because
the NP-like libraries are the well-covered ones and our query mixes are dominated by the poorly
covered ones. Stage 2's `g3 ≥ 0.20` would therefore be measured against a harness that understates
test reach, in the same direction as exp_030's 0.19 forecast against a 0.237 board.

Stated plainly: **exp_037 did not weaken the case for generation — it strengthened it (`binding:
reach`, wall 0.7811) while invalidating the label stage 1 was going to use.** The gate is unchanged;
what changed is what the gate is measured against.

**Experiment IDs, corrected 2026-10-21.** This plan first named its stages exp_035/036/037; all three
were already taken by other threads (exp_035 = Layer B window sweep, idea_077, PR #92; exp_036 =
source prior at inference, idea_085, PR #93; exp_037 = rank histogram, idea_091, merged on main). The
stages here are **exp_038, exp_039, exp_040**. Same lesson as the ledger IDs: with several threads
working one repo, an ID is free only when `origin/main` *and* the open PRs both say so, checked
immediately before the push.

Parked unless something above fails and time allows: idea_094 (peak→substructure, ~2 weeks, high
variance), idea_096 (transductive seeds, ~2 days, bolt-on to stage 2's seed set), idea_071 (decoder
retrain — exp_019's oracle recall of 0.02 says fix the decoder before scaling its data).

Against the 8 weeks to 14 December: stages 0–2 land inside three weeks, leaving one submission-bearing
deployment and slack. Stage 3 fits only if stage 2 fails for the specific reason stage 3 addresses.

## 6. Recommendation

**Run stage 0 and stage 1 first, and do not write a generator until stage 1 reports.** Reasons:

1. §2 is arithmetic, not opinion: without a router, *any* generator is capped near +0.009, which is
   less than the C2 track's cheapest open item. A generator built before the router could be
   excellent and still worth nothing.
2. Stage 1 is the cheapest decisive measurement in the plan (CPU hours, features we already compute)
   and it has a leaderboard probe that costs one slot and needs no generation.
3. Stage 0 costs half a day and retires the "exp_020 says generation gets 8%" number, which is a
   floor on a defect the audit reproduced, not a measurement.
4. Stage 2 reuses trained weights instead of training anything, so the expensive part of the track is
   deferred until two cheap gates have passed.

What would make me change this: if stage 1 returns π well above 0.80, the handover pays at
`g3` as low as 0.10 and it becomes worth running stage 2 and stage 3 in parallel rather than in
sequence.

**Not recommended now:** a graph-diffusion or SMILES-LM generator (idea_011 / idea_030) as the first
move. Both are weeks of work for an unmeasured gate, both sit behind weight-provenance questions, and
exp_019 says our own decoder could not invert a *ground-truth* fingerprint, so capacity is the
unproven part and more data is not obviously the fix.

## 7. What is assumed, and what would break this

- The 16/45/39 shares are a forum figure we have never verified. Every number in §1 and §2 scales
  with `p3`; the *ordering* of the plan does not, because the router-before-generator argument holds
  for any `p3 > 0`.
- `m2 = 0.196` is implied from the LB under those shares, not measured.
- §2's tail table assumes flat or perfectly front-loaded ordering as two bounds; a real generator
  sits between them. **Superseded: exp_037 measured it** — rank 1 64.8%, ranks 1–2 85.2%, ranks 11–25 1.9%, so the
  table's two columns are no longer the operative bound and the top-3 reading in §2 is. The tail's *total* value no longer rests on the
  assumption at all: `sub-1021-1` measured it at ±0.002 on the hidden test.
- The honest-holdout construction for class 3 (remove a structure from train *and* COCONUT) is a
  *proxy*: a real class-3 molecule is absent from both because nobody has ever isolated it, whereas
  ours is absent because we deleted it. It is the best proxy available and it is the same construction
  exp_029/031/032 already use, but it probably flatters reach.
