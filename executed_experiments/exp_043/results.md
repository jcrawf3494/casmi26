# exp_043 v2 — the archived record, and reach is the binding limit

**Author:** J · **Run:** 2026-11-03, Colab GPU, 12.9 min, tier Better ·
**Code:** 8372a7380cbf · **Run folder:** `ckpts/exp_043/v2/20261103-2333`

**Printed verdict: DIAGNOSTIC_ONLY**, which is the notebook's design — it measures, it does not
gate.

## Read this first: the headline numbers are a REPRODUCTION, not a discovery

exp_043 v2 had already been run. Its `+0.233` same-formula gain over random and `+0.226` over the
spectrum-blind order are quoted verbatim in `ideas.md` under idea_113 and idea_114, and exp_047
v2's entire design was built on them. What was missing was the **archived record** —
PROJECT_STATE's own open item said so: *"no executed record exists on main for exp_042, exp_043
v2, exp_044 v2, exp_045..."*. This run closes that, and it reproduces the earlier execution to
every quoted digit (0.23310 CI [0.18402, 0.28181] against the quoted +0.233 [0.184, 0.282]).

**Genuinely new here**, never recorded before: the `blind_vs_random` figures, the isomer
size-group breakdown, the zero-isomer count, and the C1 cost side.

## What is new #1: the spectrum-blind baseline is worthless, and on NP chemistry it is harmful

| subset | n | ranker vs random | ranker vs blind | **blind vs random (NEW)** |
|---|---|---|---|---|
| all | 164 | +0.2331 [0.1840, 0.2818] | +0.2261 [0.1730, 0.2822] | **+0.0070 [−0.0201, 0.0369]** |
| NP report | 27 | +0.2024 [0.0835, 0.3282] | +0.2644 [0.1436, 0.3886] | **−0.0620 [−0.0972, −0.0269]** |

The Morgan-bit prevalence prior adds **nothing** over a random order overall — its CI crosses zero
— and on NP chemistry it is **significantly worse than random**. That is the expected direction and
worth stating plainly: a "what is common" prior points away from natural products, which are
atypical by construction.

It also retires v1's defect for good. v1's "blind" order sorted same-formula isomers by mass then
key, and equal-formula isomers tie on mass, so it was a second random order. v2 replaced it with a
real prevalence baseline — and the real one turns out to be **no better than the thing it
replaced**. The `+0.226` vs blind is therefore not a weaker claim than `+0.233` vs random; the two
baselines are the same baseline.

## What is new #2: half the cohort never lets the scorer try

Of 327 molecules:

| | count | share | mean RR |
|---|---|---|---|
| **zero** same-formula candidates in the window | **55** | **16.8%** | **0.000** |
| exactly one same-formula candidate | 16 | 4.9% | 0.5625 |
| answer present among ≥2 same-formula candidates (the analysed set) | **164** | **50.2%** | — |

The 55 score a guaranteed **0.000** no matter how good the scorer becomes: there is nothing
carrying the right formula to rank. **So exp_054's question — which revived target has headroom,
formula-side or same-formula-isomer discrimination — resolves toward reach.** Discrimination is
already strong where it is exercised; it is exercised on half the cohort.

Stated carefully, because this is the claim most worth attacking: this does not prove isomer
discrimination is *maxed out*. It shows the ranker beats both available baselines by a wide margin
there, while a measurable 16.8% of queries are unreachable by construction. Those are different
kinds of evidence, and only the second is a hard ceiling.

## What is new #3: where in the isomer-group size the advantage lives (vs blind)

| group | n | ranker vs blind | CI95 |
|---|---|---|---|
| 2–5 | 14 | +0.1488 | [−0.0298, 0.3214] — **not significant** |
| 6–10 | 22 | **+0.3241** | [0.1839, 0.4663] |
| 11–25 | 25 | **+0.3041** | [0.1370, 0.4624] |
| 26+ | 103 | +0.1967 | [0.1281, 0.2708] |

The advantage peaks in mid-size groups and is weakest where the group is smallest — where there is
least to discriminate anyway. At 26+ it is still significant but roughly two-thirds of the peak.

## What is new #4: the prior's price, measured on both sides

| arm | λ=0.0 | λ=1.0 |
|---|---|---|
| C2 external-only, all queries (n=327) | 0.2120 | **0.2441** |
| C2 external-only, NP report (n=27) | 0.3564 | **0.3926** |
| C1 spectrum holdout (n=26) | **0.6645** | 0.6453 |
| C3 deleted proxy | 0.0 | 0.0 |

`prior_lam` 1.0 buys **+0.032** on C2 overall and **+0.036** on NP, and costs **−0.0192** on C1,
CI95 [−0.0442, 0.000]. That is the champion's own trade, measured here independently, and it
reproduces exp_036's reading of it. C3 is 0.0 in every arm, as a deletion proxy with no generation
must be.

## One ledger consequence

**idea_107's trigger is NOT met.** It reads "exp_043 shows within-formula discrimination weak
against the prevalence baseline, or exp_045 lifts and the residual errors are isomers". The first
half is now answered and answered the other way: discrimination against the prevalence baseline is
**strong** (+0.2261 [0.1730, 0.2822]). idea_107 is left to its second trigger, exp_045.

## Scope and the caveat that matters most

**The same-formula group is defined using the TRUE formula, as a labelled oracle.** At inference we
do not have it. So `+0.2261` measures discrimination ability *under a condition we do not hold*,
which is exactly why it reads as "no headroom there": the ability exists, the reach to use it does
not.

NP n=27 with `small_np: True` (the notebook's own flag against a 60-molecule minimum), so every NP
figure is indicative — including the −0.0620, which is the most interesting new number and rests
on 27 molecules. C1 has only 26 eligible molecules. C3's zero is deletion-made absence, not genuine
database novelty. The `cv_c1/c2/c3` columns in `experiments.csv` carry the λ=1.0 operating point
and are **proxies, not the honest CV**. Model exclusion authenticated against exp_027 path-B
`run_identity.json`, held-out fold 4, seed 42. Proxy results only; no measured hidden class shares
and no guaranteed route to 0.7. Eligibility: competition data, registered COCONUT (CC0 / CC BY
4.0), own weights, no NIST.
