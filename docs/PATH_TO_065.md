# What 0.65 actually requires — 2026-10-17

J set the target: match the 0.495 leaderboard, then reach **0.65** in two months. This
works the arithmetic first, because it changes which ideas are worth having, and then
lists the aggressive ones that are legal under the rules as they now stand.

---

## 1. The arithmetic, and the one thing it settles

The score decomposes exactly:

> **MRR = 0.16·m₁ + 0.45·m₂ + 0.39·m₃**

where mₓ is the within-class MRR@25 and the weights are the class shares (C1 in public
spectral libraries, C2 in PubChem/COCONUT with no public spectra, C3 in neither).

### The shares are more trustworthy than they looked

The 16/45/39 split came from the forum (DancingLumberjack, 742088) and PROJECT_STATE
records it as a competitor figure, unverified by us. **We have in fact verified the first
one ourselves, and it lands exactly.** exp_002 v7 scored 0.149 on the public leaderboard
with a measured C1 proxy of 0.9306, so the implied class-1 share is

> 0.149 / 0.9306 = **0.1601**

against the forum's 16. An independent measurement of ours agreeing to three decimals
with a figure we had been treating as hearsay is meaningful: it raises confidence in the
45/39 split considerably. Not to certainty, and two caveats belong with it (added
2026-10-18): the 0.9306 C1 proxy comes from the exp_002 **v4** run, because v7's executed
outputs were never archived, and the division assumes the hidden C1 molecules behave like
our C1 proxy stratum. It is real evidence under a stated assumption, not a measurement of
the hidden split.

**Everything below is conditional on 16/45/39.** Given those shares, "a retrieval-only
solution cannot exceed 0.61" is a theorem, not an estimate — it is just p₁ + p₂. What is
assumed is the shares themselves. If class 3 is really 30% rather than 39%, the ceiling is
0.70 and the whole sequencing argument weakens; if it is 45%, the ceiling is 0.55 and the
argument strengthens. Measuring the split is therefore worth more than any single model
improvement, which is the Tier 3 item below.

### Where the leader is

Take the leader at 0.495. Every serious team has library matching, so m₁ ≈ 0.93. If they
have no class-3 channel at all:

> m₂ = (0.495 − 0.16 × 0.93) / 0.45 = **0.769**

So the leader is extracting about **77% of class 2** and nothing from class 3.

### The wall nobody has hit yet

A retrieval-only solution — any pool, any ranker, perfect at both — cannot exceed

> 0.16 + 0.45 = **0.61**

The leader at 0.495 is already at **81% of that ceiling.** There is **0.115 of total score
left in the entire retrieval game**, and then it stops, for everyone.

### Therefore

**0.65 is not reachable by retrieval. It is arithmetically impossible.** Even with
*perfect* C1 and *perfect* C2 you land at 0.61 and need 0.04 more, which must come from
class 3:

| If we get… | …C1 | …C2 | retrieval total | C3 must supply | required m₃ |
|---|---|---|---|---|---|
| perfection | 1.00 | 1.00 | 0.610 | 0.040 | **0.103** |
| beat everyone on C2 | 0.95 | 0.90 | 0.557 | 0.093 | **0.239** |
| match the leader on C2 | 0.95 | 0.77 | 0.499 | 0.152 | **0.389** |

And the marginal exchange rate, worth memorizing:

- +0.01 total from class 2 needs **Δm₂ = 0.022**
- +0.01 total from class 3 needs **Δm₃ = 0.026**

**Read plainly — and m₃ = 0.24 is an MRR, not a recall (corrected 2026-10-18).** An
earlier draft of this document read it as "roughly one in four class-3 molecules", which
understates the difficulty: a molecule answered at rank 1 contributes 1, at rank 2 it
contributes 0.5, at rank 5 it contributes 0.2. m₃ = 0.24 means 24% of class-3 molecules
solved **at rank 1**, or about 48% solved if the answers typically land at rank 2, or more
still if they land deeper. Our only class-3 attempt so far, exp_020, produced 8 correct
proposals out of 100 C3 queries *before any ranking*, with a median of zero proposals per
query — so the ranked figure is below 0.08. The gap between that and 0.24 is the entire
difficulty of the target, and it is wider than the one-in-four reading suggested.

### The honest recommendation

Treat **0.55–0.58 as the aggressive-but-achievable outcome** (near-perfect retrieval plus
a class-3 channel that works on maybe 5–10% of C3) and **0.65 as the stretch** whose
feasibility rests entirely on de novo generation working at a level nobody has publicly
demonstrated. That is not a reason to aim lower. It is a reason to put the aggression
where the arithmetic says it has to go, which is **not** where the leaderboard race
currently is.

The strategic read is the opposite of discouraging: **every public approach is fighting
over the last 0.115 of a game that is 61% of the board, and 39% of it is untouched.**
Whoever gets a working class-3 channel first does not gain a few points, they leave the
field.

---

## 2. The aggressive ideas

### Tier 1 — class 3. The only tier that can reach 0.65.

**idea_069 — Biosynthetic-neighbourhood generation.** Class-3 molecules are absent from
every database, but they are real natural products, which means they are overwhelmingly
*one biosynthetic step* from something we do have. The transformation set is small, known
and finite: ±CH₂ (14.0157), ±O (15.9949), ±H₂ (2.0157), acetyl (42.0106), hexose
(162.0528), pentose (132.0423), deoxyhexose (146.0579), prenyl (68.0626), methyl,
sulfate (79.9568), hydroxyl. Apply the set to every COCONUT and train scaffold, mass-index
the result, and filter by the query's neutral mass at ±5 ppm. **The mass filter is
brutally selective** — for a given query only a handful of (scaffold, transformation)
pairs survive — which is exactly the property that makes this tractable where blind
generation is not. This is exp_020's idea at the right scale, with an external seed set
and a mass index instead of a per-query edit cap.

**idea_070 — Localize the mass shift from the spectrum.** Given a strong library analog at
mass M and a query at M+Δ for a known Δ, the fragments say *where* the modification sits:
fragments that shifted by Δ contain the site, fragments that did not, do not. This turns
"which analog" into "which position", a small enumerable choice, and it converts idea_069's
candidate set into a ranked one. Pure spectrum reasoning, no model, no external asset.

**idea_071 — Retrain the fingerprint→SMILES decoder on COCONUT + PubChem structures.**
exp_019 v2's decoder produced empty deployable output for 300/300 queries. We are now
cleared for 100M+ structures. **Structures only — no spectra, no labels, no licensing
question.** The increase is large: the run was at tier Better, whose `max_train_keys` is
30,000, so the decoder saw about 30k structures and not the 274,186 in the competition
(the "274k → 100M, 400×" of the first draft had the wrong numerator in both terms;
corrected 2026-10-18). **No multiplier is quoted here deliberately**, because the number
only matters if the failure was data volume, and exp_019 v2 has not isolated whether the
failure is grammar or conditioning. idea_065's ladder is what decides that, and it should
run first.

**idea_072 — Forward-model scoring of generated candidates.** A generated structure has no
reference spectrum by definition, so simulation is the only way to score it. CFM-ID 4 or
GLACIER (host-cleared by name, 744338 / 744556) closes the class-3 loop: generate →
simulate → compare to the observed spectrum → rank.

### Tier 2 — class 2. 45% of the board, and where the leader's 0.495 lives.

**idea_073 — A natural-product-restricted pool, not all of PubChem.** This is the largest
measurable number on the list. Two teams measured PubChem expansion at +0.002 and +0.001
and concluded the pool does not pay. They added PubChem *whole*. This is an Enveda natural
products competition: a pool of COCONUT plus PubChem filtered to NP-likeness or
organism-sourced entries is perhaps 5–10× smaller at nearly identical C2 coverage.
**Their null result is not evidence the pool fails; it is evidence that density costs what
coverage gains, which is exp_016's slope showing up in the wild** — and that is the whole
argument for restricting the pool.

**No projected gain is quoted (corrected 2026-10-18).** The first draft multiplied
exp_016's −0.069 per doubling by three doublings and claimed about +0.21 of C2 MRR, or
+0.09 of total score. That extrapolation is not defensible: exp_016 measured the slope on a
synthetically densified train-only pool between K=4 and K=1024, and an 8× reduction from a
real 100M-structure pool is far outside that range, where the slope has no reason to stay
linear. The mechanism is the claim; the size of the effect is what exp_025 and a real pool
measure.

**idea_074 — Build the fusion layer.** We have three channels (library matching, analog
propagation, the learned ranker) and no fusion between them. exp_016 found analog
propagation *overtakes* the ranker on C1 as density grows while the ranker wins C2 at every
rung — a routing signal we have measured and never used. A leader at 0.495 is plausibly
running one channel very well.

**idea_076 — DreaMS `ssl_model.ckpt` as encoder initialization.** Host-cleared by name
(744556), reproducibility gate satisfied, NIST-free gradient path. Worth a head-to-head
against exp_026's own masked-peak pretraining at matched compute.

### Tier 3 — measurement. Cheap, and it decides whether the rest is worth doing.

**idea_075 — Leaderboard component-ablation probes.** The first draft of this item said
two or three degenerate submissions would read the hidden class shares off the leaderboard
directly. **That is not possible and the idea is reframed (corrected 2026-10-18.)** A
submission returns Σ pᵢ·mᵢ: a share always arrives multiplied by an accuracy we do not know,
so one equation cannot separate two unknowns, and the class-1 figure above is an estimate
that assumes m₁ equals our C1 proxy, not a measurement of p₁. Adding more degenerate
submissions adds unknowns as fast as equations.

What leaderboard submissions *can* do is measure **our own components against the hidden
test set**, which is worth the slots: submit the Layer A channel alone, then Layer A plus
the ranker, then the full fusion, and the differences are each channel's real contribution
— the quantity every CV number in this repo is only a proxy for. A channel that gains on CV
and nothing on the leaderboard is a channel whose CV is lying, and that is the thing most
likely to waste the next two months. The hidden shares stay unknown; what stops being
unknown is which of our channels actually works where it counts.

**Seed bagging.** Competitor-reported ranker seed noise is ±0.006, and bagging four seeds
of an unseeded gradient-booster moved a competitor's leaderboard measurably. Cheap
insurance on any submission.

---

## 3. Sequencing over two months

**Phase 1 — close the retrieval gap (target ≈ 0.50, which matches the current leader).**
exp_024 window recall → exp_025 slate shrinking → the restricted pool (idea_073) →
re-measure the exp_015 ranker against it → fusion (idea_074). Every step is measured, and
the slate work comes before the pool for the reason in idea_073.

**Phase 2 — attack class 3 (everything above 0.61 lives here).** idea_071 decoder retraining
and idea_069 neighbourhood generation can start in parallel with Phase 1, because they
share no code with it. idea_070 and idea_072 follow once there are candidates to localize
and score.

**Throughout.** idea_075 component probes early, because they are cheap and they measure
each channel against the hidden test set rather than against our proxy. Tag every
submission. Never spend two slots on identical predictions — exp_002 v6
already did that once.

---

## Sources

Class shares and competitor measurements: discussion 742088, recorded in
`docs/METRIC_V13_VERIFICATION.md` as competitor claims. Host clearances: 741857, 743234,
744338, 744556, recorded in `docs/COMPLIANCE_HOST_RULINGS.md`. Internal numbers:
`experiments/experiments.csv` (exp_002 v7, exp_016, exp_020) and the matching
`executed_experiments/*/results.md`. The leader's decomposition in section 1 is our
inference from a public score, not a measurement.
