# My read of the Codex review (PR #63) — 2026-10-18

Verdict up front: **it is a good review and most of it is right.** Three of its findings are
real bugs in code I wrote yesterday, one is a real methodology error of the same kind the
repo's own exp_017 audit caught, and several of its objections to my roadmap's confidence
are fair. A handful of its cautions go further than the evidence requires, and I say where.

Everything below I checked against the source rather than taking on trust.

---

## A. Real bugs in my code. All three confirmed.

### A1. exp_025's hydrogen tolerance is wrong — and my own test locked it in

`src/casmi/slate.py:137`:

```python
tol = cfg['explain_tol_da'] + cfg['explain_h_slack'] * MASS[ELEMENTS.index('H')]
```

With `explain_tol_da=0.01` and `explain_h_slack=1.0` that is a **single continuous window of
±1.0178 Da**. The mechanism I documented is three *discrete* shifts (−H, 0, +H), each at the
narrow 0.01 Da tolerance. As written, a peak sitting 0.5 Da from every available subformula
passes the filter.

The consequence is exactly the failure mode that would have wasted the run: the filter is far
less selective than intended, retention stays near 1.0, and exp_025 returns REJECTED for a
reason that has nothing to do with whether idea_057 works.

**Worse, my unit test encoded the bug as correct behaviour.** I wrote a check named
`one-H slack reaches 0.5 Da off` and recorded it as a PASS. The test asserted the defect. That
is the part of this I am least comfortable with: 54 green checks did not catch a bug because
one of them was written to agree with it.

**Fix:** test `targets − m(H)`, `targets`, `targets + m(H)` as three separate searches, each at
`explain_tol_da`, and take the union. Rewrite the test to assert that 0.5 Da off is rejected at
every slack setting.

### A2. exp_026's masked positions are mathematically indistinguishable

`ownweights.PeakEncoder` applies `Linear(17 → hidden)` then a `TransformerEncoder` with **no
positional encoding**. My `reconstruction_head` replaces all 17 features at each hidden position
with the same learned mask token. A transformer without positional encoding is
permutation-equivariant, so two masked positions in one spectrum receive *identical* input
vectors and attend over an identical context — therefore identical outputs, for different
targets.

At `ssl_mask_fraction=0.25` over 96 peaks that is roughly 24 positions per spectrum all
predicting the same thing. The best the model can do is the conditional mean. The pretext task
is close to unlearnable as specified, which would have produced a null result that says nothing
about masked-peak pretraining.

**Fix:** mask only the m/z features and leave sqrt-intensity in place. Positions stay
distinguishable by their intensity, the m/z target is still hidden, and the task becomes
well-posed. Masking one peak per spectrum also works but wastes most of each forward pass.

### A3. exp_026 transfers `meta` and `attn`, which the pretext never trained

My `train_arms` filters out `bit.` and `rank.` only, so `meta` and `attn` transfer — at the
**random initialization** from the pretraining instantiation, since the pretext forward never
touches them. The two arms therefore differ by pretraining *and* by the random init of two
modules. That is a confound in a comparison whose entire point is that only the initialization
differs.

My module docstring says the transfer leaves `meta`/`attn` "as the task shaped them". The task
did not shape them at all. That sentence is wrong.

**Fix:** transfer `inp.` and `body.` only.

---

## B. A real methodology error, of a kind this repo has already been burned by

`decide_slate` scans the threshold grid and picks the least-retaining admissible setting using
`data['report']` truth rows — then reports the result on those same rows. **The threshold is
selected on the report set.** The paired intervals are pointwise and do not account for having
chosen the winner from ten candidates.

This is the same class of defect the exp_017 audit found ("calibration reported on selection
fold"), reproduced by me in a new notebook. The repo has a calibration fold for exactly this.

**Fix:** select the threshold on the calibration fold, freeze it, report on the report fold.

---

## C. Where my documentation claimed more than it had

| Claim | Status |
|---|---|
| "Best = the entire report fold" (exp_024/025), "Best = 600k SSL spectra" (exp_026) | **Not implemented.** `ev.configure` treats Better and Best identically: both get `max_train_keys=None` and `max_report_per_class=report_per_class`. Changing the tier changes nothing. Verified in source. |
| "Layer A's only real lift came from widening the window 10→20 ppm" (exp_024 header) | **Overattributed.** `experiments.csv` already records that the scorer and the window changed together and the split is unmeasured (idea_052). I repeated the conflation the repo had already flagged. |
| "a null at 200k spectra will not vanish at 600k" | Unsupported. I asserted it; I have no basis for it. |
| idea_073's "+0.21 C2 / +0.09 overall" | Should be removed as a number. exp_016's slope was measured on *synthetically* densified train-pool slates; extrapolating three doublings to a different pool's composition is not a projection I can defend. The **mechanism** argument survives — density costs what coverage gains, which is why adding PubChem whole returned +0.002 — but the magnitude is unknown until measured. |
| idea_071's "274k structures → 100M, a 400× increase" | **Numerator is wrong.** exp_019 v2's decoder training is bounded by `oof_train_limit`, not the full 274k. The multiplier is not 400×, and I should not have quoted it. |
| "roughly one class-3 molecule in four" | **Understates the difficulty.** m₃ = 0.24 is an *MRR*, not a proposal recall. Since MRR@25 ≤ recall@25, it needs recall of at least 0.24, and more if answers do not land at rank 1 — the review's figure of ~48% recall if everything ranked second is right. This correction makes the target harder, not easier. |

The review also notes that `ideas.md` and `PROJECT_STATE.md` point at
`/mnt/project-files/roadmap/path-to-065-2026-10-17.md` rather than the tracked
`docs/PATH_TO_065.md`. Correct — a repo ledger should cite the file in the repo.

And: PR #61 rewrote `rules.md` §5 but left `rules.md` §0.2 and `CLAUDE.md` still demanding
commercial use and a blanket NIST ban. That inconsistency is mine and should be closed before
anyone relies on the relaxed policy.

---

## D. Where I would not go as far as the review does

**The 0.61 ceiling is conditional arithmetic, not a claim to retire.** Given shares p₁, p₂ and a
retrieval-only system, the maximum is exactly p₁ + p₂. That part is a theorem. What is assumed
is the *shares*. So the right correction is to write it as "0.61 under the forum's shares", not
to withdraw it. The review's own follow-up does the same arithmetic and gets the same number, so
I read this as a disagreement about phrasing rather than about the mathematics.

**The class-1 corroboration is evidence, not nothing.** The review says dividing 0.149 by a local
C1 proxy identifies p₁ only under unverified assumptions. True, and I should have stated the
assumption: it holds only if our hidden-test C1 performance matches the local proxy 0.9306. The
second assumption — that our C2+C3 contribution is zero — is not an assumption but a property of
the construction, since a train-only pool cannot contain a structure defined as having no public
spectra. So the estimate is `p₁ × (hidden m₁ / local m₁)`. That is weaker than proof and stronger
than "unverified scenario"; agreement to three decimals with an independently reported figure is
real information. The review is also right that exp_002 v7's executed outputs were never
archived, so the 0.9306 comes from the v4 run — which weakens it further and should be said.

**idea_075, though, the review is simply right about.** Probe submissions return p₁·m₁ products
with m₁ unknown, so multiple probes cannot identify the shares. The idea as I wrote it does not
work and should be reframed as component-ablation probes — which component adds value — not
share measurement. That is a clean catch and it kills my "cheapest thing on the list" framing.

---

## E. Where the review is constructively better than what I wrote

1. **idea_069 should search backwards, not generate forwards.** Retrieve seed structures at
   `query_mass − transformation_mass` for each allowed transformation, then enumerate attachment
   sites on the few hits. That is an index lookup per transformation instead of materializing the
   whole neighbourhood, and it is a straightforwardly better algorithm than mine.
2. **Take the mass tolerance from exp_024** rather than my invented ±5 ppm default.
3. **idea_073 as a soft prior or a tail fallback before a hard exclusion.** A hard NP filter drops
   true C2 answers that are not NP-like; a prior keeps them reachable. Better than my version.
4. **Diagnose the decoder before scaling it** (idea_071). Empty output does not prove the grammar
   was the problem — formula coverage, EOS/search and conditioning all need separating first.
5. **Fusion (idea_074) can start now** from saved per-channel held-out predictions; it does not
   have to wait on the pool work. I had it sequenced later than it needs to be.

---

## F. What I would do

In this order, and none of it is started:

1. Fix A1, A2, A3 and B. Four small, contained changes to `slate.py`, `masked_peak.py` and the
   exp_025 notebook, plus the unit test that asserted the bug.
2. Either implement the Best tier or delete the claim from the three headers. Implementing is
   better: one `configure` branch.
3. Correct the documentation overclaims in section C, including the ppm attribution, the
   idea_073 projection, the idea_071 multiplier, the MRR-vs-recall phrasing, and the ledger
   paths.
4. Reframe idea_075 as component ablation.
5. Reconcile `rules.md` §0.2 and `CLAUDE.md` with the rewritten §5.

Items 1 and 2 matter most, because exp_025 and exp_026 are both unrun: fixing them costs minutes
now and saves a GPU session and a false negative later.
