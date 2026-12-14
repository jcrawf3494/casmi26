# Where to go from here — 2026-10-17

Written after the compliance PR (#61). Three parts, in the order J asked for them:
competition data only, then external resources, then the SLM question.

---

## 0. The frame, stated once

Three numbers decide everything below.

- **Layer A is closed at 0.149.** exp_002 v7 proved it arithmetically: C1 proxy 0.9306,
  implied hidden in-library share 0.149 / 0.9306 = 16.0%. A *perfect* Layer A scores 0.1601.
- **Forum class shares are 16 / 45 / 39** (C1 / C2 / C3). A retrieval-only solution cannot
  exceed **0.61** even with a perfect pool and perfect ranking.
- **Class 3 is absent from both PubChem and COCONUT** (host, 742274). No database on earth
  reaches 39% of the board. Only generation can.

So the honest statement about competition-data-only work: **it is not a path to the leaderboard.**
A train-only candidate pool contains 246,763 structures and, by the competition's own class
definition, cannot contain a Class-2 answer (C2 = in PubChem/COCONUT, *no public spectra*).
Everything in Part 1 is worth doing because it builds and de-risks the components that pay off
the moment a pool exists — and because two of them (slate shrinking, generation) are the only
reasons a pool would pay off at all. It is not worth doing because it will move the LB by itself.

---

## 1. Competition data only — what to run, what to build

### Run first (no training, hours not days)

**1a. idea_053 — candidate-window recall at ±10 vs ±20 ppm.** *New notebook, tiny.*
Every Layer B notebook in the repo hard-codes `candidate_ppm=10`. The only real lift Layer A
ever got was widening 10 → 20 ppm. If a ±10 ppm window is dropping true answers *before the
ranker sees them*, no amount of ranking fixes it, and every number in exp_014/015/016 is
measured inside a window that may be too tight. This is a recall count on the exp_004 folds.
It is the cheapest unanswered question in the project and it gates the interpretation of
everything else. **Do this before anything else.**

**1b. The three repaired-but-unrun notebooks.** exp_017 v3, exp_020 v2, exp_021 v3 all exist
and have never been executed. Each was rejected on an earlier version with an identified,
already-fixed defect (selection-fold calibration reporting; the raw edit cap skipping bond
edits before mass filtering; uncorrected candidate masses). Running them resolves three open
questions for the cost of GPU time and no new code.

**1c. exp_022 (idea_045, fragment explanation) and exp_023 (idea_068).** Both built, never run.
exp_022 matters disproportionately: it is **training-free and nearly independent of analog
evidence** (r = 0.058 on true structures). An orthogonal channel is exactly what a fusion needs,
and it costs no training budget to find out whether ours works.

### Build next (the two that actually matter)

**1d. idea_057 — shrink the slate before ranking.** *New notebook, exp_024. The single
highest-leverage thing on this list.*

exp_016 measured the slope: **−0.069 C2 MRR per doubling of slate size** (0.9278 at K=4 →
0.3780 at K=1024). A PubChem ±10 ppm window is one to two orders of magnitude past K=1024,
which at that rate puts C2 near 0.1 *whatever the ranker is*. Every halving of the slate is
worth about as much as the entire ranker-over-analog advantage we spent exp_014/015/016
establishing.

Contents: formula inference from the spectrum (exp_018 v2 is already built for this), RDBE and
element-count constraints, adduct consistency, isotope-pattern filtering where the data
supports it. **Report it as fraction-of-slate-removed at fixed recall, not as MRR** — that
number transfers to any future pool, whereas an MRR measured on the train-only pool does not.

This also reframes the external-database result in Part 2, so it has to come first.

**1e. idea_064 — masked-peak self-supervised pretraining on our own 2.5M train spectra.**
*New notebook, exp_025. The biggest genuinely unexplored host-data-only idea.*

We have **2,505,977 spectra and only ~274,186 distinct structures.** The labels are the scarce
resource; the spectra are not. Supervised training on structure labels throws away most of what
we were given. Self-supervision is the mechanism that uses all of it, and it needs no external
data, no licence question, and no cross-instrument pair census (so it is unaffected by
exp_012's rejection of exp_013).

Two caveats to preregister: DreaMS pretrains partly on **retention order** and our schema has no
retention-time field, so only the masked-peak half of the objective transfers; and the
comparison must be **against direct supervised training at matched compute**, not against
nothing, or the result is uninterpretable.

**1f. exp_019 v2 — the generator (idea_060 / idea_065).** C3 is 39% of the board and no
database reaches it. Generation is the only mechanism that can ever touch it. v1 was rejected
with deployable output empty for 300/300 queries, which is a reason to run the diagnostic
ladder idea_065 already specifies (oracle fingerprints → predicted fingerprints → fully
predicted inputs), not a reason to drop the channel. Expect this to stay negative for a while.
It is the only line item with a ceiling above 0.61.

### If only three things get run

**1a** (recall check), **1d** (slate shrinking), **1e** (masked-peak pretraining). In that order.

### What is closed and should not be reopened

Layer A tuning (exp_002 v7 settled it; config is entropy / top_n 128 / ppm 20 /
train_ppm_quality 20). The ppm 30→40 window sweep (idea_054, flattened). exp_013 as designed
(exp_012 killed it: 1,812 cross-instrument C1 keys against a 5,000 bar).

### The standing hazard that applies to all of it

Our C2 CV draws held-out structures **from the pool the ranker searches**, so it literally
cannot measure database coverage. DancingLumberjack reported the identical blind spot in their
own harness (742088: "our held-out structures are 99.6% COCONUT-covered by construction"). Every
C2 number in exp_014/015/016/017/021 inherits it. This is now logged in PROJECT_STATE §3 as a
standing hazard, and it is the reason a good CV number has not once converted into leaderboard.

---

## 2. External resources — now cleared, and the order that matters

PR #61 rewrote rules.md §5: the operative licence test is **redistribution of derivatives**, not
commercial use, and the hard ban is NIST **on the gradient path**. That unblocked several things
the repo had wrongly been treating as closed.

**2a. exp_005 — the external candidate pool (COCONUT + a mass-indexed PubChem slice).**
Both are **host-cleared by name**: David Healey, 743234, "Yes, COCONUT's own license is
sufficient" (asked with the FooDB CC BY-NC sub-collection explicitly on the table, so no
source-collection filtering is needed); and 741857, "PubChem structures for retrieval are
acceptable for prize-eligible solutions." Licensing was never the blocker. The only hold is J's
competition-data-first decision, taken 2026-10-07 before we knew Layer A's ceiling.

**But note what two independent teams measured: PubChem expansion worth +0.002 and +0.001,
both inside resubmission noise** (742088). That is not an argument against the pool. It is
exp_016's slope showing up in the wild: they added density without adding slate control, and the
density cost them exactly what the coverage gained them. **So the order is idea_057 first, pool
second.** A pool added before slate shrinking is the experiment that has already been run twice
and returned zero. A pool added after is a different experiment.

**2b. DreaMS `ssl_model.ckpt`.** Cleared on all three gates (CC BY 4.0, Zenodo 10997887;
NIST-free gradient path, NIST20 appears only as a frozen-backbone linear probe under
`torch.no_grad`; training code published), and cleared **by name** by Marie Killian in 744556.
`embedding_model.ckpt` stays excluded — its fine-tuning data is undocumented and a competitor
states some released heads were fine-tuned on NIST20/MoNA (748799).

Use it as encoder initialisation for the exp_015 ranker, and **run it head-to-head against
idea_064 at matched compute**. That is a clean A/B of "borrow someone else's pretraining" versus
"do our own on in-domain data", and the answer is worth knowing regardless of which wins.

**2c. GLACIER / ICEBERG (idea_046).** Host-cleared by name (744556; David Healey, 744338,
"MassSpecGym is allowed, so is GLACIER"). Forward simulation re-rank inside same-formula groups
on [M+H]⁺ only. Caveat verified at source: ms-pred is MIT but the MassSpecGym checkpoints are
Dropbox links with no stated licence, so eligibility rests on the by-name clearance. Clean
fallback if that ever wobbles: retrain with their MIT code on MassSpecGym ourselves.

**2d. MassSpecGym as training *data*, not just weights.** Licence is clear and the host cleared
it. More labelled spectra is the direct remedy for the label scarcity in 1e.

**2e. CFM-ID 4 over COCONUT.** Simulate a reference library for structures that have none, which
is precisely the C2 definition. This is the one idea that brings C2 inside Layer A's reach
rather than Layer B's.

**2f. Chemical language models (ChemBERTa and relatives).** See Part 3 — this is the one place a
language-model-shaped thing earns its seat, and it is not as an SLM.

---

## 3. Why a small SLM will not work as a directing or learning layer

Short version: **a general small language model has no mechanism to help here, and the one
language-model-shaped thing that does help is a chemistry model, not an SLM.** Six reasons, then
the part that is actually useful.

**3.1 The output space gives no partial credit.** The metric is exact match on InChIKey14 after
tautomer canonicalization — a 14-character hash of a molecular graph. A model that generates a
structure one atom off scores *identically* to one that generates nonsense. There is no gradient
through the metric for a text model to climb. Everything an LM is good at (being approximately
right, being fluent, hedging) is worth exactly zero here.

**3.2 The mapping it would need is not in text.** An SLM has read a great deal *about* mass
spectrometry. It has not learned peak-list → substructure, because that mapping does not live in
prose; it lives in the 2.5M labelled spectra we already have. Fine-tuning a 1.5–7B general model
on those spectra loses to a ~20M-parameter domain encoder trained on the same data, because the
encoder's inductive bias is right (an unordered set of (m/z, intensity) pairs, permutation
invariant, with mass-difference arithmetic as a first-class operation) and a byte-pair tokenizer
over stringified floats is wrong. exp_015 already *is* that encoder, and it reached C2 0.7387.

**3.3 The task is 5-decimal arithmetic.** The whole problem is ±10–20 ppm precision on masses
around 300 Da. Token-level decoders are notoriously poor at exact arithmetic, and a model that
gets a fragment's mass difference wrong by 0.01 Da has identified the wrong substructure with
full confidence. We compute this exactly in numpy for free.

**3.4 There is nothing for it to "direct".** Every decision in the pipeline — which candidates
enter the slate, how they rank, which channel wins the fusion — is a numerical comparison we can
compute and calibrate. A directing layer only adds value where a judgement call cannot be
computed. Here there isn't one.

**3.5 Its output cannot be verified cheaply.** Every other channel we have emits a score we can
calibrate against held-out truth (that is what exp_017 and exp_021 were about). An SLM emits an
assertion. Adding an uncalibratable channel to a confidence-gated fusion is how you lose a tenth
of a point without being able to tell which component did it.

**3.6 Budget.** 9 hours, internet disabled, Kaggle hardware, weights shipped in an attached
Dataset. A 7B model over 400 molecules is *feasible* — it is just competing for the same GPU
hours as the ranker and the generator, both of which have demonstrated signal and one of which
is the only thing that can touch 39% of the board.

### The version of this idea that *is* worth building

**A chemical language model as a prior over generator output.** ChemBERTa, MolFormer and
relatives are trained on 100M+ SMILES strings. They have a learned prior over which molecular
strings are *plausible structures* — which rings close, which valences occur, which scaffolds
chemists have ever actually made. That is real, it is learned from chemistry rather than prose,
and it is useful in exactly one place: scoring the output of the de novo channel (idea_060 /
exp_019) without being told anything about the spectrum. A generator that proposes 10,000
strings and a prior that says which 500 are molecules is a genuine layer, and it is cleared.

So the layer J is describing does exist and is worth building. It sits over Layer C output as a
structural plausibility prior, not over the pipeline as a director — and it is a chemistry model
wearing a transformer, not Llama or Phi or an Ollama pull.

**The honest competitor is simpler than either:** the structural prior we would get from a
chemical LM, we can approximate for nearly nothing with a scaffold/fragment frequency model
built from the 274k train structures. Build that first and measure the gap before paying for
ChemBERTa.

---

## Sources

All host statements cited by Kaggle discussion ID in `docs/COMPLIANCE_HOST_RULINGS.md`.
Competitor measurements (742088) are competitor claims, unverified by us, recorded in
`docs/METRIC_V13_VERIFICATION.md`. All internal numbers from `experiments/experiments.csv` and
the corresponding `executed_experiments/*/results.md`.
