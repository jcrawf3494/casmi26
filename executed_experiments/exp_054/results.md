# exp_054 — NP-chemistry ranking, and the +0.02 bar restated in ranking units

**Author:** J · **Run:** 2026-11-03, Colab GPU, 2.6 min, tier Better ·
**Code:** d51fbd753101 · **Run folder:** `ckpts/exp_054/v1/20261103-1837`

**Printed verdict: INCONCLUSIVE** on the exposure gate. That verdict is about the exposure
comparison only; the run's purpose — measuring NP ranking honestly and restating the bar — is
delivered, and the quotable arm is the unseen one.

## What the bar actually is

| population | coverage | +0.02 honest MRR becomes |
|---|---|---|
| honest-CV query mix | 0.2656 | **+0.0753 ranking given reach** |
| `enveda-np-examples` chemistry | 0.9833 (measured here) | **+0.0203 ranking given reach** |

**Harshness ratio 3.70x.** The same +0.02 honest bar is 3.7 times harder to clear on the CV
population than on the chemistry the test's class 2 resembles, purely because ~3/4 of CV queries
score 0 in every arm, so a ranking gain X arrives attenuated as 0.2656·X. Coverage 0.9833 is
measured by this run (0.9792 unseen, 0.9844 seen) and reproduces exp_042's figure; the 0.2656 is
quoted from exp_042, not measured here. The ratio is arithmetic, not a hypothesis test.

## Ranking given reach on this chemistry

| arm | n | ranking given reach | CI95 |
|---|---|---|---|
| **unseen (fold 4, never trained on)** | 47 | **0.4534** | [0.330, 0.578] |
| seen (in ranker training) | 189 | 0.5873 | [0.530, 0.645] |
| pooled | 236 | 0.5606 | [0.504, 0.613] |

Honest MRR on this chemistry, unseen arm: **0.4439** = 0.9792 coverage × 0.4534. That is this
library only, not a hidden-test estimate.

**Independent check the run passed:** the unseen arm's 0.4534 sits 0.069 above exp_029 v2's 0.384
on the 27 molecules it scored, inside the pre-registered ±0.12 tolerance, with the overlap only
partial (exp_029 scored the fold's report half; this run scores the whole fold). Median window 47
candidates against exp_029 v2's 39 honest / 43 inflated at this ppm.

**Exposure gap: 0.1339, CI [-0.0001, 0.269], half-width 0.1347 against a 0.15 tolerance.** The
interval straddles the tolerance, so neither LEAK-SMALL nor LEAK-LARGE can be called at n=47.
Per the run's own power note, INCONCLUSIVE here is a statement about n, not evidence the arms
differ. Seen chemistry does rank ~0.13 better, which is the direction training exposure predicts;
it is not resolved, and resolving it needs the per-fold retrain, not more queries.

## The four rejections, re-read against the bar in the units they were measured in

| run | honest gain | in ranking units | clears +0.0203 at NP coverage |
|---|---|---|---|
| exp_047 v2 formula oracle | +0.0173 | +0.0651 | **yes** |
| exp_034 v2 channel oracle | +0.0241 | +0.0907 | **yes** |
| exp_035 5 vs 10 ppm window | +0.0034 | +0.0127 | no |
| exp_030 fusion gate | +0.0013 | +0.0049 | no |

**This is arithmetic, not a new measurement, and both items that clear are CEILINGS, not gains we
hold.** exp_047 v2's is a *true-formula* oracle and exp_034 v2's is a channel oracle with only 9
molecules unique to the analog arm. What the re-read establishes is that the two were dismissed
against a bar inflated 3.7x by the query mix, so the *targets* are worth pursuing — formula-side
and same-formula-isomer discrimination — not that we have +0.065 in hand. It does not show the
gain transfers to NP chemistry; nothing here measures that.

**What the re-read closes:** exp_035 (mass window) and exp_030 (fusion gate) fail on any
rescaling. They are dead and should not be revisited.

## Scope

Proxy results on one library's chemistry. The pool is restricted identically in both arms, so the
exposure comparison prices *ranker training exposure only* and says nothing about pool honesty.
No measured hidden class shares and no guaranteed route to 0.7. Eligibility: competition data,
registered COCONUT (CC0 / CC BY 4.0), own weights, no NIST.
