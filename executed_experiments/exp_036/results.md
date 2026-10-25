# exp_036 v1 executed review — 2026-10-25

- Author: J · notebook `exp_036_source-prior__20261025-0200.ipynb` · casmi stamp `177b0e50e90b` ·
  key fingerprint `2979db353f27` · Colab, device cuda, tier Better, work 12.8 min / wall 15.4 min
  (RDKit 2026.03.3, torch 2.11.0+cu130). Artifacts
  `ckpts/exp_036/v1/11790de71a1ced7bf222/{prior_report,prior_curve}.parquet`, `prior_metrics.json`.
- Path B. Eligibility: competition data (§5 exemption), COCONUT CC0 / CC BY 4.0 host-cleared
  743234, our own exp_027 path-B weights. No NIST, no competitor assets. Policy printed in cell 02.
- Hypothesis (idea_085, the free half): an explicit source prior on the path-B ranker's scores at
  inference beats the discount it already learned by ≥ 0.020 MRR@25, read at the competition's
  class mix rather than the honest CV's.
- Execution: 10 cells in order, no errors. Same guards as exp_035 and all held; window held at the
  packaged 10.0 ppm so the prior is the only thing that moves. 900 queries (300/class), honest pool
  654,295 structures (external 434,946 / train 219,349), 252 reachable, base level 0.39984
  MRR-given-reach. One forward pass per molecule shared across all 7 arms, so no two arms can
  differ by anything but `lam`.

## Results (cell 08)

Mean rr by `lam`, kept apart by where the answer lives (the point of the module):

| lam | answer absent (n=648) | answer external (n=252) |
|-----|----------------------|-------------------------|
| −0.50 | 0.0 | 0.33284 |
| −0.25 | 0.0 | 0.36956 |
| **0.00 (base)** | 0.0 | 0.39984 |
| +0.25 | 0.0 | 0.42545 |
| +0.50 | 0.0 | 0.44600 |
| +0.75 | 0.0 | 0.46214 |
| **+1.00** | 0.0 | **0.46783** |

Paired deltas against `lam = 0`, at the nominated board mix `{train 0.16, external 0.45,
absent 0.39}`:

| lam | at board mix | CI95 | at this query set's mix |
|-----|--------------|------|-------------------------|
| −0.50 | −0.03589 | [−0.04757, −0.02524] | −0.01876 |
| −0.25 | −0.01622 | [−0.02468, −0.00895] | −0.00848 |
| +0.25 | +0.01372 | [0.00762, 0.02101] | +0.00717 |
| +0.50 | +0.02473 | [0.01664, 0.03373] | +0.01292 |
| +0.75 | +0.03338 | [0.02349, 0.04460] | +0.01744 |
| **+1.00** | **+0.03642** | **[0.02661, 0.04783]** | +0.01904 |

On the external-answer subset alone, lam +1.0 is **+0.06799, CI [0.04956, 0.08800]**, n = 252 —
MRR-given-reach 0.39984 → 0.46783, a **+17% relative lift**. `decide_prior` returned
**SUPPORTED, best_lam 1.0** against the +0.020 bar.

**The direction is the headline finding and it is not subtle: the ranker's learned −0.508 sd
discount on external candidates is not merely the wrong size, it has the wrong sign for molecules
whose answer is external-only.** The optimum on that population is a *premium* of at least +1.0 sd
— about twice the magnitude that would merely cancel what the model learned. Every negative arm
loses monotonically, so there is no reading of this curve in which the learned discount is too
shallow.

## Why the +0.036 must not be quoted as a board gain

The gate passed as pre-registered, and the notebook pre-registered honestly. But three things about
that specific number have to travel with it, and the first is structural.

**1. The stratum the prior *hurts* contributed zero molecules, and could not have contributed
any.** `cell 06` printed the mix: `{absent 0.72, external 0.28}` — **no `train` at all**. This is
not a sampling accident that more queries would fix. `pool_cv.restrict_pool` drops
`HELD − EXTERNAL` from the pool and relabels `HELD ∩ EXTERNAL` as `external`, and the queries are
drawn from `HELD`; so under the honest-pool construction a query's answer is *by definition* either
external-sourced or absent, never train-sourced. The harness cannot measure the train-answer
population at all.

`sp.reweight` and `sp.paired_delta` handled this exactly as documented — they dropped the missing
stratum and said so (`dropped: ["train"]`) — but dropping it also **renormalised external's weight
from 0.45 to 0.536, a 19% inflation of the one stratum that gains.**

**2. Arithmetically the headline is one stratum, not a mix.** Absent-answer molecules score 0.0 at
every `lam`, so they contribute exactly zero to every paired difference. The reported estimate is
therefore just the external delta times its renormalised share:
`0.06799 × 0.535714 = 0.036425`, which is the reported `0.0364246621140819` to every printed digit.
The "stratified mix-weighted paired bootstrap" is doing real work on the *level*, but it carries no
information whatever about the trade the experiment was built to price.

**3. The trade's cost side is plausibly large enough to flip the sign.** Hold `train` at its stated
0.16 and the board estimate becomes `0.45 × 0.06799 + 0.39 × 0 + 0.16 × d_train = 0.0306 + 0.16·d_train`:

- it clears the +0.020 bar only if **d_train > −0.066**
- it stays positive at all only if **d_train > −0.191**

Neither bound is measured here, and the symmetry argument says they are not safely far away: the
*mechanism* of the gain is the mechanism of the loss. A window is ~2/3 external rows
(434,946 / 654,295), so a +1.0 sd external premium wins on an external answer precisely by
demoting the ~1/3 train-sourced decoys beneath it — which is the identical operation that would
bury a train-sourced *answer* under the external decoys surrounding it. If anything the loss should
be the larger per molecule, since a train answer faces about twice as many boosted competitors as a
boosted external answer faces demoted ones.

**4. `lam = 1.0` is the edge of the grid, so the optimum is not bracketed.** The curve rises
monotonically all the way to the last point, though the steps are flattening (+0.0256, +0.0205,
+0.0161, +0.0057). `decide_prior` takes the max over the grid, so "best lam 1.0" means "the largest
value tried", not an interior optimum.

**5.** The 16/45/39 split is competitor-reported and unverified. The notebook says so; it is a
stated assumption, not a measurement.

## Verdict

**SUPPORTED at the gate, and the mechanism is real and large — but it buys the leaderboard probe
only, exactly as the notebook pre-committed, and not the A100 retrain.**

The probe is the right next instrument for a reason sharper than "it is cheap": **the hidden test
contains the train-answer stratum that this harness structurally cannot hold**, so an LB probe
measures the one term the CV cannot, and it measures it directly rather than by assumption. It is
one CONFIG line in exp_028 path B.

Note the tension this leaves with exp_031 v3, which found that the arm *carrying* the −0.508
discount beats the flat path-A ranker by +0.085 on this same honest pool. The two are not actually
in contradiction: exp_031 compared two differently-trained rankers (B's advantage is a whole-model
property, not attributable to the discount alone), while exp_036 asks what to do with B's scores
once it has them. But both were measured on a population containing no train-sourced answers, so
**neither of them prices the discount's actual job**, which is protecting exactly those molecules.
That is the gap the probe closes, and it is also the reason the retrain stays unfunded: spending an
A100 to learn a flag whose correct sign on 16% of the board is unmeasured is premature.

## Scope

`answer_source` means "where the honest pool holds this structure", a proxy for the competition's
classes and not the classes themselves. `lam` is in units of the window's own score spread, which
is the scale exp_031 v3 measured −0.508 sd on; `apply_prior` is a no-op on a window with zero
spread rather than an arbitrary shift. Queries are train structures held out of the pool, NP
libraries only. The C1/C2/C3 labels are exp_004 novelty strata of **train** structures, so they say
nothing about the competition's class 3 (absent from both PubChem and COCONUT, host ruling 742274).

## Next

1. Probe `lam = 1.0` on the leaderboard from exp_028 path B (one CONFIG line). Read it against
   0.237. The informative comparison is the *whole* board score, because class 1 is where the cost
   sits — a probe that holds or gains is the measurement this CV could not make.
2. If and only if the probe holds, the idea_085 retrain (the flag as a trained feature) becomes
   worth an A100.
3. If a CV measurement of the cost side is wanted before spending a submission slot, it needs a
   different pool construction: hold out a query's *spectra* while leaving its *structure* in the
   train side of the pool, which would create the train-answer stratum this harness forbids. That
   is a new experiment, not a `_v2` of this one.
