# exp_143 v1 — class 2 top-two duel model

Author: J. Reviewed 2026-11-22.

**Hypothesis (idea_206):** for a list whose truth is one of its first two, a duel model on judge scores, window ranks and our own bond-cleavage fragment explanation picks the right one better than the judge's order, so swapping ranks 1 and 2 where p > 0.5 gains report MRR on judge top-two lists.

**Run:** `ckpts/exp_143/v1/20261122-2155`, Colab CPU, casmi code v36 / `51e4ccb`, RDKit 2026.03.3, 19.7 min (plan 10–40). A first attempt stopped at the first file read on a Drive dropout (Errno 103) and wrote nothing usable. Pairs: train 2,117 from 1,227 adaptation molecules; calibration 444 from 148; report 445 from 149. Published `casmi26-duel-v1` (PUBLICATION_REQUESTED; record its integer version before exp_144).

**Report pairs:** AUC 0.971 [0.958, 0.982]; accuracy 0.890 vs judge-only 0.840.

**Swaps on judge top-two lists (p > 0.5; MRR delta over all role molecules):**

| split | present with truth in top two | K | swapped | helped | hurt | MRR delta | precision |
|---|---|---|---|---|---|---|---|
| calibration | 138 / 156 | 10 | 10 | 6 | 1 | +0.0084 | 0.86 |
| calibration | | 25 | 25 | 11 | 5 | +0.0101 | 0.69 |
| calibration | | 50 | 30 | 13 | 8 | +0.0084 | 0.62 |
| report | 132 / 156 | 10 | 10 | 6 | 1 | +0.0084 | 0.86 |
| report | | 25 | 22 | 12 | 4 | +0.0135 | 0.75 |
| report | | 50 | 22 | 12 | 4 | +0.0135 | 0.75 |

**Verdict: DUEL_WORTH_BOARD_READS (pre-registered).** Accuracy +5 points over the judge's order and positive swap gains on both splits. Only 22–30 lists clear p > 0.5, so K 50 adds nothing over K 25. The judge's top two stand in for the 0.481 lists, which come from a stronger ranker with fewer order errors, so the board gain should be smaller. Benchmark C2 is a present-in-pool proxy; C1/C3 not measured (the duel only acts on the top two).

**Next:** exp_144 at K 25 (predicted 0.483, 0.477–0.489) once the Dataset is processed.
