# How our evaluations are set up — 2026-10-21

Written because the question "are these numbers on all our data?" has an answer worth having in
one place. Short version: **no — every bar in this project is set on 900 molecules, which is 9.6%
of the labelled molecules eligible for scoring and 0.33% of the structures in train.** Most of
what is left out is off-limits by design. A meaningful slice is not, and this document says which.

## 1. The two things called "test"

| | what it is | can we score on it? |
| --- | --- | --- |
| **The hidden Kaggle test** | ~1,500 spectra / ~400 molecules, Bruker timsTOF, NP-like, 157–1,159 Da | **No.** No labels. The only signal is the public leaderboard: one number per submission. |
| **Our honest CV** | 900 molecules carved out of train | Yes. Every CV number in `experiments.csv` is this. |

So `0.237` and `0.236` are leaderboard. `0.1115`, `0.1028`, `0.0538` and everything else in the
experiment log are CV, and the two are not on the same footing or the same chemistry.

## 2. The funnel: 274,186 structures → 900 queries

Measured numbers, printed by the exp_031 v3 run (`executed_experiments/exp_031/results.md`):

| stage | structures | why the drop |
| --- | --- | --- |
| train, as loaded | **274,186** (2,505,977 spectra) | — |
| in held-out fold 4, ∩ the packaged ranker's pool | **~54,836** | exp_004 GroupKFold, 5 folds, grouped by canonical key. Folds 0–3 are the ranker's **training data**. (274,186 / 5 = 54,837, so the pool intersection removed almost nothing.) |
| the **report half** | **27,418** | fold 4 is split in half by a seeded shuffle. exp_027 picked its checkpoint on the other half, so scoring there is leakage. |
| ∩ at least one non-`enveda-180` library | **9,383** | `enveda-180` is instrument-matched but drug-like — a deliberate domain-shift exclusion |
| capped at `select_per_class` | **900** (300 × C1/C2/C3) | a tier setting, nothing more — see §6 |

**900 of 9,383 eligible = 9.6%.** The other 8,483 are available, labelled, and unused.

## 3. What the C1/C2/C3 labels actually are

They are **not** the competition's novelty classes. They are exp_004's synthetic strata over train
structures (`notebooks/exp_004_cv-harness_v3.ipynb` cell 06):

- **C1** — held-out spectra, the structure still in the spectral library.
- **C2** — `c2_fraction=0.15` of structures pulled out of the spectral library.
- **C3** — `c3_fraction=0.10` pulled out of the candidate structure set as well, with **Murcko
  scaffold siblings held out too** (`scaffold_holdout=True`), so it is genuine scaffold novelty.

A C3 row is therefore *scaffold-novel retrieval*, not de novo generation, and says nothing about
the competition's class 3 (absent from both PubChem and COCONUT, confirmed by the host). The
`exp_031`/`exp_032` notebooks carried a header line claiming C3 was zero by construction; that was
wrong and was corrected at v3/v4.

The 300-per-class cap also **equalises** the three classes, which is not their natural ratio. That
matters less than it sounds: exp_037 found the reach wall flat across them (0.767 / 0.790 / 0.787).

## 4. The candidate pool

`casmi.pool_cv` builds what it calls the **honest** pool, as distinct from the inflated one every
C2 proxy before 2026-10-18 used.

- **Inflated** (the old blind spot): held-out structures are drawn from the very pool the ranker
  then searches, so the answer is reachable by construction and the CV *cannot* see a coverage
  failure. exp_015's C2 of 0.7387 is a ranking number, not a reach number.
- **Honest** (`deployment_pool` / `restrict_pool`): held-out structures are removed from the train
  side of the pool and survive **only** where COCONUT independently holds them.
  `pool_cv.assert_honest` makes that a runtime check, not a convention.

Measured, exp_031 v3: honest pool **654,295 structures** — 219,349 train + 434,946 external.
Of the 900 queries, **252 are reachable** (coverage 0.280), and all 252 only through COCONUT.
Median candidate window 43 structures at ±10 ppm.

That coverage of 0.280 is why `honest MRR = coverage × MRR-given-reach` and why exp_037's reach
wall is 0.781: three quarters of the budget is molecules the pool never offered.

## 5. The library mix, and why it is the known weakness

The 900 molecules carry 1,448 (molecule, library) rows — a molecule averages 1.6 libraries, so the
per-library table below counts a molecule once per library it appears in and the column does not
sum to 900. Counts from exp_037:

| library | molecules | hit rate | MRR |
| --- | --- | --- | --- |
| pluskal_ms2 | 467 | 0.141 | 0.065 |
| gnps | 433 | 0.303 | 0.164 |
| riken | 154 | 0.532 | 0.261 |
| mona | 105 | 0.571 | 0.298 |
| spectraverse | 88 | 0.330 | 0.180 |
| massbank | 77 | 0.532 | 0.304 |
| msdial | 77 | 0.519 | 0.277 |
| drug_plus | 23 | 0.478 | 0.219 |
| enveda-180 | 15 | 0.000 | 0.000 |
| **enveda-np-examples** | **5** | 0.600 | 0.311 |
| masaryk | 4 | 0.750 | 0.500 |

**`enveda-np-examples` is the only library matching the test's instrument and chemistry, and it
contributes five molecules.** Meanwhile `pluskal_ms2` and `gnps` are 900 of the 1,448 rows. Every
bar in this project is therefore set on chemistry the hidden test does not contain — which is
exactly why exp_030 forecast 0.19 against a 0.237 leaderboard. idea_082 (`library_floor`) exists
to steer the mix and is **built but switched off**, pending the decision noted in §9 of
`PROJECT_STATE.md`.

(`enveda-180` appears despite being excluded because the exclusion is per *molecule*: a molecule
is kept if it has any spectrum outside `enveda-180`, and its `enveda-180` spectra come along.)

## 6. What using more would cost, and what it would buy

The cap is `CONFIG['select_per_class']`, and **tier `Best` already sets it to effectively infinity**
(`best_overrides: {'select_per_class': 10**9}`). Running the full report half is a config change,
not new code.

Cost, extrapolating from measured runtimes at 900 molecules:

| run | measured at 900 | at 9,383 |
| --- | --- | --- |
| exp_031 ranking cell (T4) | 12.6 min | **~2.2 h** |
| exp_032 propagation (1.7 s/mol) | 25 min | **~4.4 h** |
| exp_037 rank histogram | 2.0 min | seconds (reads saved ranks) |

**What it buys: precision, by about 3.2× (√10.4).** Concretely, exp_034's oracle gate came in at
+0.0241 with CI [0.0169, 0.0320] against a +0.020 bar — INCONCLUSIVE purely because the interval
straddled it. At 9,383 that interval would be roughly ±0.002 and the question would have been
settled. exp_037's re-ranking headroom interval would narrow from 0.035 wide to about 0.011.

**What it does not buy: representativeness.** The cap is applied uniformly inside each class, so
scaling up keeps the same pluskal/gnps-dominated mix. A tighter interval around a number set on
the wrong chemistry is a more confident wrong answer, not a better one. And the scarcity is
structural: `enveda-np-examples` has 250 compounds in all, of which roughly a fifth land in fold 4
and half of those in the report half — perhaps 25 molecules even at full scale. No amount of
scaling makes the golden library thick enough to carry a bar on its own.

So the two fixes are independent and should not be confused:

- **More molecules** (tier `Best`) → tighter intervals. Cheap, ~2–5 GPU-hours, no new code.
- **idea_082's `library_floor`** → a mix closer to the test's chemistry. Also built, also off,
  and it breaks comparability with exp_031 v3 / exp_032 v2 when switched on.

## 7. What is genuinely off-limits

Not laziness, and not recoverable without retraining:

- **Folds 0–3 (~219k structures)** — the ranker's training data.
- **The selection half of fold 4 (~27,418)** — exp_027 chose its checkpoint there. Scoring on it
  would be leakage, and `assert_honest` plus an explicit assertion in exp_031 cell 05 refuse it.
- **`enveda-180`-only molecules** — excluded on purpose as a domain shift.

A CV over all 274,186 structures would mean retraining the ranker per fold. That is a real
experiment, not a config change, and nothing currently queued needs it.
