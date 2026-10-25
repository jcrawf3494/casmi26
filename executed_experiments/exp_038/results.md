# exp_038 — The pool-failure router: predicting which molecules train + COCONUT will fail (idea_090)
- Author: J
- Notebook: exp_038_pool-failure-router_v1__20261024-0222.ipynb
- Run 2026-10-24, Colab CPU, wall time **2.4 min** (header estimate ~15 min); tier Better
- Code 12dabedf7f71; key fingerprint 2979db353f27; artifacts `ckpts/exp_038/v1/fdb920db17d0f5cdf9cc`
- Eligibility: competition train table (§5 exemption); COCONUT CC0 / CC BY 4.0, host-cleared 743234,
  read as keys through our own packaged pool; our exp_027 pool frame (structures/masses/source, no
  weights); no NIST, no competitor assets.

## Hypothesis
A logistic router on deployable query-spectrum features predicts pool failure (answer absent from
train + COCONUT) at precision >= 0.70, recall >= 0.30 and lift >= 1.8 over the base rate **on a
held-out library**, beating a within-library permutation null, so lead slots can be handed to a
generator for the molecules it flags.

## Numbers as printed
- Panel (cell 04): 3,963 molecules over 11 libraries, 241 dropped for crossing >1 library; 3,722
  single-library molecules used; overall pool-failure rate 0.5172. Per-library base rate spans
  `enveda-180` 1.000 to `enveda-np-examples` 0.013.
- Primary arm (cell 06), held out `pluskal_ms2` + `gnps`: trained on 2,950 (base rate 0.450),
  evaluated on 772 (base rate 0.773). **Precision 0.882 CI [0.831, 0.920] at recall 0.30,
  lift 1.14x, flagged 0.26, net LB at g3=0.2 +0.0345.** Permutation null mean 0.776, p95 0.818.
- Leave-one-library-out (cell 07): precision tracks the held-out library's own base rate
  (Spearman 0.955 over the 11 rows). `net` is positive only where pool failure is already the
  majority — `enveda-180` +0.060, `pluskal_ms2` +0.048, `spectraverse` +0.023, `gnps` +0.018,
  `drug_plus` +0.008 — and negative on the six low-base-rate libraries, worst on
  `enveda-np-examples` (precision 0.028, net -0.086, 2 positives in 156).
- Feature deployability (cell 05): all 8 features kept; nothing was dropped as constant.

## Verdict
**INCONCLUSIVE** by the pre-registered gate, and the binding term is **lift**, not precision.
The precision interval's lower bound 0.831 clears the 0.70 bar and the precision beats the null's
p95, but lift 1.14x is far under the 1.8 bar, and the gate needs all four. KILL is reserved for an
interval entirely under the bar, which this is not.

The number that decides the handover is precision against `0.389 / (g3 + 0.389)` — 0.660 at the
plan's g3=0.2. The router clears it only on libraries whose base rate is already above ~0.65, i.e.
where flagging everything does nearly as well. On the project's one NP-like library it is actively
harmful. There is still no NP-like pool-failing set to measure on, which is the caveat the notebook
header named before the run.

## Decision this drives
Do not hand lead slots to a generator on this router. The class-3 track stays capped at the 1.9%
tail (exp_037, idea_100) until a router shows **within-library** lift, which is the measurement
this run shows is missing.

## Next action
Record the within-library requirement (idea_103) and leave the class-3 track parked; the C2 pool
work exp_041's POOL verdict favours is the better use of the next runs.
