# exp_031 v3 executed review — 2026-10-21

- Author: J · notebook `exp_031_ranker-source-bias_v3__20261021-0219.ipynb` · casmi stamp `b43891baeab6`
  (= main at PR #82) · key fingerprint `2979db353f27` (= exp_004 v3) · Colab T4, tier Better,
  ~15 min end to end (cell 07 ranking 12.6 min), torch 2.11.0+cu130, RDKit 2026.03.3.
- Path B (`external_assets` coconut). Eligibility: competition data under §5; COCONUT CC0 / CC BY 4.0,
  host-cleared 743234; our own exp_027 weights (`casmi26-ranker-a` and `-b`); RDKit BSD-3, PyTorch
  BSD-3. No NIST, no competitor assets. Policy printed in cell 02.
- Hypothesis: on one honest pool the path-A ranker places COCONUT-reachable answers at least 0.020
  MRR@25 **above** the path-B ranker, which would make path B's decoy-only use of COCONUT the thing
  holding class 2 back.
- Execution: 11 cells, in order, counts 1–11, no errors. Cell 04 confirmed both packages agree on the
  10 shared settings; cell 06 honest pool 654,295 structures (external 434,946 / train 219,349), 252 of
  900 queries reachable and all 252 reachable only through COCONUT. Median window 43 structures,
  identical for both arms.
- **Results (cell 09), honest MRR@25:** arm A 0.0877 [0.0724, 0.1044] · arm B 0.1115 [0.0938, 0.1296].
  Per class A 0.1052 / 0.0673 / 0.0906, B 0.1215 / 0.1019 / 0.1111. Coverage 0.280 both arms;
  MRR-given-reach A 0.3132, B 0.3982. **Primary delta (A − B) on the 252 COCONUT-only-reachable
  molecules −0.0850, CI [−0.1185, −0.0524]**, against the +0.020 bar. On all 900, −0.0238
  [−0.0340, −0.0143]; per class −0.0550 (C1) / −0.1348 (C2) / −0.0714 (C3).
- **Verdict: REJECTED**, and in the opposite direction: the path-B ranker is *better* on exactly the
  molecules only COCONUT can answer, most of all on C2. Source bias as a score-costing defect is
  retired; the class-2 wall is coverage or capacity.
- **The mechanism is real, the harm is not (cell 08).** Inside each query's own window arm B scores
  external candidates −0.508 standard deviations below train ones, CI [−0.564, −0.452], n = 760
  windows, while arm A is flat at +0.007 [−0.053, +0.068]. So path-B training did teach a provenance
  discount — but most COCONUT candidates in a window *are* wrong, so the discount is calibration that
  pays, not a bias to repair. The arm that carries the discount is the arm that wins by 0.024
  honest MRR overall, so a source-balanced exp_027 rerun now risks trading a paying calibration for a
  neutral one; it is off the queue unless something else motivates it.
- Head-to-head with exp_032 on identical ground (both runs print report half 27,418 / 9,383 NP,
  300 per class, 900 queries, 252 reachable, same seed and fold): ranker-b **0.1115** · propagation
  **0.1028** · ranker-a 0.0877 · mass-only 0.0538. The two channels are within 0.009 of each other and
  share one coverage ceiling of 0.280, so fusing them can only reorder the same 252 molecules.
- **Gap this run does not close:** idea_083's disagreement column was never added to the notebook, so
  nothing here says whether the two channels fail on the *same* 252 molecules or different ones — the
  number that decides a second lead in exp_028. Both per-molecule reports already exist on Drive
  (`ckpts/exp_031/v3/2729b8480cf59a9e1e15/arm_report.parquet` and exp_032's
  `propagation_report.parquet`); exp_034 joins them.
- Correction to this notebook's own header prose (v1–v3, wrong): "C3 rows are 0 by construction
  (absent from COCONUT by definition)". The C1/C2/C3 labels are exp_004 novelty strata of **train**
  structures, which COCONUT holds — C3 here is scaffold-novel retrieval, and this run measures a
  non-zero C3 in both arms. The final cell's own scope string was already correct at v3; the header
  paragraph was missed. Fixed at v4.
- Caveat on the absolute level: the same query mix as exp_032 (467 `pluskal_ms2`, 433 `gnps`, 5
  `enveda-np-examples`), so 0.1115 is a floor for the test's chemistry, not a forecast (idea_082).
- Notes: 140 of 900 windows have no usable external/train contrast and are dropped from the score gap
  (n = 760). `RUN_SECONDS` is never set in this notebook, so the final cell printed "work unknown";
  cell wall times cover it.
- Next: run exp_034 (channel disagreement) before any second lead in exp_028; exp_011 (matchms
  offline) stays the only thing between the analog channel and a submission.
