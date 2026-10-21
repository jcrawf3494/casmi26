# CASMI 2026 — PROJECT STATE

## Two paths — 2026-10-18 (J)
- **External-data hold lifted as a second path** (Decisions 2026-10-18, rules §0.8). **Path A**: competition data only, pushed to the extreme — a generation engine aimed at C2 and C3 together (class-2 structures are never in train, so path A reaches them only by generating them). **Path B**: external data, starting with COCONUT — a retrieval engine for C2 that also gives generation better building blocks. Both feed one fused 25-slot list. Plan: [docs/TWO_PATH_PLAN_2026-10-18.md](docs/TWO_PATH_PLAN_2026-10-18.md).
- **Built (not run):** `casmi.external_pool` with `check_external_policy` (every notebook from here on sets `CONFIG['external_data']`); `notebooks/exp_005_candidate-db_v2.ipynb` — COCONUT pool keyed by the metric's own key, structure coverage per train library (pre-registered 80% bar on enveda-np-examples), slate density vs train-only and union pools, packaged for a private Kaggle Dataset `casmi26-coconut-pool`. Colab CPU High-RAM, ~1–2 h.
- **Built (not run), the §3 repair:** `casmi.pool_cv` + `notebooks/exp_029_honest-pool-cv_v2.ipynb` (Colab T4, path B). The deployment pool is train minus the held-out fold **plus COCONUT exactly as it is**, so a held-out structure is reachable only where COCONUT happens to hold it; `pool_cv.assert_honest` refuses to evaluate a pool the holdout leaked into. It reports coverage (Wilson), MRR given reach, their product as the honest C2, and the overstatement against exp_027's inflated pool on the same queries. Pre-registered bar: honest C2 >= 0.20, unchanged since before any coverage number was seen. This is the first C2 number of ours that can see a coverage failure. **v2 (2026-10-19):** queries come from the NP libraries only and are reported per library, because exp_005 v2 found COCONUT covers 0.983 of enveda-np-examples but 0.091 of all train structures (enveda-180's drug-like chemistry gets almost no hits, idea_081); measuring over all of train would score chemistry the test set does not contain. Fold 4's two halves are still exp_027's exactly.
- **Built (not run), shared by both paths:** `casmi.ranker_prod` + `notebooks/exp_027_production-ranker.ipynb` (Colab A100; trains the exp_015 two-view ranker on all train but one held-out fold, decoys from the deployment pool, exports `casmi26-ranker-a` or `-b` only when it beats mass ordering by ≥0.020 C2) and `notebooks/exp_028_fused-submission.ipynb` (Kaggle offline; exp_002 v7 Layer A + the ranker under confidence-gated fusion; refuses a ranker Dataset from the other path). Their two LB scores are the idea_075 component-ablation probes against Layer A's 0.149.
- **Defect found while building:** exp_014/015/016 CONFIGs carry `'[M+Cl]-': (-34.969402, 1)`, the wrong sign, so chloride-adduct queries sat ~70 Da from their own structure and never found their window. Chloride is rare (exp_003: 2 spectra in np-examples), so the recorded numbers move little; `ranker_prod.ADDUCT_SHIFTS` has the correct sign and covers all 12 adducts seen.
- **exp_027 path A done (SUPPORTED, 2026-10-18)** — upload `casmi26-ranker-a`, then exp_028 path A.
- **exp_030 ran (2026-10-20): REJECTED, keep exp_028 v1's gate (τ 0.7, leads 3/3) for path B.** Best calibrated gate (τ 0.7, leads 1/5) gains +0.0013 CI [0.0004, 0.0022] weighted MRR@25 on the report half, under the 0.005 bar. τ 0.7 already separates the CV scenarios (87% of in-library rows to Layer A, 7% of not-in-library). Weighted CV 0.189 vs 0.142 for Layer A alone, which matches Layer A's LB 0.148/0.149, so predicted path-B LB ≈ 0.19. Honest-pool ranker MRR on class-2 stand-ins is only ~0.10–0.11 (exp_029 v2 should split coverage from ranking). Test routing (100%) is the visible-test enveda-180 artefact. [results](executed_experiments/exp_030/results.md).
- **exp_028 path A scored 0.148 (sub-1019-1, 2026-10-19): REJECTED, no gain by construction.** The τ 0.7 gate routed 400/400 molecules to Layer A, and the path-A ranker pool holds only train structures Layer A already reaches. Calibrate τ on CV before exp_028 path B.
- **exp_028 path B scored 0.237 (sub-1020-1, 2026-10-20): SUPPORTED, new best (was 0.149).** Same gate (400/400 routed to Layer A), so the +0.088 came from ranker picks at ranks 4+ on the train ∪ COCONUT pool. Next: LB probe with the ranker leading (`fusion_tau=1.01`).
- **Ranker-first probe scored 0.215 (sub-1020-2): REJECTED**, −0.022 vs 0.237. Keep Layer A first; next probe Layer A #1 only, then the ranker (`fusion_tau=0.0, fusion_lead_a=1`).
- **Alternating probe scored 0.218 (sub-1020-3): REJECTED.** All three path-B orders scored: Layer A top 3 first 0.237 (best), alternating 0.218, ranker first 0.215. Layer A wins ranks 1–3.
- **exp_033 ran (2026-10-20): REJECTED, PubChem NP slice not worth packaging.** NP-library coverage gain over COCONUT 0.0022, CI [0.0019, 0.0025], vs the 0.03 bar. Only 6 of 936 SID-Map depositors matched (NPAtlas, BioCyc and 4 labs); LOTUS, NPASS and KNApSAcK are not depositors. 38,458 of the slice's 42,739 keys are already in COCONUT and 4,076 are slice-only, with a median of 0 in a ±10 ppm window. COCONUT already holds the NP databases, so the reach left is non-NP chemistry, which is PubChem-whole density. `casmi26-pubchem-np` was not uploaded. Key reuse by standard InChIKey14 agrees 0.9985 and is a cheap path for any future pool. [results](executed_experiments/exp_033/results.md).
- **exp_027 path B done (SUPPORTED, 2026-10-19)** — C2 0.526 vs mass-only 0.150 on the 704k train ∪ COCONUT pool. Upload `casmi26-ranker-b`, then exp_029 v2 and exp_028 path B. Caveat: COCONUT structures were only ever decoys, so exp_029 is what shows whether COCONUT-only answers rank.
- **exp_005 v2 ran (2026-10-19): SUPPORTED, `casmi26-coconut-pool` packaged on Drive.** COCONUT holds 236/240 enveda-np-examples structures (0.983, Wilson [0.958, 0.994]) vs the 0.80 bar, so path B starts on COCONUT alone and no PubChem slice is needed yet. Pool 454,845 metric keys (150–1,200 Da). All-train coverage is 0.091 because enveda-180 (drug-like) is 0.0003 (idea_081). np-examples ±10 ppm median slate grows 13 (train) → 59 (union). 232 min on Colab CPU (cell 05: 55 structures/s). Next: exp_027 path B (reads the Drive package), exp_029, and upload `casmi26-coconut-pool` as a private Kaggle Dataset. [results](executed_experiments/exp_005/results.md).
- **Run order:** path A exp_024 + exp_025 (CPU, in parallel), exp_026 (A100); path B exp_005 v2 (CPU). Then exp_027 twice (`external_data` False, then True after exp_005 v2 is uploaded), at the default `candidate_ppm` 10 (exp_024 REJECTED widening to 20); then exp_028 once per path on Kaggle. **Next build:** the honest pool CV (structures held out of the pool).
- **exp_026 ran (2026-10-18): INCONCLUSIVE, no useful gain.** Masked-peak pretraining moved C2 MRR@25 by +0.0053, CI [−0.012, 0.023] against a 0.020 bar (seeds +0.009/+0.013/−0.006); probabilities flat. SSL init not adopted. exp_027 does not consume it, so path A proceeds unchanged. [results](executed_experiments/exp_026/results.md).
- **Open:** DreaMS checkpoint (idea_076) is external pretrained weights — not used until J says so.

- **Built (not run), 2026-10-20 — two aggressive probes (J, "we need to be a little more aggressive"):**
  **`casmi.source_bias` + `notebooks/exp_031_ranker-source-bias_v3.ipynb`** (Colab T4, path B) scores exp_029's honest pool with the path-A ranker and the path-B ranker, one pool, one query set, one config, so the only difference is the weights. It tests the hazard exp_027 path B recorded: COCONUT structures were only ever decoys, so the ranker may discount a candidate for its provenance. Primary gate = paired A-minus-B MRR@25 on the molecules reachable only through COCONUT, pre-registered bar +0.020; cell 08 also reads the mechanism directly as the standardised score gap between external and train candidates inside each window. SUPPORTED means one exp_027 rerun with source-balanced decoys.
  **`casmi.analog_pool` + `notebooks/exp_032_analog-union-pool_v3.ipynb`** (Colab CPU High-RAM, path B) runs exp_014's propagation channel against the train ∪ COCONUT pool on the same honest split, with every held-out structure removed from the analog library as well as from the pool. The channel is source-blind, so its number needs no bias caveat; pre-registered bar +0.020 paired against mass-only ordering on the honest pool. Cell 09 also projects the per-molecule cost onto ~1,500 test spectra against the 9 h Kaggle budget, which is this channel's real risk. Fingerprints are built only for the union of the queries' windows, not the whole 704k pool.

- **Final-cell defect, found in a live run (J, 2026-10-20).** exp_032's v1 LOG & ARCHIVE cell sat for ~8 hours after the run finished. Two causes, both in the repo's standard final cell: `os.sync()` flushes every dirty buffer on the machine, so a Drive FUSE mount that has gone unresponsive blocks it in a kernel call Python cannot interrupt, and `_message.blocking_request('get_ipynb')`'s 30 s timeout only holds while the browser tab answers. Nothing was lost: cells 08 and 09 had already written the metrics, the verdict and the per-molecule rows. exp_031 and exp_032 are now **v2** — results print before anything is written, `results.md` lands on the VM first, and the Drive write and the notebook archive each run in a daemon thread joined with a timeout (`drive_timeout_s`, `archive_timeout_s`), with `os.fsync` on the one file written in place of `os.sync()`. No measurement cell changed, so a v1 run needs no re-run. **The same v1 pattern is still in every other notebook in `notebooks/`** and is worth the same repair the next time each is touched.

- **exp_032 v2 ran (2026-10-20): SUPPORTED — the analog channel is a real second Layer B channel.** On the honest train ∪ COCONUT pool (654,295 structures, the held-out fold removed from the pool *and* from the analog library) propagation scores honest MRR@25 **0.1028** against mass-only **0.0538** on the same slate: paired gain **+0.0490, CI [0.0360, 0.0622]**, n=900, against the +0.020 bar. Per class 0.1160 / 0.0879 / 0.1045 (C1/C2/C3). It is the only Layer B channel that is source-blind, so exp_027's path-B provenance hazard cannot apply to it. **Runtime is not the blocker:** 1.7 s a molecule → 0.17 h projected for ~1,500 test spectra against the 9 h budget, with the screening index prebuilt. **matchms offline is** — the channel needs `ModifiedCosineGreedy` with internet disabled and `casmi26-wheels` was never asked to carry it, so exp_011 is back on the critical path (idea_084). Reach, not ranking, is the ceiling: 0.280 coverage × 0.3671 MRR-given-reach, and exp_033 has since rejected the PubChem NP slice that would have raised it. Two corrections the run forced: the C1/C2/C3 labels are exp_004 novelty strata of **train** structures, which COCONUT holds, so **C3 0.1045 is scaffold-novel retrieval, not de novo reach** (the notebooks' old scope line claiming C3 is 0 by construction was wrong, fixed at v3 in both exp_031 and exp_032); and the honest-CV query mix is dominated by `pluskal_ms2` and `gnps` at coverage 0.176 / 0.370 while `enveda-np-examples` contributes 5 molecules, so 0.1028 is a floor for the test's chemistry (idea_082), the same way exp_030's 0.19 undershot the 0.237 LB. [results](executed_experiments/exp_032/results.md). Next: exp_031 v3 on the same split, with the per-channel disagreement measured in the same run (idea_083), before any second lead goes into exp_028.

- **exp_031 v3 ran (2026-10-21): REJECTED, and in the opposite direction — source bias is retired.** On the same honest pool and the same 900 queries as exp_032, the paired delta (path-A minus path-B weights) on the 252 COCONUT-only-reachable molecules is **-0.0850, CI [-0.1185, -0.0524]** against a +0.020 bar: the path-B ranker places COCONUT-only answers *higher* than the path-A ranker, by most on C2 (-0.1348). Honest MRR@25 arm A 0.0877 vs arm B **0.1115** at coverage 0.280. The mechanism the hypothesis named is real and harmless — arm B scores external candidates **-0.508 sd** below train ones in the same window (CI [-0.564, -0.452], n=760 windows) while arm A is flat at +0.007 [-0.053, +0.068], and the arm carrying that discount is the arm that wins, because most external candidates in a window *are* wrong. **No source-balanced exp_027 rerun**, and the class-2 wall is coverage or capacity. The discount is now an idea instead (idea_085: hand the ranker the source flag explicitly). Head-to-head on the identical 900 queries and 252 reachable molecules: ranker-b 0.1115 · propagation 0.1028 · ranker-a 0.0877 · mass-only 0.0538, under one shared coverage ceiling of 0.280. Review: `executed_experiments/exp_031/results.md`.
- **Gap I own (2026-10-21):** idea_083 said the channel-disagreement column would ride along in exp_031, and I did not build it into the notebook, so after the run nothing still says whether the two channels miss the *same* molecules — the number a second lead in exp_028 turns on. It needs no scoring: both runs saved per-molecule reciprocal ranks (`ckpts/exp_031/v3/2729b8480cf59a9e1e15/arm_report.parquet` and `ckpts/exp_032/v2/36a0e44334b7e1055116/propagation_report.parquet`). **Built (not run): `casmi.channel_mix` + `notebooks/exp_034_channel-disagreement.ipynb`** — a join, Colab CPU ~2 min, which prints each channel's unique hits and gates on the **oracle** (per molecule the better of the two reciprocal ranks) minus the better single channel against the +0.020 bar. The oracle is an upper bound, so below the bar fusion is settled without building a rule.
- **exp_028 v2 built (2026-10-21): the analog channel reaches a submission notebook for the first time.** `notebooks/exp_028_fused-submission_v2.ipynb` adds exp_032's propagation as a third channel behind Layer A and the ranker, with **one switch, `CONFIG['analog_mode']`** (`'off'` = v1 slot for slot, `'tail'` = the deployed mode, `'shared'` = analog joins the alternation). New cells 09 (analog library over the FULL train library — no fold is held out on the hidden test, so a class-1 molecule finds its own spectrum first) and 10 (propagate, budget-guarded: past `budget_target_h` the channel stops and the remaining molecules keep v1's list). matchms installs offline in cell 02 from `casmi26-matchms-wheels` under a constraints file that holds numpy/pandas/torch/rdkit at their already-imported versions. Two new helpers, `casmi.ranker_prod.fuse_channels` and `casmi.analog_pool.deployment_library`, both tested. The settled fusion order is untouched: Layer A's top 3 still lead.
- **exp_037 built (2026-10-21, not run): the diagnostic that should be read before any other ranking experiment (idea_091).** `casmi.rank_profile` + `notebooks/exp_037_rank-histogram.ipynb`. Colab CPU, ~2 min, no model, no scoring, nothing new attached. **The gap it closes:** the project reports MRR and coverage, and neither separates "we rank badly" from "we rarely reach". An MRR of 0.11 is equally consistent with finding 11% of answers and always ranking them first, and with finding 40% and burying them around rank 4 — and those two worlds call for opposite work. **The decomposition is an identity, not an estimate.** Let `h` be the share of molecules with a hit anywhere in the 25; reorder every list perfectly and each hit moves to rank 1, so MRR becomes exactly `h`. Hence `1 = (1 − h) + (h − MRR) + MRR`: the wall no re-ranking can cross, the headroom perfect re-ranking would reach, and what we already hold — three numbers on one budget. **It is free because `rank = 1/rr` exactly** and exp_031 v3's `arm_report.parquet` and exp_032 v2's `propagation_report.parquet` already hold per-molecule reciprocal ranks on Drive. It profiles all three channels (ranker-b, ranker-a, propagation) on the same molecules, prints the share of *score* each rank band carries as well as the share of molecules, and cuts by novelty class and by spectrum library. **Consequence either way, pre-registered:** RANKING means exp_035 and exp_036 are aimed at a real target and idea_093 (train on the metric, over the deployment window) becomes the A100 worth spending; REACH means every queued ranking experiment is aimed at a term too small to pay for it, and the effort belongs in coverage and in C3 generation. Caveat: these are honest-CV numbers on the idea_082 query mix, so the *levels* are floors — the ranking-versus-reach *split* is the more robust reading, because both terms move with coverage together.
- **exp_034 v2 ran (2026-10-21): the per-library split gives no case for more analog slots, and the headline library proves nothing.** `enveda-np-examples` shows only-analog 0 of 5 — but at the overall 1.8% unique rate P(0 in 5) = 0.91, so **five molecules cannot establish anything either way**, and the run's summary line ('0.000 vs 0.018 over every library — the headline library is the one whose chemistry the test shares') reads as a finding when it is small-n noise. Do not cite it as evidence propagation fails on test chemistry. **The real signal in the table is that the unique-analog rate tracks coverage, not NP-ness:** msdial 0.052 (coverage 0.78) · mona 0.048 (0.81) · riken 0.039 (0.76) · massbank 0.026 (0.68) against gnps 0.0115 (0.37) and pluskal_ms2 0.0064 (0.18). Propagation's unique hits land where the pool already reaches the answer, so the channel buys **ranking on reachable molecules, not reach** — the same constraint exp_032 (coverage 0.280) and exp_033 (NP slice rejected) named. **Consequence for exp_028: keep `analog_slots` where it is and do not raise it.** One correction to how that was first written here: "the channel earns slots when reach improves" reads the CV's 0.280 coverage as the test's, and it is not. Class 2 is *by definition* in PubChem/COCONUT, and COCONUT holds 0.983 of `enveda-np-examples` chemistry, so **reach on the hidden test is probably high and ranking is what binds there** — the 0.280 is the `pluskal_ms2`/`gnps` mix (idea_082). That cuts both ways for this channel: its unique rate *rises* with coverage (0.039–0.052 at coverage 0.76–0.81), so on test-like chemistry it is likely worth more than the 1% headline, not less. It still does not earn lead slots — it loses to the ranker in every class and ~5% of C2 at a tail rank is worth ~0.001 MRR — but the reason is that it is dominated, not that reach is missing. The open reach question is class-2 molecules in PubChem but not COCONUT, which nothing has measured. The cheapest next submission is `analog_mode='off'`, which reproduces the 0.237 path exactly and needs no matchms Dataset, because a change confined to slots 21–25 is worth at most ~0.002 MRR and would spend a submission on an unmeasurable probe.
- **Defect, mine (2026-10-21): exp_028 v2 could not start.** J's first Kaggle run died in cell 01 on the notebook's own `assert CONFIG['analog_mode'] in ('off', 'shared', 'late')` with the shipped default `'tail'`. The mode was called `'late'` (with an `analog_late_from` index) in my first draft; renaming it to a reserved count updated the CONFIG value and `casmi.ranker_prod` but not the assertion's literal. `'tail'` was correct everywhere downstream, so one line was the whole bug. **Fixed at v3:** cell 01 imports `ANALOG_MODES` from `casmi.ranker_prod` rather than repeating the tuple — the same one-source rule already used for `adduct_shifts`. **Why nothing caught it:** the precheck only parses cells and no test executed one, so a CONFIG that fails its own assert reached a submission. `tests/test_fuse_channels.py` now execs cell 01 of every exp_028 notebook and runs the shipped mode through `fuse_channels`; reverting the fix makes it fail with J's exact traceback. Lesson: a literal repeated between a notebook and `src/casmi/` is a defect waiting for a rename, and a notebook assertion is only tested if something runs it.
- **Set from exp_034 (run 2026-10-21, INCONCLUSIVE): `analog_mode='tail'`, `analog_slots=5`.** The oracle ceiling on fusing the two Layer B channels is **+0.0241, CI [0.0169, 0.0320]** — straddling the +0.020 bar — and the complementarity under it is thin: ranker 197 hits, propagation 183, **both 174**, so only **9 of 900 molecules (1%)** are analog-only (3 per class), and propagation trails the ranker in every class (worst C2, 0.0879 vs 0.1019). Over half the ceiling is re-ordering molecules both channels already hit, which needs per-molecule knowledge of which one is right. Priced against the three order probes (a worse slot order cost 0.019–0.022 of leaderboard, versus ~0.0006 for nine unique molecules at a tail rank), the channel rides along and never leads. **`analog_slots` is the whole lever, and 0 is not a usable "ride along" setting:** v1 filled **400/400 molecules to all 25 slots**, so appending the analog list without reserving slots places nothing at all and spends ~11 min of Kaggle budget for no change to `submission.csv`. 5 reserves slots 21–25, misses in every run so far; 0 is kept as the exact-v1 escape hatch. Re-read the 1% when exp_034 v2 (PR #85) splits it per library: it was measured on a mix with five `enveda-np-examples` molecules while propagation scored 0.24–0.29 on the NP-ish libraries (idea_082). **Reconciles with the exp_034 review below**, which says "append the analog list last, filling only slots the other two leave empty": that is this setting at `analog_slots=0`, and because the other two always fill all 25 it places nothing, so the notebook spends the reserved count instead and J picks the number. On the same note, matchms is only off the critical path while `analog_slots=0` or `analog_mode='off'`; at 5 the submission needs `casmi26-matchms-wheels` attached.
- **Documentation defect, mine (2026-10-21):** exp_031's v3 changelog claimed the "C3 is 0 by construction" scope correction, but only the final cell's scope string was fixed; the header prose still carried the wrong line and the run printed it in its own report. Fixed at v4. Lesson: when a correction touches both the header and a generated string, grep the notebook for the old sentence instead of trusting the patch.

- **exp_034 v1 ran (2026-10-21): INCONCLUSIVE at the gate, decisive in practice — propagation gets NO lead slots in exp_028.** The join of exp_031 v3's and exp_032 v2's per-molecule reports (same 900 queries, identity checked molecule for molecule) gives hits of ranker 197 · analog 183 · **both 174 · only-ranker 23 · only-analog 9** · neither 694. Means: ranker 0.1115 · analog 0.1028 · mass-only 0.0538 · oracle 0.1356. Oracle minus ranker **+0.0241, CI [0.0169, 0.0320]** straddles the +0.020 bar, so the gate cannot call it — but at most 9 of the 21.7 RR points the oracle gains are molecules propagation alone finds, so **≥58% of the ceiling is per-molecule re-ordering no implementable rule can do**. Propagation adds 1.0% of the query set and loses to the ranker on every class, worst on C2 (0.0879 vs 0.1019). **Submission setting: keep τ 0.7 / lead_a 3 / lead_ranker 3 and append the analog list last**, filling only slots the other two leave empty after dedupe; interleaving spends slots worth 0.019–0.022 on the leaderboard (exp_028's own order runs) against ~0.0006 honest MRR of unique value. **matchms offline (exp_011 / idea_084) comes off the critical path again** — nothing on the leaderboard path needs it until the channel earns slots. Review: `executed_experiments/exp_034/results.md`.
- **One thing could reopen that decision (idea_086, built at exp_034 v2, not run):** the unique-hit rate is measured over a query mix of 467 `pluskal_ms2` and 433 `gnps` against 5 `enveda-np-examples`, and exp_032 showed propagation reaching 0.24–0.29 on the NP-ish libraries against 0.065 on pluskal_ms2. If the 9 unique molecules concentrate in the chemistry the test actually has, the channel is worth more than 1%. v2 adds a per-library table over the same `mix_report.parquet`: Colab CPU, ~2 min, no new computation.

## Class-3 track opened — 2026-10-21 (J: build both tracks in parallel, be bolder)
- **Scouting report and costed plan: [docs/C3_GENERATION_PLAN_2026-10-21.md](docs/C3_GENERATION_PLAN_2026-10-21.md).** Nothing run; the deliverable is a plan with pre-registered gates. The C2 ranking track (idea_082 → idea_080 → idea_077 → idea_085) stays with the analog-channel thread.
- **The finding that drives it is slot arithmetic, not a model.** With p 16/45/39, m1 0.9306 and LB 0.237 (⇒ implied m2 0.196), a generated block appended to the TAIL is capped by the slot: slots 11–25 give m3 = 0.059 per unit recall under flat ordering, so **40% generation recall in the tail is worth +0.009 LB and perfect recall there cannot reach m3 0.10.** The +0.039 J is aiming at needs generated candidates in **lead** slots, so **a class-3 router is a prerequisite, not a refinement** (PR #88's idea_090, which the metric-scouting thread reached independently). Handover pays when π·g3 > (1−π)·0.389, where 0.389 is the average retrieval RR of a non-class-3 molecule: at g3 0.30 that needs π > 0.564, at g3 0.20 π > 0.660. Two pre-registered gates for the whole track: **router π ≥ 0.70 at recall ≥ 0.30** (base rate 0.39) and **generator g3 ≥ 0.20** (MRR@3 on genuinely-absent structures).
- **exp_020's 8/100 is a floor on a defect, not a measurement of one-step reach.** The audit reproduced it: at `max_raw=256` the enumerator returned 264 atom-edit candidates and **zero** mass-compatible proposals where complete enumeration returned 314 and **28**, because early stopping fires before the bond-edit loop and before mass filtering. `exp_020_analog-graph-edits_v2.ipynb` carries the repair and has never been run, so it is the cheapest evidence on the track. **exp_019 failed at the decoder, not the conditioning** — oracle proposal recall 0.02 with *ground-truth* fingerprints — which is why a learned generator is not the first move.
- **Order recommended: stage 0 `exp_020_v2` as written (CPU, ~30 min) → stage 1 exp_035 router (CPU ~1 h + one LB slot) → stage 2 exp_036 virtual pool scored by `casmi26-ranker-b` unchanged (idea_087) → stage 4 exp_028 v4 deployment.** Stage 3 (competition-only forward model as a search objective, idea_090) runs only if stage 2 misses on scoring rather than reach. Stages 0–2 land inside three weeks of the 8 to 14 December.
- **Five ideas registered as 093–097:** idea_093 (reuse the trained ranker — class 3 is a reach problem, not a new modelling problem), idea_094 (peak→substructure then formula-constrained reassembly), idea_095 (forward model as a *search objective*, not idea_072's reranker), idea_096 (transductive seeds — test molecules are biosynthetic relatives of each other, uses the test input only), idea_097 (dedupe enumerators on the metric key: stereo is stripped before matching, so a 6-stereocentre skeleton is one key, not 64 — the one structural fact favouring generation, and a live hypothesis about exp_019's failure).
- **ID collision with PR #88, resolved by merging rather than renaming.** The metric-scouting thread opened PR #88 minutes earlier and took 087–090. Its **idea_090 is the same router this track needs** — both threads reached it independently — so no duplicate row was created and the slot arithmetic above is recorded against theirs as the bar it must hit. Its **idea_087** (fingerprint the tautomer-canonical structure, not the stored SMILES) is a **prerequisite for stage 2**, not an independent cleanup: a generator has no reason to emit the tautomer the ranker learned. **One correction to that thread's reading:** "tail slots are nearly free, a far lower bar than exp_019/exp_020 were judged against" is right about the *cost* and wrong about the bar — cost ~0 and value ≤ 0.059 per unit recall hold at once, so a generator shipped into the tail is safe and nearly worthless.
- **Router has standalone value before any generator exists:** exp_028's three order probes spanned 0.019–0.022 LB on a *global* order, so a per-molecule lead-order choice is a one-slot probe that validates the router against the hidden test with no generation at all.
- **Assumptions on the record:** 16/45/39 is an unverified forum figure and every magnitude scales with p3 (the router-before-generator ordering does not); m2 0.196 is implied from the LB, not measured; the class-3 honest holdout (remove a structure from train *and* COCONUT) is the exp_029/031/032 construction and probably flatters reach, because ours is absent by deletion and a real class-3 molecule is absent because nobody has isolated it.

## GitHub review and proposed next steps — 2026-10-17
- Target remains **0.650 MRR@25**, recorded public LB **0.149**. Reviewed main `74788e3` and the subsequent PR 62 merge `0b33d98`. Full findings and follow-up: [GitHub review](docs/GITHUB_REVIEW_2026-10-17.md).
- PR 62 changes roadmap/ideas only. Outstanding source-review findings: exp_025 uses a continuous ±1-H mass allowance and selects its filter threshold on report data; exp_026 hides multiple peaks with indistinguishable mask tokens; exp_018/019 v2 do not consume exp_017 v3 artifacts. These are proposed fixes, not completed repairs or new results.
- Treat 16/45/39 as an unverified scenario. LB/C1-proxy division and component submissions do not identify hidden class shares without additional assumptions. Distinguish proposal recall from MRR; do not extrapolate exp_016's synthetic density slope into an external-pool score forecast. The review proposes revising idea_075 into component-ablation/transfer probes.
- Recommended order: exp_024; repair exp_025/026; connect the exp_017-v3 formula/decoder pipeline; run corrected graph-edit and decoder diagnostics; validate calibration-selected fusion and then an offline submission. Existing ideas cover this work; no new IDs reserved.
- Eligibility clauses still conflict across project files. The external-database hold and competitor-artifact prohibition remain unchanged. No training, new test-suite run, external asset adoption or submission was performed in this review.
- J authorized publication of this documentation review on a dedicated branch and PR. Existing local edits are preserved; no agent merge is authorized.

> Single source of truth. Update at the end of every working session. Upload to the Claude Project knowledge (or paste at session start) so the assistant is always current.

> Last updated: 2026-10-16 (exp_017 v3, exp_020 v2, exp_021 v3 setup repairs; competition reruns pending)

---

## Latest implementation — 2026-10-16
- Based on merged main `e877a39`, branch `codex/repair-experiment-design`. Working notebooks renamed to exp_017 v3, exp_020 v2 and exp_021 v3; executed uploads/Drive archives unchanged. The previous review and its corrections are carried into the result ledgers. No new competition run or LB result is claimed.
- **exp_020:** every supported local edit is enumerated before mass filtering and a globally ranked proposal cap; raw caps now fail explicitly. Run identity includes source code, full CONFIG and SHA256 input contents. Cached query identities and signature metadata are checked. Per-query diagnostics distinguish missing mass, retrieved analog count, raw edits by type, mass survival, pre-cap reachability and final recall. Repaired training-only padding produces exactly 25 unique predictions. Wilson intervals make borderline 9/200 versus 5% inconclusive for the new run; old measured gate failures remain recorded.
- **exp_017/021:** model initialization and primary batch/negative seeds match within seed pairs; auxiliary RNG is independent. Three training seeds, fixed epoch budgets, trained bit-only diagnostic (017), training-only bit-prevalence baseline, BCE/Brier and precision/recall@32 accompany ECE. Candidate masses derive from structures. Unknown adducts remain missing, with counts reported; more than 1% missing report masses prevents a decision-grade verdict. Source/config/input identity prevents stale features/checkpoints. Mid-epoch exp_017 resume now restores the exact minibatch cursor/RNG.
- **Prospective criteria:** exp_017 primary calibrated MLP must reduce report BCE and Brier by 2% relative to the training-only prevalence baseline while retaining C2 MRR within 0.020 of the matched rank control. Exp_021 must reduce C3 BCE and Brier by 2% relative to the matched repeated-eligible arm with the same C2 guardrail. Crossed paired seed/molecule 95% intervals drive supported/rejected/inconclusive; ECE and other arms are diagnostics, not post-hoc replacements. These are revised hypotheses, not retroactive passes for old runs.
- **Run settings/order:** all three are independent and use exp_004 v3 inputs. Default Best uses all training-role molecules; report defaults to seeded-random 1,000/class on fold 3, calibration fold 4, training folds 0/1/2. Set `report_per_class=None` before running to use the entire report fold. Better keeps the same full fidelity on slower hardware. Good is a 2k/30-per-class smoke test, always inconclusive, with 017 OOF disabled. Repeat a frozen configuration on other outer folds before broad conclusions; fold 3 is not claimed historically pristine. C1 labels are explicitly structure-holdout strata, not known-library spectrum holdouts.
- **Hardware:** exp_020 CPU High-RAM can run alongside one GPU notebook. Exp_017/021 recommend A100 + High-RAM; run sequentially on one GPU or independently on separate GPUs. Runtime estimates remain provisional; notebooks benchmark actual work and save durable progress.
- **Downstream compatibility:** v3 outputs use isolated identity directories. Existing exp_018/019 v2 still expect exp_017 v2; do not substitute new artifacts manually. New 017 OOF artifacts are retained for an explicitly updated downstream pipeline.
- Validation: **36 focused tests passed**, including real pinned-RDKit chemistry, CPU model train/evaluate/export stages, paired initialization, exact mid-epoch resume and cache invalidation/reuse. Metric self-test passed; all three notebook prechecks have zero errors/warnings and current stamps. Broader suite: **148 passed / 5 existing local-environment or test-isolation failures** (missing SciPy; two Windows path-separator assertions; stamp test writes a non-UTF-8 Windows script; stamp test leaves a toy casmi module that breaks the later training test, which passes in the focused suite). No full competition/GPU rerun was performed. No push, PR, merge, Kaggle upload or submission in this session.

## 1. Competition card (fixed facts)
- **Verified data schema:** see [docs/DATA.md](docs/DATA.md). This differs from the competition doc in a few important places — for example, train has no `spectrum_id`, and the train/test identity keys differ (`inchikey14` vs `molecule_id`).
- **Task:** Predict molecular structure from MS/MS spectra. Up to 25 ranked SMILES per `molecule_id`, semicolon-joined, best first.
- **Metric:** MRR@25. Match = same InChIKey14 after RDKit tautomer canonicalization (**RDKit pinned at 2026.03.3** — use the same version locally).
- **Key rule:** Predictions are per MOLECULE, not per spectrum (1–16 spectra each, median 3). Aggregate evidence.
- **Deadlines:** Entry/team merge Dec 7, 2026 · Final submission Dec 14, 2026 (11:59 PM UTC).
- **Submission environment:** Kaggle Notebooks, ≤9h runtime, **internet disabled** → all weights/DBs must be attached as Kaggle Datasets. File must be `submission.csv`.
- **Test set:** ~1,500 spectra / ~400 molecules, all Bruker timsTOF, natural-product-like, 157–1,159 Da (median 348), 10 adduct types.
- **Novelty classes (hidden per molecule):** 1 = in public spectral libraries → library matching · 2 = structure in PubChem/COCONUT, no public spectra → retrieval · 3 = **absent from BOTH PubChem and COCONUT** → de novo. The host confirmed the class-3 definition explicitly (David Healey, discussion 742274: "Class 3 is absent from both PubChem and COCONUT"), which we had recorded as "not in PubChem" alone. **Consequence: no candidate database can reach a class-3 molecule.** A database is a class-2 instrument; class 3 requires generation.
- **Class shares reported on the forum (competitor figure, unverified by us): 16 / 45 / 39.** If right, a retrieval-only solution cannot exceed 0.16 + 0.45 = **0.61** even with a perfect pool and perfect ranking (DancingLumberjack, discussion 742088).
- **Train:** ~2.5M spectra / ~275k structures, 12 source libraries. `enveda-np-examples` (250 compounds, 1,151 spectra) = golden dev set (same instrument + pipeline as test). `enveda-180` = instrument-matched but drug-like chemistry (domain shift!).
- **Collision energy:** use `collision_energy_ev` (aligned with test convention).

## 2. Strategy (agreed 2026-09-30)
Layered ensemble, fused per molecule, always fill 25 slots, dedupe by InChIKey14:
- **Layer A (Class 1):** precursor-mass filter (±ppm, per adduct) + spectral similarity (modified cosine / spectral entropy via matchms) against train spectra; score fusion across a molecule's spectra.
- **Layer B (Class 2):** formula inference from precursor m/z + adduct → candidates from COCONUT + mass-indexed PubChem slice (150–1,200 Da) → learned ranking (fingerprint prediction à la MIST, or contrastive spectrum–structure embedding; consider DreaMS init).
- **Layer C (Class 3):** de novo generator conditioned on spectrum + formula (DiffMS-style graph diffusion or SMILES decoder). Built last; fills tail slots.
- **Fusion:** confidence-gated — near-perfect library match ⇒ rank 1; else lead with Layer B; pad with Layer C + NP-likely DB hits. Tune slot allocation on validation.

## 3. Validation protocol
- Local 3-class simulation from train: C1-proxy = held-out spectra, structure still in train · C2-proxy = structure removed from spectra, kept in candidate DB · C3-proxy = structure removed from candidate DB.
- Report MRR@25 overall AND per class for every experiment.
- `enveda-np-examples` = domain-adaptation dev set (preprocessing, CE handling, thresholds).
- **STANDING HAZARD — our CV cannot measure candidate-pool coverage.** Every C2-proxy we build
  draws held-out structures from the pool the ranker then searches, so by construction the answer
  is always reachable and the CV can never see a coverage failure. A competitor states the same
  defect in their own harness: "our held-out structures are 99.6% COCONUT-covered by construction,
  so our CV literally cannot measure database coverage" (DancingLumberjack, discussion 742088).
  exp_015 (C2 0.7387) and exp_016 have this blind spot. **No C2 number from our CV is evidence
  about reach on the hidden test — only about ranking given reach.** Any future pool experiment
  must hold out structures the pool does NOT contain if it means to measure coverage.
  **Repair built 2026-10-18 (not yet run):** `casmi.pool_cv` and exp_029 do exactly that, and
  `pool_cv.assert_honest` makes the invariant a runtime check rather than a convention. Until exp_029
  reports, every C2 number in this file is still ranking-given-reach.
- Metric code replicated locally with pinned RDKit: [x] **verified 2026-10-17** against the official scorer source (`kaggle.com/code/metric/casmi-mean-reciprocal-rank`, confirmed by Marie Killian in 742265 as identical to the live v13). The match rule in `src/casmi/metric.py` is identical to the host's — `MolFromSmiles` → `RemoveStereochemistry` → `TautomerEnumerator().Canonicalize` → `MolToInchiKey[:14]`, in that order — and the official docstring carries the same UMCVTKGFWFSNGJ/PUSIBJUZNMNGHT regression case our `_self_test` uses. Five divergences found, all local-CV-only or cosmetic; none affects any submission. Full diff: `docs/METRIC_V13_VERIFICATION.md`.

## 4. Roadmap / status
- [~] W1: EDA **done** (exp_001); local metric done (self-test passes); validation split, trivial baseline submitted, Kaggle offline dry-run still open
- [ ] W2–3: Layer A (matchms similarity + curation sweep + per-molecule fusion)
- [~] W3–4: Candidate infra (COCONUT + PubChem mass-indexed parquet; formula inference) — **path B, unparked 2026-10-18**: exp_005 v2 ran 2026-10-19, SUPPORTED (COCONUT pool 454,845 keys, np-examples coverage 0.983); PubChem not needed yet
- [ ] W4–6: Layer B learned ranker (A100 training)
- [ ] W7–8: Layer C de novo
- [ ] W9–10: Fusion tuning, runtime budget, final 2 submissions

## 5. Experiment log
| ID | Date | Approach | CV (C1/C2/C3/all) | LB | Verdict / notes |
|----|------|----------|-------------------|----|-----------------|
| exp_000 | — | (template) | — | — | — |
| exp_010 | ran 2026-10-12 | Layer A tuning sweep v3 (coordinate descent over similarity / curation / fusion / adduct / ppm), 240 cross-instrument dev molecules | C1 0.8840 → **0.9202** / C2 n/a / C3 n/a / all n/a | — | **SUPPORTED** (49.3 min, Colab CPU High-RAM, tier=Best): lift **+0.0362** vs the +0.0200 bar. Winner `{similarity: entropy, top_n: 128, floor: 0.0, sqrt_transform: False, fusion: max, same_adduct: True, ppm_window: 20}`. **One knob carries it: entropy +0.0281**; the other three adoptions (+0.0028/+0.0014/+0.0039) are inside noise at 240 molecules (~0.002 MRR/molecule). `cosine_greedy` tied `modified_cosine` exactly at 0.8840, confirming idea_033. **retrieval@25 was 0.9792 for all 14 configs**, so every gain is reordering, not recall. **matchms not needed offline → exp_011 is OFF the critical path.** WARNING: the run installed matchms **0.21.1** (the v3 constraints file blocked matplotlib and pip backtracked), so the two matchms baselines are stale — fixed in v4 (pin + post-import assert); the matchms-free winner is unaffected. Also found: 33,631 library spectra (~1.3%) dropped for want of a cached canonical key. See executed_experiments/exp_010/results.md |
| exp_011 | built 2026-10-10 | matchms + full dep closure as an offline Kaggle Dataset | n/a (infra) | — | BUILT, not run. A live wheel build during authoring caught two real defects: pip's `--platform` needs manylinux_2_17 AND _2_28 (matplotlib ships 2_17, so a single tag fails the whole closure), and the probe's two spectra need the SAME precursor m/z or ModifiedCosine's shift scores a disjoint pair 1.0. Licensing is a computed gate over each wheel's METADATA, not an assumption; ~191 MB over 40 wheels after dropping RDKit (exp_007 supplies the pin, which still satisfies matchms' `rdkit>=2024.3.5`). |
| exp_012 | built 2026-10-10 | idea_039: recount the idea_037 positive-pair census on `instrument_type`, not library membership | not run | — | BUILT, not run. Runs the SAME census under both flags so the inflation in exp_008's 8,909 is measured. Asserts the two flags actually disagree before publishing a recount. Gates exp_013. |
| exp_013 | built 2026-10-10 | idea_015: contrastive spectrum-structure encoder (peak transformer + fingerprint MLP, symmetric InfoNCE) | not run | — | BUILT, not run; **gated on exp_012** (refuses to train below 5,000 honest cross-instrument keys). Bars fixed up front: held-out retrieval@25 >= 0.30 and MRR@25 >= 0.10 vs a 0.025 random baseline. Reports a verdict of INVALID, not SUPPORTED, if the held-out pool comes out too small to compare against those bars. |
| exp_001 | 2026-10-04 | Combined EDA (sanity, library heterogeneity, instrument gap) | n/a (EDA) | — | SUPPORTED: large per-library heterogeneity + instrument gap. Clean arrays; `ppm` field garbage in aggregator libs; CE missing 40–100% in several libs; same-compound cross-instrument cosine 0.127 (naive — re-measure w/ modified cosine, idea_021); candidates/±10ppm median 445; top-64 peaks=97.8% intensity; test 79% [M+H]+; test mass 246–439 Da. See executed_experiments/exp_001/results.md |

| exp_014 | ran 2026-10-12 | idea_041: train-only mass-shifted analog propagation, `score(c) = max_a sim(a)^3 × Tanimoto(c,a)` within ±200 Da (ideas 043/044) | C1 0.6942 (n=36) / **C2 0.5444** / C3 0.0000 / all 0.2893 | — | **SUPPORTED** (49.6 min, A100 80GB, tier=Best): C2 gain **+0.3018** over mass-only 0.2426 vs a +0.020 bar, C2 candidate recall **0.982** vs the 0.25 gate, on 495 C2 molecules. The mechanism is real — a C2 molecule with no spectrum of its own is reachable through a mass-shifted analog. **The absolute level is not transferable:** the train-only pool is 246,763 structures, ~4 per ±10 ppm window (the blind 0.2426 measures exactly that), where a PubChem/COCONUT pool puts thousands. **No LB prediction from this run.** C1 n=36 too small to quote; C3 0.0000 by construction (pool is C1∪C2 keys only), so `all` is dominated by 487 unreachable molecules. 2,505,977 spectra / 274,186 keys; same 33,631-spectra upstream loss as exp_010. matchms 0.33.1, stamp cc5610978193, key fp 2979db353f27. See executed_experiments/exp_014/results.md |
| exp_015 | ran 2026-10-13 | idea_042: two-view spectrum → fingerprint ranker (single + merged views, centred raw logit dot, same-window decoys), train-only pool | C1 0.7932 (n=44, seen structures) / **C2 0.7387** / C3 0.0000 / all 0.4018 | — | **SUPPORTED** (41.6 min, A100 80GB, tier=Best): C2 gain **+0.4797** over mass-only 0.2590 vs a +0.020 bar, recall 0.9865 vs the 0.25 gate, 296 C2 molecules vs the 30 minimum. **Beats exp_014 on the same pool and metric — 0.7387 vs 0.5444 at matched blind baselines (0.2590 vs 0.2426) — so the learned ranker is provisionally the Layer B channel over analog propagation.** Fold hygiene is right: selected on fold 0, reported on disjoint fold 1, and the report number sits below both views' selection bests (0.7741/0.8264). **Two caveats that bound it:** the absolute level is a sparse-pool property (blind 0.2590 ⇒ ~3.9 candidates per ±10 ppm window over 246,763 structures, so no LB number follows), and **the pre-registered 63 decoys did not happen** — `make_decoys` resamples with replacement when the window is smaller than `n_decoys`, so the typical slate was ~3 distinct negatives repeated ~21 times, which means this is NOT evidence of surviving a dense pool (idea_050). C1 0.7932 is a seen-structure number; C3 0.0000 by construction. Header runtime estimate was ~4x pessimistic (2–5 h est vs 41.6 min actual). See executed_experiments/exp_015/results.md |
| exp_016 | ran 2026-10-13 | idea_051: pool-density ladder — exp_014 analog propagation vs exp_015 learned ranker vs spectrum-blind mass, on ONE shared fold-1 query set and ONE shared slate per (mode,K), grown from the natural ±10 ppm window to 1,024 structures, no fallback filler for anyone | **SUPPORTED — the ranker is the Layer B channel.** C2 ranker−analog: +0.0967 at mass K=1024, +0.1271 at formula K=64 (largest usable rungs), tie band ±0.010, 292 C2 queries. 45.0 min on an A100. |

## 6. Decisions log
- 2026-09-30: Layered ensemble architecture (A/B/C + fusion). Dedupe by InChIKey14; always 25 slots.
- 2026-09-30: Dev on Colab (A100 for training; T4/L4 for EDA/inference), checkpoints to Drive, submission assets versioned as Kaggle Datasets as soon as built.
- 2026-10-07 (J): **Competition data only for now.** exp_005 (candidate database, COCONUT + PubChem) is built but **ON HOLD** — external augmentation is deferred and revisited later only if competition-data-only layers fall short. The COCONUT licence call is therefore **deferred, not pending** (§7).
- 2026-10-08 (J): **Submission notebooks run ONLY on Kaggle** — no Colab branch, no Drive mount. Root cause of the exp_006 Kaggle crash: the Kaggle image ships the `google.colab` package, so the old "detect Colab by importing google.colab" logic fired on Kaggle and tried to mount Drive. Fixed in `src/casmi/paths.py` (detect Kaggle first, via `/kaggle/input` / `KAGGLE_KERNEL_RUN_TYPE`, before consulting `google.colab`) and in exp_006 (now `_v3`, Kaggle-only, loads `src/` from `casmi26-repo` via a path-candidate list). Rule codified in rules.md §0.4 / §1.3 and docs/ENV.md.
- 2026-10-09 (J): **One platform per notebook (rules.md §1.3a, runtime contract).** The 10-08 "detect Kaggle first via `/kaggle/input`" fix broke exp_009 on Colab, because Colab mounts Kaggle datasets at `/kaggle/input`. That made two flips, each fixing one platform and breaking the other. Now every notebook declares `CONFIG['runs_on']` and checks it with the only two platform-unique markers: `/var/colab/hostname` (Colab) and `KAGGLE_KERNEL_RUN_TYPE` (Kaggle). It also asserts `paths.ENV == runs_on`. `paths.py`, the template, both notebook skills and the precheck (pass 5, now enforcing this) all agree. exp_009 → `_v2`. Older notebooks get fixed when next revised. 
- 2026-10-10 (J): **Notebooks carry their own copy of the code (rules.md §1.3b).** Manual Drive syncs and `casmi26-repo` re-uploads kept going stale. Now `python -m casmi.stamp` writes `src/casmi/` into a generated cell 00 in each notebook, re-stamped in the same PR as any code change. The precheck fails a missing or stale cell 00. Drive `src/` and the `casmi26-repo` Dataset are retired. Kaggle needs only `casmi26-wheels` and the data. exp_002 → v3 and exp_009_v2 are stamped; older notebooks get stamped when next revised.
- 2026-10-11 (J): **No weights or trained artifacts from other competitors.** Public Kaggle notebooks, Datasets and repos for this competition are read only for ideas on improving our own models; anything adopted is reimplemented and trained by us (rules.md §0.7, §9.6).
- 2026-10-11 (J): **COCONUT stays on hold; build our own models on competition data first.** The competitor review (docs/competitor_review_2026-10-11.md) suggested unparking COCONUT (licence now verified CC0) for the C2 candidate pool; J declined. Focus is on building our own models as they stand; additional external training data can be added later if needed. The 2026-10-07 competition-data-first decision stands, so analog propagation (idea_041) and the fingerprint model (idea_042) start on the train-only pool.
- 2026-10-11 (J): **Competition data is exempt from the commercial-use/redistribution check (rules.md §5).** The organizers said the commercial-licence requirement covers the winning solution's *external* data, models and tools. Competition data is used under the competition rules, and models trained on it are fine. Everything external still passes §5 in full.

- 2026-10-11: exp_014 and exp_015 authored with competition-only candidates; no competitor artifacts and no external candidate database. Exp_014 prioritized, with exp_004 v3 metric-key cache a prerequisite. Outcomes await Colab execution; do not populate experiments.csv until review (rules.md §3.4).
- **2026-10-13 — the Author field is always `J`.** Never `Claude`, `OpenAI`, or `<model> (for J review)`, in a notebook header, a byline, or a results.md author line: the notebooks are J's work and an agent that writes one is a tool J used, not the author. Agent authorship stays in the commit trailer and the PR. Written into rules.md §1.1, CLAUDE.md, the `notebook-authoring` skill and `exp_template.ipynb`. Old notebooks are left alone at J's instruction; `exp_016` was corrected because it has not run yet.
- **2026-10-13 — Layer B is the learned ranker (exp_015's architecture), decided by exp_016.** It beats analog propagation on C2 at every slate size in both fill modes, by +0.0967 (mass K=1024) and +0.1271 (formula K=64) at the largest usable rungs against a pre-registered ±0.010 tie band, and degrades more slowly at matched range. Analog propagation is not dead: it overtakes the ranker on C1 from mass K=16 up, because an in-library structure gives it a near-identical reference spectrum — that is a fusion routing signal (idea_056), not a channel choice.

- 2026-10-13: **Layer A is done at `similarity='entropy'`, `curate_top_n=128`, `ppm_window=20`.** The
  window curve flattened between 20 and 30 (sub-1013-3/4 both 0.149 against ppm 20's 0.149) and the
  reordering proxy is 0.9306, so neither lever has room left. One probe remains before Layer A is closed
  outright — `train_ppm_quality` (idea_055, exp_002 v7) — and after it, submission slots belong to Layer B.
- 2026-10-13: **A runtime-plan tier that sets no knob is a defect, not documentation.** exp_002 v6 shipped
  `Better` and `Best` with identical effects and a submission slot was spent twice on the same file. Every
  notebook's tiers must differ in at least one CONFIG value, and cell 01 asserts the tier is one of the
  declared set.

- 2026-10-14: **Layer A is CLOSED at 0.149, which is its ceiling.** Three submissions at the same score
  (cap off, ppm 30, library filter lifted) plus the arithmetic — C1 proxy 0.9306 x 16.01% implied in-library
  share, and a perfect Layer A scoring only 0.1601 — mean no Layer A change can be worth a submission slot.
  Every remaining slot belongs to Layer B/C.
- 2026-10-14: **Recorded for J's decision, not decided:** the external candidate database (exp_005, COCONUT
  + PubChem) is now the only path past 0.149, because a Class-2 structure is by definition absent from
  `train.parquet` and the exp_015 ranker therefore has nothing to rank on the hidden test. The 2026-10-07 /
  2026-10-11 hold stands until J says otherwise; what has changed is that its cost is now measured.

- **2026-10-17: the licensing gate was ours, not the competition's.** rules.md §5 required commercial
  use and barred NC clauses. The hosts apply a different and looser test — redistribution of
  derivatives — and say outright that "Open datasets with noncommercial provisions are permitted"
  (Marie Killian, discussion 744556). §5 is rewritten. **PubChem and COCONUT are host-cleared by
  name** (741857, 743234, 745072), so the licensing objection under the exp_005 hold is gone. J's
  competition-data-first strategy decision of 2026-10-07 / 2026-10-11 is untouched and still stands;
  only its licensing rationale is retired.
- **2026-10-17: a new eligibility gate we did not have — reproducibility.** Every weight in a winning
  solution needs published training code plus accessible permitted training data; "citing or linking
  the weights alone is not sufficient" (Marie Killian, 742265). A third-party derivative with an
  unpublished recipe is not permitted even when its base is clean. Written into rules.md §5.5.
- **2026-10-17: the NIST rule is a gradient-path test.** "The relevant question is whether NIST-derived
  data was used to train the weights" (744556, quoting 748799). A bundle containing a NIST-derived file
  does not taint a model whose training split excluded it. This is what unblocks DreaMS.
- **2026-10-17: idea_010 unblocks for `ssl_model.ckpt` only**, cleared by name by the host (744556).
  `embedding_model.ckpt` stays out — undocumented fine-tuning data, and a competitor states some
  released DreaMS heads were fine-tuned on NIST20/MoNA (748799).
- **2026-10-17: the database can never be the whole answer.** Class 3 is absent from **both** PubChem
  and COCONUT (David Healey, 742274), not just PubChem as we had recorded. With the forum's reported
  16/45/39 class shares, retrieval-only tops out near 0.61 and ~39% of the board is reachable only by
  generation. Database and generator are complements, not alternatives.
- **2026-10-17: two independent teams report PubChem expansion is worth ~nothing.** One measured +0.002
  as a full candidate source and +0.001 restricted to tail slots, both inside resubmission noise, with
  their ranker falling to MRR 0.27 at ~6,000 candidates per query (DancingLumberjack, 742088) — the same
  density collapse exp_016 measured. Competitor claims, unverified by us, but they argue the external
  database may be a path that does not pay, which weakens the 2026-10-14 "only path past 0.149" framing.
- **2026-10-17: our CV has a structural blind spot** (recorded as a standing hazard in §3). Held-out
  C2 structures are drawn from the pool the ranker searches, so no CV number of ours is evidence about
  reach — only about ranking given reach.
- **2026-10-17: filling all 25 slots is confirmed safe.** A forum report that filler SMILES zero a
  submission (742088) is not supported by the official scorer: unparseable guesses merely consume a
  rank. The real hard failure is **more than 25 guesses**, which raises `ParticipantVisibleError`.
  `submission.validate` is already stricter than the scorer on both counts; no change needed.

- 2026-10-21 (J): **Notebooks authenticate to Kaggle with the KGAT token in `KAGGLE_API_TOKEN`, never `kaggle.json`.** exp_011's Dataset upload got 401 Unauthorized because cell 06 sent the KGAT token as a legacy `KAGGLE_KEY` (Basic auth). Rule is rules.md §1.3c, canonical cell in docs/ENV.md, and the precheck now flags `kaggle.json` / `KAGGLE_KEY` / `KAGGLE_USERNAME` as ERROR. exp_011 itself still carries the old cell 06 (a drop-in replacement was given in-session); it is fixed when next versioned.
- 2026-10-18 (J): **External-data hold lifted as a SECOND path; the competition-data-only path continues in parallel and stays asset-free.** Supersedes the 2026-10-07 and 2026-10-11 holds for path B only. J: "lets open it up but as a second path. Keep one path using just the competition data and lets push that to the extreme and then one path that uses other data like coconut". Enforced in code by `CONFIG['external_data']` + `external_pool.check_external_policy` (rules §0.8). COCONUT first (NP chemistry like the test set, ~0.7M structures, host-cleared 743234); PubChem only as an NP-filtered slice if exp_005 v2's coverage verdict is REJECTED.
- 2026-10-17 (J): **Target set — match the 0.495 leaderboard, then aim for 0.65 within two months.** Recorded with the arithmetic that constrains it, because the arithmetic decides where the work goes. `MRR = 0.16·m1 + 0.45·m2 + 0.39·m3`. **A retrieval-only solution cannot exceed 0.16 + 0.45 = 0.61**, whatever the pool and whatever the ranker, and the 0.495 leader is already at 81% of that ceiling — about 0.115 of total score remains in the entire retrieval game, for everyone. **0.65 is therefore unreachable by retrieval**: perfect C1 and C2 give 0.61 and still need m3 >= 0.103; realistically (m1 0.95, m2 0.90) it needs **m3 ~ 0.24** — an MRR, not a recall (corrected 2026-10-18): 24% of class-3 molecules at rank 1, or ~48% if the answers land at rank 2, against exp_020's 8 correct proposals per 100 C3 queries before any ranking. The earlier "one in four" reading understated it. Every figure in this entry is conditional on the 16/45/39 shares; given them, the 0.61 ceiling is a theorem. Exchange rate: +0.01 of total costs dm2 = 0.022 or dm3 = 0.026. Honest framing recorded alongside the target: **0.55-0.58 is the aggressive-but-achievable outcome; 0.65 is a stretch resting entirely on de novo generation working at a level nobody has publicly demonstrated.** The case for aiming there anyway is that every public approach is fighting over the last 0.115 of a game covering 61% of the board while 39% is untouched. Ideas 069-076 in ideas.md; full working in [`docs/PATH_TO_065.md`](docs/PATH_TO_065.md) (tracked; the `/mnt/project-files/roadmap/` copy is a convenience mirror, not authoritative).
- 2026-10-17: **The forum class shares are corroborated by our own leaderboard measurement.** 16/45/39 came from a competitor (742088) and §1 records it as unverified. exp_002 v7 scored 0.149 with a measured C1 proxy of 0.9306, so our implied class-1 share is 0.149/0.9306 = **0.1601** against the forum's 16 — an independent agreement to three decimals, which raises confidence in the 45/39 split. Not certainty, and weaker than it first read (corrected 2026-10-18): the 0.9306 proxy is from the exp_002 **v4** run because v7's executed outputs were never archived, and the division assumes hidden C1 molecules behave like our C1 proxy stratum. It is evidence under a stated assumption, not a measurement of the hidden split — and **no leaderboard submission can measure the split**, because a submission returns the sum of share x accuracy products and one equation cannot separate two unknowns. idea_075 is reframed accordingly as component-ablation probes, which measure our own channels against the hidden test set rather than the shares.
- 2026-10-18: **Review of the unrun exp_024/025/026 batch found four defects; all four are fixed before any run.** A1 `slate.explained_fraction` implemented the +-1 H allowance as a wider tolerance, accepting anything within ~+-1.018 Da of a sub-composition and leaving the filter nearly unselective; it now probes three discrete shifts (`explain_h_shifts`, replacing `explain_h_slack`). A2 `masked_peak` blanked all 17 feature columns at every masked position, and `ow.PeakEncoder` has no positional encoding, so every masked token in a spectrum was identical and the pretext's floor was the spectrum's own bin entropy; the mask now covers the m/z-derived columns only and the intensity head is gone. A3 `train_arms` transferred `meta`/`attn` at an init the pretext never trained, confounding the arms; transfer is now an allow-list of `inp.`/`body.`. B `decide_slate` selected the threshold on the report rows and reported on them — the exp_017 audit's defect — so `select_threshold` now chooses on calibration and the report fold pays for one frozen threshold. C `ev.configure` treated Better and Best identically, making three "Best =" header lines unexecutable; `best_overrides` is the additive, validated mechanism. `tests/test_review_fixes_1018.py` carries 17 regression tests, one of which **replaces a test that asserted the A1 bug** — it checked that a one-hydrogen slack accepted a peak 0.5 Da off and called that a pass. Lesson recorded: a test written to make a failing assertion pass can lock a defect in, and the fix belonged in the code, not the test.
- 2026-10-18: **exp_024 and exp_025 ran (Better, fold 3); both REJECTED, both as real results.** exp_024: C2 recall 0.982 at ±10 vs 0.985 at ±20 ppm (paired +0.003, CI [0, 0.007]); 95% of mass errors are under 3.6 ppm, so **Layer B stays at ±10 ppm** (±5 is idea_077). It ran with the adduct drop-in, which is the same logic as PR #65. exp_025: the subformula filter is non-selective (C2 recall tracks retained slate at every τ; frozen τ=0 retains 1.000), because a dense sub-composition table at ±0.01 Da explains decoy fragments too. Not a 20 ppm artifact, so do not re-run it at 10 ppm. Slate shrinking (idea_057) stays the goal; idea_078/079 added.
- 2026-10-18: **exp_027 path A ran (Better, A100, 52 min): SUPPORTED, `casmi26-ranker-a` exported.** Report-half C2 MRR@25 0.5328 vs mass-only 0.2213 (+0.311, n=300), C1 0.570, C3 0.527, all 0.544, on the 274,186-structure train pool. Ranking-given-reach only: held-out structures are in the pool, and on the hidden test the path-A pool holds no class-2 structure, so expect a small LB gain from exp_028 path A. Path B still needs exp_005 v2 first. idea_080 added.
- 2026-10-18: **rules.md §0.2 and CLAUDE.md reconciled with §5.** Both still demanded commercial use and a blanket NIST ban, contradicting the §5 rewrite of 2026-10-17 and the host rulings behind it. The reconciliation, now stated in all three places: the organizers require the **winning solution** to be licensable commercially, and a dataset carrying a noncommercial provision does not prohibit that so long as derivative weights may be redistributed — so **redistribution of derivatives is the operative test** and a noncommercial licence is not a disqualifier on its own. NIST is tested on the gradient path to the weights, with GNPS-NIST14-MATCHES grandfathered (745832). The SIRIUS/CSI:FingerID "known-bad" reason was changed from "commercial-use restrictions likely" (not the operative test) to its internet requirement plus unverified redistribution terms; the verdict is unchanged.
- 2026-10-18: **idea_075 reframed and two projections withdrawn.** A leaderboard submission returns the sum of share x accuracy products, so degenerate submissions cannot identify the hidden class shares — one equation, two unknowns, and each extra probe adds an unknown as fast as an equation. idea_075 is now **component-ablation probes** (Layer A alone, then + ranker, then full fusion), which measure our own channels against the hidden test set. Withdrawn as numbers while their mechanisms stand: idea_073's "+0.21 C2 / +0.09 total" (exp_016's slope was measured between K=4 and K=1024 on a synthetic pool, far from an 8x reduction of a 100M-structure one) and idea_071's "400x" (exp_019 v2 ran at tier Better, `max_train_keys` 30,000, so the numerator was never 274k). m3 ~ 0.24 is an MRR, not a recall, everywhere it appears.

## 7. Licensing register (REDISTRIBUTION OF DERIVATIVES required — NOT commercial use; NIST BANNED on the gradient path)
> Criterion corrected 2026-10-17 to match the hosts' own test; see rules.md §5 and
> `docs/COMPLIANCE_HOST_RULINGS.md`. A non-commercial licence is not a disqualifier. Every weight
> additionally needs published training code (rules.md §5.5).
| Asset | Type | License | Verified? | Link/notes |
|-------|------|---------|-----------|------------|
| PubChem | DB | Public domain; **host-cleared by name** | ✔ 2026-10-17 | David Healey, discussion 741857: "PubChem structures for retrieval are acceptable for prize-eligible solutions" and "submitting subsets of PubChem is fine for prize-eligible solutions". The asker specifically raised NCBI depositor-copyright and the fact that offline use *requires* redistributing a subset as a Kaggle Dataset; the host approved anyway. The NCBI caveat we previously logged is not the competition's test. |
| COCONUT | DB | CC BY 4.0 / CC0; **host-cleared by name** | ✔ 2026-10-17 | David Healey, discussion 743234: "Yes, COCONUT's own license is sufficient." Asked with the hard case on the table — that source collections keep their own rights and FooDB is CC BY-NC — so **no source-collection filtering is required**. Also 745072: "the large molecule libraries like PubChem and COCONUT that are generally treated as open source" are fine. J's exp_005 strategy hold is unaffected; only the licensing objection is removed. |
| matchms | Code | Apache-2.0 | ☐ | |
| ms-pred (ICEBERG / GLACIER code) | Code | MIT (GitHub, re-read 2026-10-17) | ✔ 2026-10-17 | **Eligible: Marie Killian cleared the official GLACIER and ICEBERG MassSpecGym checkpoints by name (744556), and David Healey earlier said "MassSpecGym is allowed, so is GLACIER" (744338).** Caveat verified at source 2026-10-17: the repo is MIT but the MassSpecGym checkpoints are **Dropbox links with no stated licence**, and the README does not say MIT covers the weights — so eligibility rests on the by-name clearance, not on a weights licence. NIST-trained weights are gated behind proof of a NIST licence and remain BANNED. Belt-and-braces route if ever needed: retrain with their MIT code on MassSpecGym ourselves. See idea_046. |
| RDKit | Code | BSD | ☐ | pin 2026.03.3 |
| PyTorch | Framework | BSD-3-Clause | ✔ | [source license](https://github.com/pytorch/pytorch/blob/main/LICENSE), verified 2026-10-14; all weights initialized and trained by us on competition data |
| MassSpecGym | Code/data | MIT (code); HF dataset card says MIT (read 2026-10-11) | ☐ | confirm NIST-free composition from the paper |
| DreaMS `ssl_model.ckpt` | Weights | Zenodo 10997887: CC BY 4.0; code MIT (verified 2026-10-16) | ✔ 2026-10-17 | **Cleared on all three gates.** Licence: CC BY 4.0 permits redistribution of derivatives. Gradient path: pretrained only on GeMS-A10 (unlabelled public MassIVE/GNPS); NIST20 appears only as a frozen-backbone linear probe under `torch.no_grad`, never in a gradient update. Reproducibility: training code is published (`pre_train.sh`, `train_argparse.py`). **Confirmed by name by Marie Killian (744556): "Yes, all of those are allowed."** Unblocks idea_010. |
| DreaMS `embedding_model.ckpt` | Weights | Zenodo 10997887: CC BY 4.0 | ☒ **DO NOT USE** | The fine-tuned head. Its fine-tuning data is stated nowhere — not the Zenodo record, the repo or the docs — and a competitor states some released DreaMS fine-tuned heads were trained on NIST20/MoNA (HIDEYO CHIBA, 748799), which is why they used the SSL checkpoint only. The host's by-name clearance covers `ssl_model.ckpt`, not this one. Fails §5.5 reproducibility regardless. |
| DiffMS checkpoints | Weights | ? | ☐ | check |
| MS2DeepScore weights | Weights | ? | ☐ | check |
| SIRIUS / CSI:FingerID | Software | ⚠ commercial restrictions likely | ☐ | ideas only unless verified; needs internet anyway |
| NIST | DB | ❌ BANNED | ✔ | do not touch, incl. derivatives |

## 8. Infrastructure
- Repo: `<github url TBD>` — notebooks thin, logic in `src/`
- Drive root: `/content/drive/MyDrive/casmi26/` — `data/`, `ckpts/`, `logs/`, `candidates/`
- Kaggle API key in Colab secrets; competition data pulled per session or cached in Drive
- Kaggle Datasets published: (none yet)
- Verified runtime + third-party library quirks: `docs/ENV.md` (pins, what Colab's Python
  resolves, required import shims). Read it before importing a third-party API in a notebook.
  First entry 2026-10-07: matchms renamed `ModifiedCosine` to `ModifiedCosineGreedy` in 0.32.0
  and changed its zero-shift branch, which affects how exp_003's output table reads.
  2026-10-08: the Kaggle image also ships the `google.colab` package, so importing it is NOT a
  valid Colab check. Submission notebooks are Kaggle-only (no Colab/Drive).
  2026-10-09: `/kaggle/input` is not a valid Kaggle check either (Colab mounts Kaggle datasets
  there). Platform is decided only by `/var/colab/hostname` / `KAGGLE_KERNEL_RUN_TYPE`; see
  docs/ENV.md "Runtime contract" and rules.md §1.3a.

## 9. Open questions / next actions
1. ~~Run EDA notebook~~ **done (exp_001)** — see executed_experiments/exp_001/results.md.
2. Replicate metric locally; verify on sample_submission. (self-test passes; still need sample_submission.csv to check the full pipeline.)
3. Estimate what fraction of enveda-np-examples structures are recoverable by pure library matching (Layer A ceiling check) — fold idea_021 (modified-cosine gap re-measure) into this.
4. ~~Kaggle offline dry-run with dummy model~~ **done (exp_006 v6, SUPPORTED)**: offline path works; attach `casmi26-wheels` to every submission notebook (the `casmi26-repo` Dataset is retired since 2026-10-10: code travels in cell 00). See executed_experiments/exp_006/results.md.
5. Verify licenses in §7 table.
6. Run exp_002 (Layer A baseline) using exp_001 defaults: top-64–128 curation, positive-mode [M+H]+ first, ±10 ppm candidate window.
7. ~~Before idea_006 (candidate DB), confirm the test mass slice~~ **confirmed (exp_003 cell 08: 206–479 Da)**, but idea_006 / exp_005 is **ON HOLD** — competition-data-first (Decisions 2026-10-07). Revisit the candidate DB + COCONUT licence only if augmentation is needed.
8. **Visible test = copies of `enveda-180` train spectra (exp_009).** Use it only as a smoke test with known answers. Never calibrate, score or estimate anything on it; the hidden test can only be judged via the LB.
9. **First LB score: 0.127 (sub-1011-1, exp_002 Layer A only).** Implies only ~14–16% of hidden molecules are in the train library, so ~85% are C2/C3. Layer A tuning can add at most a few hundredths; the leaderboard gap (top 0.484) is in Layers B/C. Reprioritise toward candidate retrieval (idea_006 / exp_005, currently on hold).
9. **Four notebooks are built and waiting on a run (2026-10-10).** Order matters: exp_012 (CPU, minutes) gates exp_013 (A100), and exp_010's winning config decides whether exp_011's matchms Dataset is on the submission path at all. Suggested order: exp_012 → exp_010 → exp_011 (only if exp_010 picks a matchms scorer) → exp_013.
10. **No merges.** Claude sessions push branches and open or update PRs only; J merges. Recorded 2026-10-10 at J's instruction.
11. **Competitor notebook review (2026-10-11):** see docs/competitor_review_2026-10-11.md. Found and fixed a metric bug (idea_040: stereo must be stripped before tautomer canonicalization) — **rebuild exp_004's canonical-key cache before reusing it.** The 10-11 exp_004 re-run did not do this: cell 04 resumed the existing parquet and recomputed 0 structures. Needs exp_004 v3 (stamped cell 00, cache invalidated on metric change). New ideas idea_041–049. Two open questions for J: (a) ~~exempt competition data in §5?~~ **J, 2026-10-11: yes, rules.md §5 now says so** (see Decisions). (b) unpark COCONUT (now verified CC0) for the C2 candidate pool?
12. **exp_004 v3 (2026-10-11):** `notebooks/exp_004_cv-harness_v3.ipynb` rebuilds the canonical-key cache with the stereo fix. Stamped cell 00, and the cache now carries a key-function fingerprint (`canonical_keys.meta.json`) so it rebuilds itself whenever the metric's canonicalization or RDKit changes. **Ran 2026-10-12 (21.3 min, tier=Best): SUPPORTED.** All 275,810 keys rebuilt on the fixed metric (fingerprint `2979db353f27`), cell 07 5/5 PASS, and every number identical to the 10-07 pre-fix run — the stereo strip is a no-op on train `normalized_smiles`, so **exp_002/008/012 need no re-scoring**. **Next:** re-upload `canonical_keys.parquet` + `canonical_keys.meta.json` to the `casmi26-exp004-keys` Kaggle Dataset, then run exp_014.

- **Review fixes to exp_014/exp_015 (2026-10-12, PR pending):** both notebooks died on cell 00 (the generated line read `len(Object.keys(fs))`, JavaScript) and carried a hand-edited stamp; both re-stamped with `python -m casmi.stamp`. `analog.mass_array` fell back to the raw `precursor_mz` where `molecular_formula` is missing, one adduct shift (~1 Da) off the neutral mass it is compared against, so those structures fell outside their own ±10 ppm window; it now takes the adduct shifts, and `neutral_mass` returns NaN for an unknown adduct instead of assuming a zero shift. exp_014 tier set to Best to match configs/exp_014.yaml; exp_015 reports on 300 molecules per class (`report_queries_per_class`) rather than 80, since the ±0.020 bar sits inside the noise of 80. Both notebooks now pass the precheck; 87 tests pass.
- **REVIEWED 2026-10-13 — exp_014 and exp_010 both ran and are both SUPPORTED.** What changed in the plan:
  1. **exp_011 is OFF the critical path.** exp_010's winner is `entropy`, which is
     `casmi.layer_a.entropy_similarity` and needs no matchms, so the offline matchms wheels Dataset is
     not required for the next submission. Do not spend an A100 hour or a Dataset slot on it.
  2. **Next submission = `notebooks/exp_002_layerA_submission_v4.ipynb`, carrying exp_010's winning config**, one change only (idea_049):
     `{similarity: entropy, top_n: 128, floor: 0.0, sqrt_transform: False, fusion: max, same_adduct: True, ppm_window: 20}`.
     **BUILT 2026-10-13 (PR pending), not yet run.** `layer_a.LibraryIndex` was hard-wired to the
     binned cosine, so this needed a shared-code change, not a CONFIG edit: the index now takes
     `similarity` ('cosine' | 'entropy'), curation and a fragment tolerance, with the cosine path
     unchanged by default and its own curated-peak LRU for the entropy path. exp_002's CONFIG moved
     to the winner; `fusion: max` and `same_adduct: True` were already what sub-1011-1 ran, so only
     the scorer and the window changed. **Correction to an earlier note: exp_002 does NOT need the
     re-uploaded key Dataset.** Its cell 04 finds `canonical_keys.parquet` by glob and never checks
     the fingerprint sidecar, and exp_004 v3 proved the keys are numerically identical, so the
     attached version is already correct. The re-upload matters only for the notebooks that assert
     on `canonical_keys.meta.json` (exp_014/exp_015 do).
  1b. **Layer B now has a leading channel: the learned ranker (exp_015), not analog propagation
     (exp_014).** On the same train-only pool and the same metric, C2 0.7387 vs 0.5444 with matched
     blind baselines (0.2590 vs 0.2426) — +0.1943 for learning over propagation. Provisional, because
     the two ran on different molecule samples (296 vs 495) and neither has met a realistic candidate
     pool. **The measurement that actually decides it** is idea_051: re-score both on one shared query
     set and one shared pool, at the current size AND at a synthetically densified pool, since the
     degradation slope is what predicts the LB and it needs no external data (so it is not blocked by
     J's COCONUT hold). Before any pool-scaling claim, idea_050 must land: exp_015's decoy sampler
     resamples with replacement when a ±10 ppm window holds fewer than 63 structures, so it trained at
     ~3 distinct negatives, not 63 — the run says nothing about dense-pool robustness either way.
  2b. **Runtime risk on that submission, unmeasured.** In exp_010 entropy cost ~5.7x cosine greedy
     per pair (149 s vs 26 s over the same 240 molecules) and ppm 20 roughly doubles the candidate
     window, against a sub-1011-1 run of 13.3 min on 1,213 spectra. The arithmetic lands around
     2-3 h projected on the full ~1,500, inside the 9 h limit but with less margin than before, and
     nobody has measured it on Kaggle. exp_002 cell 06 now carries an **early budget probe**: it
     times the first 50 spectra, projects to the full hidden test, and raises with the cheapest
     levers (cand_cap, ppm back to 10, top_n 64, similarity='cosine') rather than letting the run
     be killed at the 9 h wall with no `submission.csv` written. The cell-10 extrapolation only
     spoke after the loop, which is no use when the loop is what overruns.
  3. **exp_015 is next on the A100** (two-view fingerprint ranker; selection fold 0, report fold 1 on
     300 molecules per class). exp_014 freed that GPU.
  4. **exp_014 predicts no LB number and must not be used to.** Its C2 0.5444 rides on a 246k train-only
     candidate pool with ~4 candidates per ±10 ppm window. The LB-relevant measurement is the same
     propagation against an external pool, which is idea_006 / COCONUT and still on J's hold.
  5. **New shared defect: the exp_004 key cache loses 33,631 train spectra (~1.3%).** exp_004 cell 03 does
     `drop_duplicates('inchikey14')` before canonicalizing, so only one `normalized_smiles` per raw key
     gets a canonical key and every other SMILES for that key drops out of the lookup. Visible in both
     exp_010 (`33,631 rows had no cached canonical key, dropped`) and exp_014 (274,186 of 275,810 keys).
     Not leakage, but free library thrown away — key the cache on `normalized_smiles` in the next
     exp_004 revision.
  5b. **Versioning debt, caught by J 2026-10-13 (rules §1.8).** A change beyond a typo bumps the
     notebook's `_vN`, and two notebooks were edited in place instead: exp_002 (the exp_010 config,
     a behaviour change) and exp_010 (the matchms pin, logged as a "v3.1" changelog entry, which is
     not a thing the rule allows). Both are now `_v4` with proper entries. **Still outstanding:**
     exp_014 and exp_015 were edited on 2026-10-12 (the `mass_array` adduct-shift fix, exp_014's
     tier, exp_015's report sample size) without a bump; exp_014 has since run under the
     unversioned name, so its executed copy is correct and renaming it now would falsify the
     record. exp_015 should become `_v2` the next time it is touched — not now, since a run of it
     may be in flight and renaming the file mid-run would leave the executed copy naming a file
     that no longer exists. Fixing `exp_010`'s cell 08 also removed a pre-existing bug: it wrote
     `_v2__` into the results header, which is why the 10-12 v3 run's own results.md says v2.
  6. **matchms pinning defect fixed (exp_010 v4).** The v3 constraints file pinned every already-imported
     package, so matchms 0.33.1 (which wants a newer matplotlib than Colab's startup import) silently
     backtracked to 0.21.1 and nothing caught it. `_PINS` now pins `matchms==0.33.1`, matplotlib and its
     stack float, and cell 02 asserts the imported version. Any other notebook that installs matchms on
     Colab should carry the same assert.
- **REVIEWED 2026-10-13 — exp_016 ran (A100, 45.0 min) and SUPPORTED the ranker. Layer B's channel is decided.**
  One shared fold-1 query set (292 C2, recall 0.9555 at ±10 ppm) and one shared slate per (mode, K); no method
  got fallback filler. C2 MRR@25, ranker / analog / blind — mass: K4 0.9278/0.8856/0.7440, K64
  0.6984/0.5761/0.2738, K1024 **0.3780/0.2813/0.2476**; formula: K4 0.9346/0.8921/0.7489, K64
  **0.7635/0.6365/0.2836**. The ranker wins at every rung in both modes (+0.0967 mass K1024, +0.1271 formula
  K64, tie band ±0.010) and its matched-range slope is gentler (−0.0574 vs −0.0774 per doubling mass, −0.0428
  vs −0.0639 formula). What changed in the plan:
  1. **Build Layer B on the ranker.** Stop weighing exp_014 as the primary channel.
  2. **But the slope says ranking alone cannot carry a dense pool (idea_057).** The ranker loses ~0.069 C2 per
     doubling in mass mode; a PubChem ±10 ppm window is 1–2 orders of magnitude past K=1024, which puts C2
     near 0.1 whatever the ranker is. Every halving of the slate is worth ~0.07 C2 — the same order as the
     ranker's entire advantage over analog. **Candidate-set reduction (formula inference from the spectrum,
     retrieval filters, adduct/RDBE constraints) is now the highest-leverage Layer B direction.**
  3. **Analog propagation becomes a routing input, not a dead end (idea_056):** it overtakes the ranker on C1
     from mass K=16 up (0.4346 vs 0.2229 at K=1024), because an in-library structure hands it a near-identical
     reference spectrum (median best analog similarity 0.946). C1 n=44, so this is a hypothesis for fusion.
  4. **CORRECTION, and it propagated through this file:** the ±10 ppm train-pool window holds **~43 structures
     for a C2 query (median)**, not the ~4 repeatedly cited. The "~4" was 1/0.2590 read off exp_015's blind
     baseline — a mean reciprocal rank, not a candidate count. So **idea_050 was overstated**: exp_015's
     63-draw decoy slate held ~35 distinct negatives, not ~3. The sampling-with-replacement defect is real,
     the severity was not.
  5. **The train pool cannot support a dense-isomer experiment:** max 423 isomers per formula, median 1, none
     with ≥1024. Formula-mode slates plateau at ~44, which is why formula's usable K is 64. Real density can
     only come from an external DB — **idea_006 is the only way to get the absolute level**, and this run does
     not substitute for it.
  6. Internal-validity notes for reading the table: `blind` plateaus at ~0.25 by construction (its top-25 is
     the 25 nearest-mass candidates, which stop changing once the slate contains them), and mass mode turned
     out *harder* than formula mode at every matched rung — the opposite of the bracketing the notebook header
     claimed, because formula fill runs out while mass fill keeps packing a narrow mass neighbourhood.
  7. Cost facts for future planning: 1.63 s/query of shared evidence (my estimate was ~10 s), 45 min total
     against a 1.5–3 h estimate, and exp_014's `screen.npz` was reused rather than rebuilt.
- **exp_002 v5 (uncapped) ran and was submitted 2026-10-13 — `sub-1013-2`, public LB **0.149**, the same score.**
  `tier='Better'` (`cand_cap=None`) reproduced the capped v4 run exactly: C1-proxy 0.9306 to four decimals,
  400/400 full slates, 20.5 min against 20.8 — and then the leaderboard returned the identical 0.149. So no
  ±20 ppm same-adduct window in the test set holds more than 3,000 library spectra, **`cand_cap` is a dead
  knob at ppm 20 on this library**, and the 0.149 carries no cap artefact. Two spin-offs: the public LB is
  deterministic for identical predictions, which **retires idea_049's noise-floor submission** (that floor
  is zero, so no slot need be spent on it); and the v5 cell-04 prefix glob found `canonical_keys (1).parquet`
  by itself, so unlike v4 this run needed no hand edit.
  **Next submission = `notebooks/exp_002_layerA_submission_v6.ipynb`: `ppm_window` 20 → 30 and nothing else
  (idea_054).** It is the only Layer A lever left with real upside, because reordering is near its ceiling
  (the proxy is 0.9306) while recall is not — the 10 → 20 step moved the LB +17.3% relative on a +3.7%
  proxy move. Three window points say whether the window is still binding, and that same answer decides
  Layer B's ±10 ppm candidate windows (idea_053), which is worth far more than the Layer A tenth it buys.
  After it, **idea_055**: `train_ppm_quality` still drops 119,514 library spectra whose own annotated error
  exceeds 20 ppm, so a wider match window is partly self-limiting until that is loosened — a separate
  change, a separate submission (idea_049: one change per submission).
  **Dropped at J's instruction (2026-10-13): the submission-fingerprint idea.** No hashing anywhere.
- **exp_002 v7 ran and scored 0.149 for the third time (2026-10-14, `sub-1014-1`). LAYER A IS CLOSED,
  and the number is a ceiling rather than a coincidence.**
  `train_ppm_quality=None` at `ppm_window=20` restored the 119,514 filtered library spectra and the
  leaderboard did not move. idea_055 is REJECTED and closed. The decisive fact is the arithmetic, not the
  probe: the C1 proxy is **0.9306**, the implied hidden in-library share is 0.149 / 0.9306 = **16.01%**,
  and **even a perfect Layer A (C1 = 1.000) at that share scores 0.1601**. All remaining Layer A upside is
  ~**+0.011** against a public LB top of 0.484. The three identical scores are that ceiling being reached
  three different ways — cap removed, window widened, library filter lifted. **No further Layer A
  submissions.** Config settled: `similarity='entropy'`, `curate_top_n=128`, `ppm_window=20`, and leave
  `train_ppm_quality` at 20, the verified value.
  **Review caveat:** the notebook J uploaded is byte-identical in source to the repo's v7 but carries no
  outputs and no execution counts, so no executed copy was archived (rules §3.3 unmet) and this run's own
  cell-level numbers are unverified. The verdict rests on the LB score and on arithmetic that needs neither.
- **The project's binding constraint is now the external candidate database, and it is parked (idea_058).**
  ~84% of the leaderboard is molecules whose structure is not in `train.parquet` at all. By the competition's
  own class definition (§1), a Class-2 molecule is one whose structure is in PubChem/COCONUT **with no public
  spectra** — so a train-only candidate pool cannot contain it. exp_015 and exp_016 settled which Layer B
  channel to use (the learned ranker, C2 0.7387, beating analog propagation at every rung) and those numbers
  stand as measured: they rank a pool that holds the answer by construction of the C2 *proxy*. But on the
  hidden test **the ranker has nothing to rank** — its candidates come from 246,763 train-only structures.
  The ranker is necessary and currently inert. Licensing is not the blocker (COCONUT CC0, verified
  2026-10-11; PubChem public domain); the blocker is the competition-data-first decision of 2026-10-07,
  reaffirmed 2026-10-11, both taken **before** Layer A's ceiling was known. **This is J's call and it gates
  every remaining point.** If unparked: exp_005 pool → idea_057 (shrink the slate before ranking) → re-run
  the exp_015 ranker against it.

- **exp_002 v6 ran TWICE and was submitted twice (2026-10-13) — `sub-1013-3` and `sub-1013-4`, both
  public LB 0.149. The Layer A ppm window is settled at 20; idea_054 is CLOSED.**
  At `ppm_window=30` the C1 proxy came back unchanged to four decimals (0.9306) and the leaderboard
  returned 0.149, the same as ppm 20. The widening was real, not a config that failed to apply: cell 06
  took 1065 s and 1201 s against 780 s at ppm 20, so more candidates were scored and none of them
  converted into a better answer. Against the +0.022 the ppm 10 → 20 step bought, **the window curve has
  flattened — do not probe 40.** Layer A reordering was already near its ceiling; now its retrieval is
  too, at this library.
  **A slot was wasted and it was my notebook's fault.** J ran the file at `tier='Better'` and at
  `tier='Best'` and submitted both. `tier` only ever set `cand_cap`, and both of those tiers set it to
  `None`, so the two runs were byte-identical configurations and produced the same submission — and the LB
  is deterministic for identical predictions (established by sub-1013-2), so the two identical scores say
  nothing whatsoever about ppm 30. **v7 collapses the tiers to `Good` (capped, exploratory) and `Full`
  (uncapped, the submission tier) and asserts it in cell 01**, so a tier that changes nothing cannot
  absorb a slot again. The lesson generalises: a runtime-plan tier that does not change a knob is a trap,
  not documentation.
  **Next submission = `notebooks/exp_002_layerA_submission_v7.ipynb`: `train_ppm_quality` 20 → None at
  `ppm_window=20`, and nothing else (idea_055).** cell 04 names the constraint — `lib 2,420,094 (dropped
  119,514 by |ppm|>20)` — so 4.7% of the library, the rows whose own precursor annotation is sloppiest,
  never reach the matcher. That is a data-quality filter rather than the match tolerance, and it removes
  exactly the population a wide window was meant to catch: a wider window cannot retrieve a spectrum that
  was never loaded. Three outcomes, all informative — the LB rises and Layer A recall was capped at load
  time all along; it does not move and Layer A is finished, so every remaining slot belongs to Layer B;
  or it falls, which means those annotations are wrong often enough to pollute a ±20 ppm window and the
  filter is load-bearing rather than merely cautious.
  Also confirmed, correcting an earlier note of mine: the keys Dataset needed no action for these runs.
  It holds only `canonical_keys (1).parquet`, the v6 prefix glob found it, and 275,810 of 276,005
  structures came from that cache with 1,693 canonicalized on the fly. The Drive-side rename to the exact
  name still matters for the Colab notebooks (exp_014/015/016 open the literal path), not for Kaggle.

- **exp_016 v1 CRASHED on its first run (2026-10-13), fixed as `exp_016_pool-density-ladder_v2.ipynb`.**
  Cell 07 raised `ValueError: mode='formula' needs formula_ids` on the first `formula` pass. My bug, in
  the notebook rather than the module: `slate_for` passed `formula_ids=None` whenever the query's
  formula was missing from the pool's isomer index, and `ladder.densify` rejects `None` as a forgotten
  argument. But a formula the pool knows no isomers for is a real property of the pool — every C3
  query is absent from the pool entirely, and a train row can carry a missing or differently spelled
  formula — so v2 passes an empty array for those queries and `formula` mode gives them a window-only
  slate, whose real size is recorded and whose rung the cell-08 usable-K gate drops from the decision.
  `src/casmi/ladder.py` is deliberately untouched: its `None` guard still catches a real caller error
  (there is now a test pinning that an EXPLICIT empty array is legal), and not changing the stamp means
  cell 06's shared evidence on Drive still resumes, so the re-run skips the expensive modified-cosine
  pass. Reminder from this: the mass pass runs first, so a `formula`-only defect survives any smoke test
  that stops after one mode.
- **SCORED 2026-10-13 — sub-1013-1: public LB 0.149 (exp_002 v4, Layer A with exp_010's winner), up from 0.127.**
  Reviewed SUPPORTED. C1-proxy CV 0.9306 (150 np-examples molecules), 20.8 min on Kaggle CPU of a 9 h budget,
  400/400 rows with all 25 slots, internet off. **The interesting part is the mismatch:** the LB rose +17.3%
  relative while the C1 proxy rose only +3.7% (0.8976 → 0.9306). Reordering cannot do that, so most of the lift
  is **retrieval** — the ppm 10 → 20 widening pulling in hidden molecules whose precursor error exceeds 10 ppm,
  which exp_010's dev set could not see (its retrieval@25 was 0.9792 for all 14 configs). Two consequences:
  **idea_052** (one submission with entropy at ppm 10 separates the scorer from the window — the two moved
  together, so neither is attributed) and **idea_053** (`exp_014`, `exp_015` and `exp_016` all hard-code
  `candidate_ppm=10`; if the hidden test needs 20 ppm, every Layer B channel is discarding true answers before
  any ranker sees them, and ranking cannot recover a candidate that was never retrieved). Implied hidden
  in-library share **16.0%**, consistent with the earlier 14–16%, so ~84% of the leaderboard remains Layer B/C.
  Also: entropy cost 0.61 s/spectrum against v3's cosine 0.66 s — the exp_010 "entropy is ~5.7x per pair" worry
  does not materialise here, and the cell-06 budget probe never fired. One process miss on my side: **no
  predicted LB was written before submitting** (rules §7), which is the one number that calibrates the proxy.
  `notebooks/exp_002_layerA_submission_v5.ipynb` is the follow-up (tier `Better`, so the 3,000-candidate cap
  comes off; cell 04 now finds the key cache by prefix, since the Dataset holds a duplicate
  `canonical_keys (1).parquet` that forced J to hand-edit the cell mid-run; cell 11's stale `_v3` name fixed).
- **BUILT 2026-10-13 (PR pending, not yet run) — `notebooks/exp_016_pool-density-ladder.ipynb` executes idea_051.**
  The head-to-head exp_014 (analog propagation, C2 0.5444) vs exp_015 (learned ranker, 0.7387) was run on
  different molecule samples and different blind baselines, so it is indicative, not controlled. exp_016
  scores both — plus a spectrum-blind mass baseline — on ONE fold-1 query set and ONE candidate slate per
  (mode, K), grown from the natural ±10 ppm window (~4 structures) to 1,024 in two modes: `mass` (nearest
  neutral mass, optimistic, decoys stay mass-separable) and `formula` (true isomers only, pessimistic).
  **The measured quantity is the slope, not the score** — no number from it is an LB prediction, since every
  candidate still comes from the train-only pool and C3 recall is 0 by construction.
  Pre-registered: ranker wins both modes at the largest usable K by more than ±0.010 ⇒ SUPPORTED (build the
  ranker); analog wins both ⇒ REJECTED; both inside the band ⇒ TIE, resolved to the ranker on inference cost;
  modes disagreeing ⇒ INCONCLUSIVE. Fairness: identical slate per rung, **no fallback filler for anyone**
  (exp_014 and exp_015 both padded to 25 in their own runs), identical tie-breaks, and the report fold is
  disjoint from exp_015's fold-0 checkpoint selection. Slates are never padded or sampled with replacement —
  that defect is exactly idea_050 — so rungs the pool cannot fill are reported at their real size and
  excluded from the decision. Costs one pass of exact modified cosine (~2.5 s/spectrum) and one pass of
  ranker forwards, reused by all 10 rungs, so it is ~2–4h on an L4/A100 **High-RAM** (two fingerprint
  representations of 246k structures). New shared code: `src/casmi/ladder.py` (+9 tests). Requires
  `ckpts/exp_015/{single,merged}_best.ckpt` on Drive and reuses `ckpts/exp_014/screen.npz` read-only.
- **NEW (2026-10-11):** Run exp_014 first after confirming the exp_004 v3 canonical cache; then run exp_015. Both must report C1/C2/C3/all and candidate recall. C3 is unreachable under the train-only pool by construction; log the limitation. Use executed results before adding experiments.csv entries.

## 10. Reading list
MassSpecGym (NeurIPS'24) · DreaMS (Nat Biotech'25) · MIST + MIST-CF (Goldman'23) · DiffMS (Bohde'25) · FlowMS'26 · MARLIN'26 · MS-BART'25 · MSAnchor (AAAI'26) · FRIGID'26 · ICEBERG/SCARF (forward simulation rerank) · spectral entropy (Li, Nat Methods'21) · survey: "De Novo Structure Prediction from Tandem MS" (2026) · Spec2Vec / MS2DeepScore

## 11. Latest research session — 2026-10-13 (America/New_York)
- Reviewed GitHub main at `11648183513694d2bec703a654f149202c1b5cb1`, including recent PRs 50–54, binding rules, ledgers, research notes and exp_015/016 sources. This research update is based on that same current main; earlier ledger entries remain historical evidence, subject to the interpretation corrections below.
- Confirmed recorded public LB **0.149** after entropy/20-ppm baseline; later cap/window/filter probes did not improve it. v7's executed outputs remain missing. Own exp_015 ranker recorded C2-proxy **0.7387**, and controlled exp_016 supports ranking over analog propagation (mass K1024: **0.3780 vs 0.2813**).
- Interpretation corrections: LB/C1-proxy division does not identify hidden class proportions or prove a 0.1601 ceiling. exp_016's answer-inserted synthetic slates and true-formula diagnostic are not a deployable coverage estimate; its density slope must not be extrapolated into an external-pool score. The previously quoted ~4 candidates was corrected remotely to median ~43.
- User intent reaffirmed: train our own weights; competitor notebooks only supply ideas. Latest remote database hold remains in force. No external data, weights, candidate tables or code adopted/downloaded.
- Recommendation: calibrated precise-peak multi-spectrum encoder → competition-only error-aware fingerprint-to-structure decoder → multi-hypothesis formula conditioning → own forward-spectrum reranker. First run oracle-versus-predicted-input diagnostics on a newly reserved report fold. Training-only masked pretraining and distinct hard negatives are conditional improvements.
- Added unexecuted ideas **059–065**, continuing the reviewed GitHub numbering. IDs were reconciled against current main before publication. No experiment ID reserved; no notebook changes included.
- Full evidence, primary research, license checks, proposed gates and estimated compute: [TRAINING_RESEARCH_2026-10-13.md](docs/TRAINING_RESEARCH_2026-10-13.md). **0.5 is a stretch target; no verified path to it is claimed.** No training, tests or submissions launched; documentation-only session.

### §7 supplement — external code sources inspected, not adopted (2026-10-13)
| Asset | Type | Source license read | Status / provenance |
|-------|------|---------------------|---------------------|
| MIST | Code | [MIT](https://raw.githubusercontent.com/samgoldman97/mist/main_v2/LICENSE.md) | Source license permits commercial use and redistribution with notices; no code/weights imported; dependency and asset-version audit required before use |
| MIST-CF | Code | [MIT](https://raw.githubusercontent.com/samgoldman97/mist-cf/main/LICENSE) | Source license checked only; published enumeration uses SIRIUS, which is not approved; pretrained data/weights not adopted |
| ms-pred | Code | [MIT](https://raw.githubusercontent.com/coleygroup/ms-pred/main/LICENSE) | Source license checked only; no checkpoints imported; NIST-trained variants excluded; proposed training uses competition folds only |
| DiffMS | Code | [MIT](https://raw.githubusercontent.com/coleygroup/DiffMS/master/LICENSE) | Source license checked only; external pretraining corpora/checkpoints not approved or downloaded |
| MolForge | Code/work | [CC BY-SA 4.0](https://github.com/knu-lcbc/MolForge/blob/main/LICENSE.md) | Not an NC license; share-alike compatibility/dependencies need review before code adoption; independent decoder proposed |
| FRIGID / CoRe-Gen | Method references | FRIGID README states Apache-2.0; CoRe-Gen artifact license unverified | Research only; no implementation approval, weights or data adopted |

Competition data remains eligible for our own training under the remote rules §5 exception. No new external training asset is marked eligible by this research review.


## 12. Own-weights experiment notebooks — 2026-10-14 (authored, not run)
- **exp_017** implements a molecule-level multi-spectrum fingerprint encoder, calibrated bit head, rank-only controls, precise-peak/metadata ablations, distinct mass-window negatives, and a fold-2 report with fold-4 calibration. It uses exp_004 v3 keys/folds; train folds are 0/1/3.
- **exp_018** implements bounded competition-only formula enumeration/scoring and retains up to five hypotheses. It reports enumeration retention and formula recall separately; it is not a structure metric by itself.
- **exp_019** implements a random-init fingerprint/formula-conditioned SMILES decoder, training-fold OOF bit-error corruption, separate oracle diagnostics and a deployable predicted-input arm, then compares against frozen Layer A. Run exp_017 → exp_018 → exp_019.
- Review fixes: fold conflicts are checked before deduplication; molecule precursor mass is aggregated over available adduct observations; fragment neutral losses account for precursor charge; formula priors are normalized before combining with length-normalized decoder scores; formula feature caches include source identity.
- All three remain **built, not executed**. No CV metrics, leaderboard result, or 0.500 forecast are claimed. Do not add experiments.csv rows until an executed notebook is reviewed. External candidate databases remain on hold; no competitor/NIST data, weights, or artifacts were used.
- PyTorch source code is licensed BSD-3-Clause ([license](https://github.com/pytorch/pytorch/blob/main/LICENSE), checked 2026-10-14); all experiment weights are newly initialized and trained on competition data. Full GPU tests remain pending the Colab runtime.

## 13. Parallel avenues and external-database license correction — 2026-10-14, validation revision 2026-10-15
- **Supersedes the broad claims in the earlier idea_058 and §6/§9 notes.** The full COCONUT and PubChem downloads are **not pre-approved**. [COCONUT's README](https://github.com/Steinbeck-Lab/coconut/blob/main/README.md) says licenses vary by source, and its [maintainer advises filtering restricted-source records](https://github.com/Steinbeck-Lab/coconut/issues/767). [PubChem's downloads guidance](https://pubchem.ncbi.nlm.nih.gov/docs/downloads) notes contributor-specific reuse limits. Before using any slice, identify source/provenance for each record, verify commercial use and redistribution, exclude restricted records, and record the exact eligible slice in §7. exp_005 remains on J's hold. No external database or weights were adopted here.
- Built four independent, **unexecuted** notebooks: exp_020 mass-constrained analog graph edits (idea_067); exp_021 pool-excluded fingerprint supervision (idea_066); exp_022 bounded fragment explanation on fixed proxy slates (idea_045); exp_023 same-molecule spectral contrastive warmup (idea_068). Each uses competition data and exp_004 v3 folds/keys. Training arms start from our own random weights and use no public-notebook assets. The CPU notebooks can run alongside the GPU notebooks when Drive, RAM, and quota permit; exp_021 and exp_023 are independent of exp_017–019 and of each other.
- **Validation revisions (2026-10-15):** exp_021–023 are now `_v2`. They sample held-out report molecules randomly within novelty class using a recorded seed (the prior slice took the first sorted keys), support run-time choice of report/calibration folds with training folds derived from the remaining three folds, and isolate caches/results by fold pair, seed, and tier. Better reports up to 300/class; Best uses all available training-role keys/pairs for exp_021/023. Rotate report folds across separate runs before making broad claims; a single run still evaluates only one held-out fold. exp_022's candidate slate remains the same train-derived answer-present proxy for its two score arms, so it does not measure hidden-test candidate recall or absolute leaderboard performance.
- The notebooks print measured runtime estimates, save durable progress/checkpoints, report C1/C2/C3/all where structure ranking applies, and archive executed copies/results. They have not run; no metric or leaderboard improvement is claimed. Keep `experiments.csv` unchanged until reviewing executed copies. The next action is to run CPU exp_020/022 and GPU exp_021/023, beginning with their Better tier and scaling according to measured runtime and gates.
- The notebooks print measured runtime estimates, save durable progress/checkpoints, report C1/C2/C3/all where structure ranking applies, and archive executed copies/results. They have not run; no metric or leaderboard improvement is claimed. Keep `experiments.csv` unchanged until reviewing executed copies. The next action is to run CPU exp_020/022 and GPU exp_021/023, beginning with their Good or Better tier as stated in each header, and inspect measured gates before scaling.

## Latest local session — exp_017–019 repairs, 2026-10-14
- Reviewed completed Better/A100 runs: exp_017 provisional, exp_018 rejected (5/300 formula retention), exp_019 rejected (zero deployable candidates; no fusion gain). Detailed evidence: [review](docs/REVIEW_EXP017_019_2026-10-14.md). Original notebooks in Downloads and prior Drive artifacts remain unchanged.
- Built versioned v2 notebooks and reusable fixes for report-fold calibration, metadata ablation, independent candidate masses, complete bounded formula enumeration, realistic soft decoder inputs, validation-based checkpoints and formula-constrained beam search.
- Separate `ckpts/exp_NNN/v2` artifacts and shared code/data/split identity guards prevent stale v1 reuse. Execute exp_017 v2 → exp_018 v2 → exp_019 v2; start Better/A100. Decoder end-to-end evaluation is gated on calibration formula coverage and oracle generation.
- Validation: 33 focused tests passed; metric self-test passed; three static prechecks clean. Broader suite 135 passed / 5 environment or test-isolation failures, detailed in review. No competition rerun or new performance claim. Fold 2 is a previously inspected regression set.
- CPU-only PyTorch 2.14.1 installed solely into ignored local `.test_deps` for tests (existing PyTorch code eligibility; no pretrained weights). Notebook training remains Colab, RDKit 2026.03.3. No external datasets/models adopted.
- Original runtimes were 27.2 / 9.2 / 21.3 minutes on A100 80GB, much shorter than old header estimates. Revised work changes search and generation; new estimates remain provisional until benchmarks/reruns.
- Local changes only; no GitHub push, PR, merge, Kaggle upload or submission.

## PR publication — 2026-10-14
- At J's request, pushed `codex/repair-exp017-019` and opened [PR #58](https://github.com/jcrawf3494/casmi26/pull/58) against main. The PR contains the exp_017–019 v2 repairs and reviewed v1 results.
- Validation is unchanged: 33 focused passes, metric self-test and notebook prechecks passed; broader local-suite limitations are disclosed in the PR. Competition reruns remain pending. No merge or auto-merge was performed.

## PR publication — 2026-10-16
- At J's request, pushed `codex/repair-experiment-design` and opened [PR #60](https://github.com/jcrawf3494/casmi26/pull/60) against main for exp_017 v3, exp_020 v2 and exp_021 v3. Validation and remaining competition reruns are documented above and in the PR. No merge or auto-merge was performed.
