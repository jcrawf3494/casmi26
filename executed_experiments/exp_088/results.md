# exp088 v3 failure review — 2026-11-13

Author: J

Executed source: exp_088_hard-baseline-replay_v3__20261113-0430.ipynb. Full supplied log retained alongside it. Code8af1dee/v20; RDKit2026.03.3; Kaggle Python3.13.16/Torch2.11CUDA.512 molecules/4,996 spectra. No complete evidence ZIP or benchmark MRR; C1/C2/C3/all unavailable, no LB.

Runtime failure at about23,309.7s (6h28m30s), original inner cell48, assertion `Engine 2 did not cover all active molecules`. Engine2 completed509 lists, 6,013s/6,022s in logs; main pipeline emits512 rows. ICE/GL/N1 report successful completion. This is distinct from v1 exact_mass and v2 memory failures. Pip dependency warnings were nonfatal. The510-molecule simulator input is a separate coverage count, not Engine2's509 lists.

Source establishes that Engine2 creates one record per input molecule, but score_molecules omits empty candidate slates and its output wrapper skips those keys. The final assertion requires one Engine2 response per active molecule. A successful empty slate therefore appears indistinguishable from incomplete execution. The logs do not print the three omitted ids or distinguish unknown neutral mass from empty10/30ppm windows.

V4 retains original cell48/50 assertions. The Engine2 child verifies every input was attempted and returns explicit empty lists only for records with zero candidates; it verifies score lengths/finiteness for scored records. A per-molecule receipt records exact reasons and is checked immediately after the subprocess. No candidates are injected, no molecules dropped, no fusion coefficients changed. Earlier exact_mass compatibility and streaming observer fixes retained. Fresh code publication required. Preflight compiles the exact frozen-source adapter before reference filtering, and failures archive partial evidence separately without pretending it is complete or resumable.

Only the notebook and logs were supplied; intermediate files are unavailable here. A rerun is required unless actual Kaggle Output artifacts can still be recovered. No automatic continuation from these logs is claimed. Full real-data rerun was not performed locally.

Validation:25 focused tests passed after fixture updates;148 passed/2 skipped in the earlier combined run, including bounded-memory and baseline/post079 regressions. Both original coverage assertions remain. Notebook precheck/loader/metric checks pass. Full Kaggle execution remains untested.


## v4 completed replay — reviewed 2026-11-13

Source: v4-exp-088-hard-baseline-replay.ipynb; preserved unchanged as exp_088_hard-baseline-replay_v4__20261113-1633.ipynb. Hypothesis: frozen-cohort replay reveals baseline mistakes and preserves evidence for matched comparisons.

Five code cells execute in order; workflow and final persistence finish AUDIT_COMPLETE with no exception outputs. Run ckpts/exp_088/v4/20261113-1633, code89c0cefd1d39 (built2026-11-13T16:22Z), RDKit2026.03.3; Kaggle offline. Papermill27,018.662873s (7h30m19s), within provisional7–9h plan. GPU scoring completed; accelerator metadata namesT4 but isGpuEnabled=False conflicts, and two devices are not printed in this notebook.

512molecules/4,996spectra; both Engine2 outputs512 responses (may include explicit empty slates), PubChem512. Public/v80 per-spectrum widgets both512/512. Library-hit flags173/512; not correctness counts. Rank2 overlay339 insertions; PARALLAX180 changed rows/6 changed leaders; documentation prior508 reordered lists; final mass lead10 moves. These counts describe different stage transitions and must not be added as unique improvements. Exact C1/C2/C3/all MRR, top1, recall25 and stage benefit are not printed; no new LB.

Verdict: execution/evidence production SUPPORTED by completion output; hypothesis about errors and improvement opportunities INCONCLUSIVE until saved results are inspected. Existing public-baseline v9 eligibility working assumption and unknown imported-model/library exposure retained; no new assets introduced. This is ranking/reference-exclusion evidence, not a deleted-structure C3 test.

Next: obtain NEW /kaggle/working/baseline_audit_evidence.zip (announced complete), or first evidence.json under this exact run for aggregate accuracy. Existing Downloads ZIP is old081 (128molecules) and must not be substituted. No rerun indicated. Archive contents and final25 completeness have not been independently inspected.


## v4 evidence archive reviewed — 2026-11-13

Source: C:/Users/Josh/Downloads/baseline_audit_evidence (1).zip, matched to run20261113-1633/code89c0cefd1d39. evidence.json complete=true; execution receipt512; reference_exclusion.json records4,996 removed reference rows/512keys. Archive has2,698entries; selected JSON/CSV/Parquet evidence inspected without executing bundled code. Huge source_windows table was not scanned.

All512 are C2 proxies; C1/C3 n0/null. Final MRR25=0.7477838161187771,top1=307/512 (59.9609%),recall25=503/512 (98.2422%):196answers at ranks2–25,9missing. Report128:MRR0.7571090367965367,top1=81,recall25=126; calibration128:MRR0.7870768229166667,top1=84,recall25=126. Saved final trace reproduces evidence.json aggregates.

Strongest diagnostic: core43 (main/PubChem list before Engine2 fusion) MRR0.9470641121031746,470top1,504recall; core45 MRR0.7509338155334249,291top1,503recall. Block includes reciprocal-rank Engine2 fusion AND forward rescoring; cannot attribute damage to either alone.185correct leaders lost/6gained;202RR worse/9better. Calibration/report deltas-.159295/-.189193. Automatic rank2 overlay core52→53 delta-.012188 (45worse/1better); combined outer20 documentation/mass/tail merge delta-.015621 (62worse/14better); final mass-lead adjustment+.005859 (6better/0worse; report delta0). These are sequential recorded effects, not isolated ablations or hidden gains.

Every one of9final misses has a source-membership witness (8main,1LOTUS-only among observed sources); two were present in earlier baseline lists then lost. Source truth-mass witnesses do not establish observed-mass retrievability, and unknown source coverage is not absence. No class3 generation conclusion. Example GSLKFMFHMNZQFO:rank1→3 at fusion→4 after rank2 overlay→5 final.

Engine2 receipt:509scored,3explicit empties; BUYIQQOPNXJNPG/XRWVBKJYXJAHIH no_neutral_mass,NUYUOVYMORENER empty_mass_window. Final raw and metric-key trace lengths:510lists25,2lists2 (JXTHNDFMNIQAHM,NUYUOVYMORENER), violating project full25 convention; diagnostic score remains usable. Earlier completion alone did not verify that convention.

Verdict SUPPORTED for exposing actionable ranking failures; upstream bundled-library/model exposure remains unknown, so0.9471 is not clean generalization or an LB forecast. Next: use existing evidence for fusion versus forward-rescore ablation, check inherited reference/cache exposure, repair final25 completion before production, and use matched088 ZIP for089. No expensive088 rerun or more input files needed for these findings. No production code/weights/submission changed.

Validation: read-only aggregation of saved metric-key traces matches saved final JSON; raw CSV list lengths independently agree. Optional full fresh RDKit re-canonicalization was stopped before completion; no fresh chemistry parity claim. No inference or bundled source was executed.
