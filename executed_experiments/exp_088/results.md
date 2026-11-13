# exp088 v3 failure review — 2026-11-13

Author: J

Executed source: exp_088_hard-baseline-replay_v3__20261113-0430.ipynb. Full supplied log retained alongside it. Code8af1dee/v20; RDKit2026.03.3; Kaggle Python3.13.16/Torch2.11CUDA.512 molecules/4,996 spectra. No complete evidence ZIP or benchmark MRR; C1/C2/C3/all unavailable, no LB.

Runtime failure at about23,309.7s (6h28m30s), original inner cell48, assertion `Engine 2 did not cover all active molecules`. Engine2 completed509 lists, 6,013s/6,022s in logs; main pipeline emits512 rows. ICE/GL/N1 report successful completion. This is distinct from v1 exact_mass and v2 memory failures. Pip dependency warnings were nonfatal. The510-molecule simulator input is a separate coverage count, not Engine2's509 lists.

Source establishes that Engine2 creates one record per input molecule, but score_molecules omits empty candidate slates and its output wrapper skips those keys. The final assertion requires one Engine2 response per active molecule. A successful empty slate therefore appears indistinguishable from incomplete execution. The logs do not print the three omitted ids or distinguish unknown neutral mass from empty10/30ppm windows.

V4 retains original cell48/50 assertions. The Engine2 child verifies every input was attempted and returns explicit empty lists only for records with zero candidates; it verifies score lengths/finiteness for scored records. A per-molecule receipt records exact reasons and is checked immediately after the subprocess. No candidates are injected, no molecules dropped, no fusion coefficients changed. Earlier exact_mass compatibility and streaming observer fixes retained. Fresh code publication required. Preflight compiles the exact frozen-source adapter before reference filtering, and failures archive partial evidence separately without pretending it is complete or resumable.

Only the notebook and logs were supplied; intermediate files are unavailable here. A rerun is required unless actual Kaggle Output artifacts can still be recovered. No automatic continuation from these logs is claimed. Full real-data rerun was not performed locally.

Validation:25 focused tests passed after fixture updates;148 passed/2 skipped in the earlier combined run, including bounded-memory and baseline/post079 regressions. Both original coverage assertions remain. Notebook precheck/loader/metric checks pass. Full Kaggle execution remains untested.
