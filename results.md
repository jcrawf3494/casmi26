# results.md — experiment index (rules §3.2)

One line per executed experiment, newest last. Full write-ups live in
`executed_experiments/<exp_id>/results.md`, with any audit beside them as `review.md`.

| exp | executed notebook | CV | LB | verdict |
|-----|-------------------|----|----|---------|
| exp_001 | exp_001_eda__20261004-1949.ipynb | n/a (EDA) | n/a | SUPPORTED — heterogeneity + instrument gap both large; 0.127 flagged as a pessimistic floor pending idea_021 |
| exp_003 | exp_003_similarity-ceiling__20261007-0147.ipynb | none usable (cell 07 MRR 0.9250 is INVALID-SETUP, see review.md B1) | n/a | REJECTED on the primary claim (modified cosine 0.1296, not materially above 0.127) — decision CONFIRMED: idea_015 stays critical-path |
| exp_004 | exp_004_cv-harness_v2__20261007-0327.ipynb | n/a (harness); blind floor C1 0.137 | n/a | SUPPORTED, harness TRUSTWORTHY (Best v2, full 275k) — 4,370 raw!=canonical, cell 07 5/5, full canonical_keys.parquet cache built |
