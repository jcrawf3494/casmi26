# exp_085 mass/adduct diagnostic — reviewed 2026-11-10

Author: J

Five ordered cells, RETRIEVAL_DIAGNOSTIC; codev18/ff8e2be90d3b,RDKit2026.03.3,ColabCPU;run20261111-0414. Calibration chooses median neutral mass,5ppm,0offset;64/64 answers retrieved,mean9353.90625 source rows. No held-out summary or reranked MRR printed; C1/C2/C3 MRRnull. Existing public assets/v9 working assumption retained; elapsed not printed.

Verdict: diagnostic completed; production change remains inconclusive. Counts are source rows, not unique structures, and cohort is exposed/library-hit. Next inspect saved mass_summary.parquet for report recall and alternatives before proposing any mass-window change. No rerun needed.

## Saved report summary — 2026-11-11

Frozen median5ppm/0offset: report62/64 confirmed,63/64 upper bound;mean7583.453125 source rows. Median10/15/30ppm at0offset each confirm63/64;mean11279.9375/15304.359375/27486.875 rows. Calibration perfect recall did not transfer. 5ppm uses32.77% fewer rows than10ppm;30ppm adds2.44x rows without observed recall gain. No ranking/runtime measurement. Alternative-adduct policy gives lower report recall and higher counts; it is not a guaranteed superset of observed centers. No configuration reaches64/64 on report in captured sources. Do not tune offset on report or change production from this small exposed cohort. No rerun needed; per-molecule artifact needed to identify failures.
