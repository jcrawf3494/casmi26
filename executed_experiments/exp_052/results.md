# exp_052 — comparison asset export: COMPLETED, parity passed

**Author:** J · **Run:** 2026-11-03, Colab CPU High-RAM, ~55 min wall ·
**Code:** 8a57e93f4e36 · **Run folder:** `ckpts/exp_052/v1-comparison-export/20261103-1306`

**Outcome: the package is built and its score parity passed.** No training, no upload, no
leaderboard submission. The exp_046 and exp_050 source directories were read only.

## Result

- **Export parity PASSED**, max absolute difference **1.9e-06** over 2 calibration candidates and
  16 spectra, against the completed exp_050 v2 replay's cached raw scores
  (`scores/calibration/C2/AEWHYWSPVRZHCT.json`). The run also requires the parity candidates to
  come from the *packaged* bank rather than be re-enumerated, so a passing parity confirms the
  shipped `saved_fragments.zip` reproduces exp_050's own features.
- **81,048 fragment vocabularies packaged**, plus both final model states extracted from the
  exp_046 resumes, both original screening weight/vector pairs, the mass-sorted pool, the
  graph-valid mask and the frozen calibrated settings.
- **Upload ZIP:** `ckpts/exp_052/v1-comparison-export/20261103-1306/casmi26-forward-comparison-v1.zip`

## What this run cost, and what the three failures before it taught

The fragment bank is 81,048 files of ~1.4 KB on a Drive mount that charges per request, and the
step that packages it failed three times before this run. The record, because each failure had a
different cause and only the third diagnosis was right:

1. **17h19 projected** — serial `zipfile.write`, one file at a time, 1.29 files/s.
2. **`FileNotFoundError` on a bank holding 81,048 files** — `glob` returned empty on a cold mount.
   A settled listing was necessary but not sufficient.
3. **`OSError [Errno 5]`** — the mount refuses to *enumerate* that folder outright, which no
   retry of a listing fixes.

This run shows all three fixes working:

- **The listing settled through EIO:** `['errno 5', 'errno 5', 81048, 81048]`. It hit the refusal
  twice, kept trying, and got a stable non-empty answer rather than reporting a missing bank.
- **The rate probe was honest.** It measured **13.1 files/s** on files the run had not touched and
  projected 103 minutes. Compare the two earlier estimates: a latency *simulation* predicted a
  30.9x speedup that never materialised, and a benchmark that sampled the head of the sorted list
  reported 2,215 files/s because every file it timed was already in the mount's cache. 13.1 is
  about double the 6.77 measured before the per-file `stat` was dropped, which is what dropping
  one of two round trips per file should buy.
- **Actual wall time ~55 min**, inside the projection. Staging to local disk made the step
  resumable, which it never needed to be in the end.

## Next step, and one caveat that belongs with it

Upload the ZIP as the **private** Kaggle Dataset `casmi26-forward-comparison-v1`, then open exp_053
on Kaggle GPU T4 with internet OFF, fill `CONFIG['dataset_versions']` with the actual attached
version integers, and run the full dry run at `write_submission=False` before scoring.

**exp_053 is not an increment on the 0.244 champion.** Its config carries no `prior_lam` or
`source_prior` and it does not load `casmi26-ranker-b` — the exporter supplies wildcard-046 finals
instead. It does keep the champion's fusion (`fusion_tau` 0.7, leads 3/3, 20 ppm library). So a
score below 0.244 is **not** evidence against forward evidence; three things differ at once and
the result cannot attribute a difference to any of them.

**Eligibility:** own competition-trained weights, registered COCONUT (CC0 / CC BY 4.0, ruling
743234), no NIST, no competitor artifact. Keep the Dataset PRIVATE — it contains our structure and
key tables.
