# exp_109 v1 — m/z offset by library, mode and instrument

Author: J. Reviewed 2026-11-18.

**Hypothesis (idea_174):** positive-mode m/z reads about 0.5 mDa high (host thread 743395); per-library residuals against true-formula assignments size the correction.

**Run:** `ckpts/exp_109/v1/20261118-0513`, Colab CPU, casmi code v30 / `6cd1304`, RDKit 2026.03.3. Cells 1–5 in order, no errors, 2.1 min (plan 10–40). Best tier: up to 2,000 spectra per library, 18,757 of 19,836 sampled spectra usable. The notebook prints only `MEASURED`; numbers below are from the run's `metrics.json`, which J printed afterwards.

**Numbers (median residual, observed − theory, mDa):**

| subset | n | precursor | fragment |
|---|---|---|---|
| timsTOF positive | 1,850 | +0.707 | +0.150 |
| timsTOF negative | 717 | +0.204 | −0.042 |
| enveda-180 positive / negative | 1,060 / 331 | +0.718 / +0.258 | +0.122 / −0.029 |
| enveda-np-examples positive / negative | 790 / 386 | +0.672 / +0.166 | +0.222 / −0.066 |
| other libraries (positive, 9 libraries) | 645–1,924 each | −0.033 to +0.165 | −0.091 to +0.175 |

Positive minus negative fragment offset, all libraries: 0.115 mDa (electron mass 0.549).

**Verdict: SUPPORTED, narrowed to the test instrument.** The offset is real and close to the reported size (+0.7 mDa precursor in positive mode, about +2 ppm at the test's median 348 Da), but only on timsTOF / enveda spectra; the other libraries sit near 0. Negative mode is also high (+0.2 mDa), so it is not an electron-mass sign error. The test is 100% timsTOF. Fragment residuals use the nearest of up to 300k subformulae and are pulled toward 0, so they are lower bounds. Decision: correct test m/z (about −0.7 mDa positive, −0.2 mDa negative) wherever matching is tighter than a few ppm (formula hypotheses, fragment annotation); the 10 ppm candidate window is barely affected.

**Eligibility:** competition data only.

**Next:** idea_193 measures whether the correction improves formula hypotheses on enveda train spectra.
