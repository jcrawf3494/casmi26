# exp_110 v1 — isotope satellites

Author: J. Reviewed 2026-11-18.

**Hypothesis (idea_175):** if peak lists keep +1.003 Da satellites at about 1.07% per carbon, they carry carbon-count evidence for formula hypotheses.

**Run:** `ckpts/exp_110/v1/20261118-0511`, Colab CPU, casmi code v30 / `6cd1304`, RDKit 2026.03.3. Cells 1–5 in order, no errors, 2.6 min (plan 15–60). Same labelled sample as exp_109 (18,757 spectra) plus a label-free pass over 1,213 test spectra. The notebook prints only `MEASURED`; numbers below are from the run's `metrics.json`, which J printed afterwards.

**Numbers (strong assigned peaks, intensity ≥ 0.05):** satellite rate = share with a +1.003355 Da peak within 3 mDa; ratio = median observed satellite/parent over 1.07% × nC.

| subset | n | satellite rate | ratio vs expected |
|---|---|---|---|
| timsTOF positive / negative | 1,850 / 717 | 0.797 / 0.535 | 0.90 / 0.65 |
| enveda-180 positive | 1,060 | 0.844 | 0.98 |
| enveda-np-examples positive | 790 | 0.712 | 0.74 |
| test, label-free (all timsTOF) | 1,213 | 0.735 | n/a |
| pluskal_ms2 / masaryk / Orbitrap positive | 1,200 / 645 / 2,552 | 0.044 / 0.022 / 0.058 | 0.03 / 0.04 / 0.05 |
| other libraries | 194–1,924 each | 0.08–0.32 | 0.58–1.16 |

**Verdict: SUPPORTED on the test instrument.** timsTOF peak lists keep satellites at close to the per-carbon intensity, and the test spectra show the same rate. Most other libraries are largely deisotoped. Only medians are reported, so how precisely one spectrum pins down a carbon count is not measured. Decision: a carbon-count term for formula hypotheses is worth testing, trained and checked only on enveda / timsTOF spectra.

**Eligibility:** competition data only; test read label-free.

**Next:** idea_193 (formula hypotheses with the exp_109 correction and a carbon-count term), measured as formula accuracy on enveda train spectra.
