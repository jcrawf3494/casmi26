# results.md — exp_001 (EDA)
- notebook: exp_001_eda__20261004-1949.ipynb
- date: 2026-10-04 · run: 20261004-1949 · elapsed: 1.9 min
- hardware used: CPU High-RAM (estimate was 30–60 min; full 2.5M ran in 1.9 min — EDA is far cheaper than estimated, recalibrate)
- code version: tracked via VS Code git history (no per-run hash in Drive-only flow)
- eligibility: competition data only (OK). No external assets.

## Hypothesis
Library heterogeneity (nulls, ppm error, CE conventions) and the timsTOF↔other-instrument
gap are large enough to require per-library handling. Decision driven: which knobs Layer A
tunes first, and whether domain adaptation (idea_015) is critical-path.

## Key numbers (with cell refs)
- **Data sanity (cell 04):** mz/intensity arrays 100% aligned; base peak == 1.0 for 100% of a 20k probe. Spectra arrays are clean.
- **Null map (cell 04):** `collision_energy_ev` missing varies hugely by library — drug_plus/gnps/masaryk 100% null, spectraverse 92%, msdial 42%, mona 17%, riken 9%, massbank 2%; enveda libs 0%. The scalar `base_peak_intensity` column is null in most libraries (arrays are the reliable source).
- **ppm error (cell 07):** overall |ppm| p99 = **2884** — garbage tails. Median is sane everywhere (~0.6–3.8), but p99 blows up in the aggregator libs (riken 117k, gnps 78k, drug_plus 76k, mona 54k, massbank 11k). The timsTOF-style libs are tight: enveda-180 p99 4.4, enveda-np-examples 6.6, masaryk 4.0, msdial 6.0, spectraverse 4.9.
- **Instrument gap (cell 08):** same-compound cross-library cosine median = **0.127**, different-compound = 0.000. (Naive 0.01-Da binned cosine, no CE match, no cleaning.)
- **Candidate density (cell 09):** within ±10 ppm of a test precursor, **median 445** train spectra (p90 1311, max 2086). Precursor mass alone does not isolate a candidate.
- **top-N intensity capture (cell 09):** 16 peaks → 91.5%, 32 → 95.5%, 64 → 97.8%, 128 → 99%.
- **Adduct mix (cell 06):** test is 79% `[M+H]+` (959/1213), then `[M-H]-` (193), `[M+Na]+` (22), `[M+CH2O2-H]-` (31). 85.7% of train spectra sit on a test adduct (cell 05).
- **Mass range (cell 05):** recomputed test neutral mass **246–439 Da, median 327** — much narrower than the doc's stated 157–1,159 (median 348 matches, so the recompute is sound; the test distribution in hand is just tighter).

## Verdict — SUPPORTED (with one caveat)
Heterogeneity and the instrument gap are both large and demonstrably warrant per-library
handling:
- The `precursor_error_ppm` field is unusable raw in the aggregator libraries → **idea_016 confirmed**: filter/recompute per library, don't trust the column globally.
- CE is absent for 40–100% of several libraries → CE conditioning (idea_014) is supply-limited; can't rely on it uniformly.
- Same-compound cross-instrument cosine of 0.127 is alarmingly low → directionally supports **idea_015 (domain adaptation) as high priority**.

**Caveat (reduces confidence in the gap magnitude, not its direction):** cell 08 used a
naive exact-bin cosine with no m/z tolerance and no CE matching. Layer A will use matchms
modified cosine / spectral entropy, which tolerate fragment shifts and will score higher.
So 0.127 is a pessimistic floor, **not** the Layer A ceiling. Re-measure the gap with
modified cosine (and CE-matched pairs) before treating cross-instrument matching as hopeless
or committing A100 time to idea_015 (see idea_021).

## What changes in the plan
1. Layer A curation default: **top-64 to top-128 peaks** (64 already keeps 97.8% intensity); make it a tunable, sweep on enveda-np-examples (idea_005).
2. Candidate DB (idea_006): the real test mass range is ~246–439 Da. Slice COCONUT/PubChem to roughly **200–480 Da (+ margin)**, far smaller than the doc's 150–1,200 — faster lookup, less memory. Confirm before building.
3. Prioritize **positive-mode `[M+H]+`** matching first; it covers 79% of test.
4. ppm handling: a ±10 ppm *candidate window* on precursor m/z is fine; the *error column* needs per-library filtering/recompute (idea_016).
5. Before idea_015 goes critical-path, run the modified-cosine gap re-measure (idea_021).

## Next actions
- exp_002 (Layer A baseline) proceeds, using the curation + positive-mode priorities above.
- Add idea_021 (modified-cosine gap re-measure) ahead of any idea_015 build.
- Recalibrate runtime estimates: full-train EDA is ~2 min, not 30–60 min.
