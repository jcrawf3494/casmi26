# exp_041 v1 executed review — 2026-10-21

- Author: J · notebook `exp_041_query-profile_v1__20261021-2300.ipynb` · casmi stamp
  `d35e8d85f685` · key fingerprint `2979db353f27` · Colab CPU, tier Better, 1.6 min end to end
  (plan ~10 min), pandas 2.2.3, RDKit 2026.03.3.
- Path B. Eligibility: nothing new — our own exp_031 v3 output and the competition train table
  (§5 exemption), COCONUT CC0 / CC BY 4.0 host-cleared 743234 reached only through that saved
  report, and our own exp_027 weights. No NIST, no competitor assets.
- Hypothesis: exp_037's five-fold hit-rate spread across libraries survives taking out each
  library's pool coverage (a QUERY verdict), and no novelty gap of 0.020 or more survives
  standardising the classes onto one common library mix.
- Execution: 9 cells, in order, counts 1–8, no errors. 900 molecules, 1,448 (molecule, library)
  rows over 11 libraries, 14,134 train spectra. Overall hit rate 0.2189 / reachable 0.2800 /
  MRR 0.1115, identical to exp_031 v3 and exp_037, so the panel is the same ground.
  All five artifacts present under `exp_041/v1/e96d463b997880616a85`.

## Verdict: POOL — the hypothesis is rejected

| library | n | hit rate | **reachable** | hit given reachable | mean window |
| --- | --- | --- | --- | --- | --- |
| masaryk | 4 | 0.750 | 0.750 | 1.000 | 62.5 |
| enveda-np-examples | 5 | 0.600 | **1.000** | 0.600 | 103.4 |
| mona | 105 | 0.571 | **0.810** | 0.706 | 84.5 |
| massbank | 77 | 0.532 | 0.675 | 0.788 | 72.1 |
| riken | 154 | 0.532 | 0.760 | 0.701 | 84.6 |
| msdial | 77 | 0.519 | 0.779 | 0.667 | 64.5 |
| drug_plus | 23 | 0.478 | 0.609 | 0.786 | 63.3 |
| spectraverse | 88 | 0.330 | 0.375 | 0.879 | 45.0 |
| gnps | 433 | 0.303 | 0.370 | 0.819 | 67.4 |
| pluskal_ms2 | 467 | 0.141 | **0.176** | 0.805 | 89.6 |
| enveda-180 | 15 | 0.000 | **0.000** | n/a | 43.9 |

Across the 7 libraries above the size floor, **coverage spans 4.61×** (`pluskal_ms2` 0.176 to
`mona` 0.810) while **ranking-given-reach spans 1.32×** (`msdial` 0.667 to `spectraverse` 0.879).
Compared on the log scale, because the two factors multiply: 1.528 against 0.276, a factor of 5.5
in favour of coverage.

**So the five-fold library spread exp_037 found is the candidate pool, not the spectrum.** Once
an answer is in the pool, every library ranks it about equally well — the whole range is 0.67 to
0.88, and the two libraries at the extremes of *hit rate* (`pluskal_ms2` 0.805, `mona` 0.706) are
in the middle of ranking-given-reach, with `pluskal_ms2` the *better* of the two. idea_099's
premise — that spectrum quality is what separates the libraries — is wrong, and the diagnostic
that was built to confirm it refuted it instead.

The honest pool keeps a held-out structure only where COCONUT independently holds it, so
`reachable` here reads directly as **COCONUT's coverage of each library's chemistry**:
`enveda-np-examples` 5/5, `mona` 81%, `pluskal_ms2` 18%, `enveda-180` **0/15**.

This is exp_037's reach wall arriving from a second direction and naming its cause. Of the 0.781
wall, the part that varies between libraries is a database gap, not an evidence gap.

## Novelty: the gate says NOVELTY-REAL. It should not be believed.

| class | rows | crude | standardised | coverage |
| --- | --- | --- | --- | --- |
| C1 | 475 | 0.3474 | 0.3450 | 1.000 |
| C2 | 462 | 0.2771 | 0.2820 | 0.997 |
| C3 | 511 | 0.3386 | 0.3356 | 1.000 |

| pair | crude | standardised | CI95 |
| --- | --- | --- | --- |
| C1 − C3 | +0.0088 | +0.0094 | [−0.0449, +0.0631] |
| **C1 − C2** | +0.0703 | **+0.0612** | **[+0.0032, +0.1156]** |
| C2 − C3 | −0.0615 | −0.0528 | [−0.1074, +0.0041] |

The one thing here that **is** solid: standardisation barely moves any gap (0.070 → 0.061 on the
largest), so **novelty is not confounded with library**, `confounded` is false, and the C3 router
warning the notebook was built to print does not fire.

Everything else about this verdict is weaker than the word NOVELTY-REAL suggests, for three
reasons, two of which are defects on our side rather than findings.

1. **There is no mechanism for the gap to exist.** The CV-coverage thread's audit, which I have
   confirmed in the code, is decisive: the word `novelty` does not appear in `pool_cv.py` or
   `analog_pool.py` at all. `restrict_pool` and `honest_frame` remove **every** held-out
   structure from the train side of the pool and keep it only where COCONUT independently holds
   it — identically, whatever its exp_004 label. So in this harness the C1/C2/C3 label has no
   operational effect on the pool, the window, or the scoring. A difference between the strata
   can only be a difference in the *chemistry* of three arbitrary subsets of fold 4, which is
   also why exp_037's flat novelty cut was close to a tautology rather than a result. The right
   reading of +0.061 is a sampling difference between subsets, not a property of novelty.
2. **It does not clear the project's standing bar.** `novelty_verdict` requires the interval to
   exclude zero and the *point estimate* to clear the bar. Everywhere else here — exp_031,
   exp_032, exp_034, exp_037 — a result counts only when the **whole interval** clears it.
   C1−C2's lower bound is +0.0032, far below +0.020, so by the standing rule this reads
   INCONCLUSIVE, exactly as exp_034's oracle gate did. That inconsistency is mine and
   `novelty_verdict` should be brought in line before the module is used again.
3. **These rows are (molecule, library) pairs, not molecules.** A molecule in five libraries is
   counted five times, and molecules in many libraries are better covered, which is why the class
   means here (0.347 / 0.277 / 0.339) sit above exp_037's per-molecule hit rates
   (0.233 / 0.210 / 0.213). Standardisation handles the *mix*; it does not undo the multiplicity
   weighting. The two tables answer different questions and must not be compared cell for cell.

And as everywhere: C1/C2/C3 are exp_004 synthetic strata over train structures, so a C3 row is
scaffold-novel retrieval and says nothing about the competition's class 3.

## Features: 4 of 8 were actually testable, and both survivors are suspect

| feature | n | crude | standardised | CI95 | clears bar |
| --- | --- | --- | --- | --- | --- |
| timstof_share | 1448 | −0.330 | **−0.223** | [−0.251, −0.195] | yes |
| n_adducts | 1448 | +0.223 | **+0.206** | [+0.156, +0.254] | yes |
| median_precursor_mz | 1448 | +0.072 | +0.040 | [−0.007, +0.088] | no |
| median_num_peaks | 1448 | +0.030 | +0.009 | [−0.036, +0.058] | no (confounded) |
| n_spectra | 1448 | — | — | — | not measurable |
| usable_adduct_share | 1448 | — | — | — | not measurable |
| base_peak_share | 0 | — | — | — | **never measured (my bug)** |
| mean_collision_energy | 0 | — | — | — | **never measured (my bug)** |

**Four of the eight produced nothing, and two of those are my fault.** Cell 03 guarded the column
list with `pq.ParquetFile(...).schema.names`, which is the *physical* parquet schema: it flattens
a list column to its leaf, so `ms2_mzs`, `ms2_normalized_intensities` and `collision_energy_ev`
all appeared absent and the run printed "MISSING columns" for data that was there.
`schema_arrow.names` is the correct accessor. Fixed in v2.

The other two are a design flaw rather than a bug: `n_spectra` counts the spectra the ranker saw,
which is `spectra_eval` for almost every molecule and therefore constant at its own median, and
`usable_adduct_share` is 1.0 almost everywhere — which is idea_080's zero finding restated. v2
adds `n_spectra_available`, the uncapped count, which is the quantity that varies and the one a
spectrum-selection lever would act on.

**Both survivors should be read as pool signals until a control says otherwise.** With POOL as
the verdict, the straightforward reading of `n_adducts` is not "more adducts, more evidence" but
"more adducts, better studied compound, more likely to be in COCONUT". `timstof_share` is
*negative* — molecules with a larger share of timsTOF spectra do **worse**, which is the opposite
of what instrument match would predict and most likely reflects which chemistry was run on
timsTOF rather than anything about the spectra. v2 adds cell 08: the identical associations
against `reachable` instead of `hit`, which separates a database signal from a spectrum one in
seconds.

Also unconfirmed: no `exp_027/**/ranker_meta.json` was on Drive, so `spectra_eval=8` could not be
checked against the packaged ranker. The run printed the warning. It does not touch the POOL
verdict, which reads only saved columns.

## Consequences

1. **The lever is the candidate pool.** idea_099 does not become a build; the reach wall that
   varies between libraries is COCONUT's coverage. **idea_098** (a virtual pool scored by the
   ranker we already own) and pool expansion move the term that matters.
2. **idea_093 (train on the metric, A100) stays parked.** Ranking-given-reach is already 0.67–0.88
   and varies by only 1.32× across libraries; there is little there to win and it is the small
   term in exp_037's split.
3. **exp_035 and exp_036 are unaffected** — they target ranking-given-reach, which exp_037 priced
   at 0.107 and this run shows to be uniform. Still worth running, still the small term.
4. **For the C3 track:** the useful half is that novelty is **not confounded with library**, so a
   novelty-keyed router is not automatically re-reading query quality — the failure mode the
   notebook was built to catch is absent. The unusable half is the C1−C2 gap itself: the pool is
   novelty-blind, so there is no mechanism behind it, and it does not clear the standing bar.
   Do not size a router on it. If a router is to gate on novelty at all, it needs a harness in
   which the label does something, and then validation per library.
5. **For the CV mix question (idea_082):** `enveda-180` is 0/15 reachable and `enveda-np-examples`
   5/5. Re-weighting the query mix toward the test's chemistry would *raise* measured coverage
   rather than lower it, because the NP-like libraries are the well-covered ones. Every bar we
   have set is pessimistic on reach for that reason, which is the same direction as exp_030's
   0.19 forecast against a 0.237 board.
6. **Bring `novelty_verdict` in line with the standing whole-interval rule** before the module is
   used again, and note in the harness that a novelty cut over a novelty-blind pool measures the
   strata's chemistry rather than novelty. Two experiments have now reported a novelty cut that
   could not have shown anything else.

---

# exp_041 v2 executed review — 2026-10-24

- Author: J · notebook `exp_041_query-profile_v2__20261024-0301.ipynb` · casmi stamp
  `177b0e50e90b` (the repo's v2 code) · key fingerprint `2979db353f27` · Colab CPU, tier Better,
  1.8 min, pandas 2.2.3, RDKit 2026.03.3.
- **Naming:** `CONFIG['revision']` was never bumped past `v1`, so the run archived itself as
  `exp_041_query-profile_v1__20261024-0301.ipynb` under `ckpts/exp_041/v1/76fd0b664c6b1990eede`.
  The code is the v2 notebook — the stamp proves it, and cell 08 exists only in v2 — so the file
  is stored here under its real version.
- Execution: 10 code cells, counts 1–10, in order, no errors. Same panel as v1: 900 molecules,
  1,448 (molecule, library) rows, 11 libraries, hit rate 0.2189 / reachable 0.2800 / MRR 0.1115.
- All three v1 repairs took effect: `base_peak_share` (1,448 rows) and `mean_collision_energy`
  (825) are measured, `n_spectra_available` replaces the capped `n_spectra`, and the new cell 08
  control ran.

## Verdict: POOL (unchanged) · NOVELTY-REAL (label oversells it)
- **Question 1 — POOL, identical to v1.** Coverage spans **4.61x** across the 7 libraries above
  the size floor (`pluskal_ms2` 0.176 to `mona` 0.810) against **1.32x** for hit-given-reach.
- **Question 2 — the only surviving gap is C1 − C2**, +0.0612 standardised, CI [0.0032, 0.1156].
  C1 − C3 is +0.0094 CI [−0.0449, 0.0631] and C2 − C3 is −0.0528 CI [−0.1074, 0.0041]: both
  straddle zero, so **C3 separates from nothing**. `confounded` is false, as in v1. The gate only
  requires the interval to exclude zero and the point estimate to clear 0.020, which is weaker
  than the project's standing whole-interval rule — under that rule the gap would not clear.
- **Question 3 — four features clear the bar holding library fixed:** `timstof_share` −0.2234
  CI [−0.2506, −0.1952], `n_adducts` +0.2059, `n_spectra_available` +0.2056, `base_peak_share`
  −0.0492. `mean_collision_energy` (+0.0517, CI straddles) and `median_precursor_mz` do not;
  `median_num_peaks` is the one flagged **confounded** (0.0303 crude → 0.0093 standardised);
  `n_spectra` and `usable_adduct_share` are constant and unmeasurable.

## The new cell 08 is the result that matters
Every feature that moves the hit moves **reachability** at least as much — `share_via_reach`
1.77 (`base_peak_share`), 1.24 (`n_spectra_available`), 1.23 (`timstof_share`), 1.03
(`n_adducts`). The notebook's own line: *"0 features move the hit by more than their effect on
reach explains — on this query set every measured feature is a database signal, not a spectrum
one."* idea_099's premise does not survive it.

It also explains exp_038 mechanically: a router built on these features predicts pool membership,
pool membership tracks library, and exp_038's precision tracked the held-out library's base rate
at Spearman 0.955. Two runs, one mechanism.

## Decision this drives
The spectrum-side track closes rather than merely failing to clear a bar: idea_099 becomes
`no`, and the lever stays the candidate pool. The two features v1's schema bug hid both came back
small, so that bug cost nothing substantive.

## Next action
No spectrum-selection build. Still no `exp_027/**/ranker_meta.json` on Drive, so `spectra_eval=8`
is unconfirmed for a third consecutive run.
