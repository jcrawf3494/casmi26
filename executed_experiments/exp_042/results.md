# exp_042 v1 — The coverage census: the reach term over the whole labelled population (idea_101)

- Author: J · notebook `exp_042_coverage-census_v1__20261101-2150.ipynb` · casmi stamp
  `12dabedf7f71` · key fingerprint `2979db353f27` · Colab CPU, tier Best, 25.8 min end to end
  (plan ~10 min), pandas 2.2.3, RDKit 2026.03.3.
- Run artifacts on Drive: `ckpts/exp_042/v1/7f289755124310a3ed44` (a digest-named folder, which
  is the §0.9 breach this run exposed — see "The defect this run exposed" below; the folder is
  referred to by name and left as it is).
- Path B. Eligibility: nothing new attached — the competition train table (§5 exemption),
  COCONUT CC0 / CC BY 4.0 host-cleared 743234 read as keys through our own exp_005 package, our
  own exp_027 pool frame (keys only, never weights), and our own exp_029 / exp_031 saved reports.
  No NIST, no competitor assets.
- Hypothesis: reach is a set membership, so the term that dominates every honest number can be
  measured on all labelled structures rather than 900, and the census reproduces each scored
  run's own coverage on that run's own query keys to within 0.02.

## Numbers as printed
- Population 274,186 labelled structures: **24,859 reachable = 0.0907** CI [0.0896, 0.0917].
- NP-eligible only (`enveda-180` excluded, the CV's own filter) 93,420 structures:
  **24,815 reachable = 0.2656** CI [0.2628, 0.2685].
- Headline library `enveda-np-examples`, measured on **all 240** rather than a 27-molecule
  sample: **236 reachable = 0.9833** CI [0.9579, 0.9935].
- Coverage per library, 11 groups above the 30-molecule floor, intervals separated:
  `enveda-np-examples` 0.9833 (240) · `mona` 0.7580 (11,300) · `riken` 0.7556 (15,381) ·
  `masaryk` 0.7532 (389) · `msdial` 0.7428 (8,807) · `drug_plus` 0.6827 (2,534) ·
  `massbank` 0.5701 (9,007) · `gnps` 0.3521 (45,467) · `spectraverse` 0.3326 (9,630) ·
  `pluskal_ms2` 0.1640 (46,313) · `enveda-180` 0.0003 (182,939). A structure in several
  libraries is counted under each, so the rows overlap rather than partition.
- Coverage per exp_004 novelty stratum, which is scaffold-novel retrieval and NOT the
  competition's class 3 (idea_102): C1 0.0916 (205,636) · C2 0.0926 (41,127) · C3 0.0808
  (27,423). The equal-per-class cap oversamples C2 2.22x and C3 3.33x against their population
  shares (0.75 / 0.15 / 0.10), which is the distortion in every bar set on that split.

## Verdicts
- **CENSUS-VALID** (the pre-registered gate). The census reproduces both scored runs' own
  coverage on their own keys exactly: exp_031 v3 `2729b8480cf59a9e1e15` theirs 0.2800 vs census
  0.2800 over 900 (delta +0.0000), exp_029 v2 `67c435bc09d37097815a` theirs 0.2687 vs census
  0.2687 over 9,383 (delta +0.0000), 0 keys outside the population in either. So the
  reachability identity holds as written and the full-population table replaces every sampled
  coverage number we hold.
- **ROTATION-REQUIRED** (the mix decision). At the full report half `enveda-np-examples` reaches
  **27** molecules against the 100 a mix-weighted bar needs, so no cap setting fixes the mix:
  only rotating the report fold accumulates that library, and that costs a ranker per fold and
  is a separate decision. The report half reproduces exp_029's exactly — 54,837 held-out
  structures, 9,383 of them NP-eligible, which is what exp_029 v2 queried.
- Precision projection, labelled as a projection and not a measurement: exp_029's ±0.0057 at
  n=9,383 would be ±0.0011 at n=274,186 by 1/sqrt(n). Resampling cannot manufacture molecules
  nobody scored.

## What it settles
exp_029 v2's coverage 0.269 was read off 9,383 queries through a saved ranker report; the census
measures the same quantity over the whole population at **0.2656** NP-eligible, so that number
was not a sampling artefact. It also prices the pessimism exp_029 flagged: the headline mix is
~99% `pluskal_ms2` + `gnps` at 0.164 / 0.352 coverage, while the only library whose chemistry the
test shares is at **0.9833** over all 240 of it. Reach is the binding term where the CV queries
sit, and it is close to solved where the test actually lives — but with 27 molecules at the full
report half, that cannot be turned into a bar without rotating the fold.

## The defect this run exposed
Cell 02 named the run directory from a SHA-256 of the config, code stamp and four hashed input
files, and printed four `hashing input` lines, eight days after rules.md §0.9 banned exactly
that. The run itself is unaffected — nothing in the numbers above depends on the folder's name —
but `ev.prepare_run` was the live code path for 20 notebooks. Fixed in the same PR as this
record: `prepare_run` now writes `ckpts/<exp_id>/<revision>/<YYYYMMDD-HHMM>` and records input
paths, and the rule is enforced by `tests/test_no_hashing_rule.py` and a new
`notebook-precheck` ERROR pass rather than by review. Per §0.9 the already-executed run,
including its Drive folder name, is left exactly as it is.

## Next action
The reach instruments, not another reach measurement: exp_035 closed the window and exp_033
killed the PubChem NP slice, so what is left is a better pool or generation. The fold-rotation
decision (ROTATION-REQUIRED) is J's and is what any future mix-weighted bar depends on.
