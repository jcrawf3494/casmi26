"""Author exp_148 and exp_149, two short Colab CPU checks of new class 3 routes, built at J's "build these two" (2026-11-25).

exp_148 (test-set families, idea_096): how often the 250 enveda-np-examples have a one-step partner in their own set,
and how many a solved partner would seed.
exp_149 (glycoside cover, idea_112): the share of Enveda answers that are a database aglycone plus sugars, and how many
keys cover their attachment sites.
Notebooks stay thin: each calls one run() in src/casmi.
Run: python tools/build_family_checks_notebooks.py
"""
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from build_qwen_check_notebooks import build, colab_setup  # noqa: E402
from build_aggressive_notebooks import COMMON, CPU_PINS, sio_finish  # noqa: E402

DATE = '2026-11-25'
WORKERS = 8  # capped at the runtime's cores: 8 on Colab CPU High-RAM, 2 on the standard CPU runtime

CFG_148 = dict(exp_id='exp_148', runs_on='colab', **dict(COMMON, external_data=False), external_assets=[],
               library='enveda-np-examples', train_path=None, workers=WORKERS, structure_tol_da=0.003, pair_ppm=10.0,
               fragment_tol_da=0.02, related_tanimoto=0.5, cosine_thresholds=[0.5, 0.6, 0.7, 0.8], scenario_cosine=0.7,
               hidden_c3_share=0.39, partner_solve_rates=[0.25, 0.5, 0.75], common_bar=0.20, some_bar=0.08)
CFG_149 = dict(exp_id='exp_149', runs_on='colab', **COMMON, external_assets=['coconut'], library='enveda-np-examples',
               train_path=None, pool='workflow/pool_v1', workers=WORKERS, fragment_tol_da=0.02, min_intensity=0.02,
               enumeration_limit=300, max_k=12, hidden_c3_share=0.39, aglycone_pick_rates=[0.25, 0.5, 0.75],
               worth_bar=0.15, narrow_bar=0.05)

BOARD = ('MRR = 0.16 m1 + 0.45 m2 + 0.39 m3, and at 0.481 m3 ≈ 0: class 3 is the one share with room. A list that '
         'puts a uniform cover of k keys from slot 2 scores E[RR] = mean of 1/(j + 1) over j = 1..k when the answer is in '
         'it (0.32 at k = 4, 0.26 at k = 8); from slot 1 it is H_k / k (0.52 at k = 4). Slot 1 keeps the 0.481 leader.')

HEADER_148 = f'''# exp_148 — Test-set families: do Enveda molecules come with one-step relatives in their own set?
- **exp_id:** exp_148 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** natural products from one extract come in biosynthetic families (an aglycone and its glycosides, a phenol and its methyl ether, an acid and its esters). If a class 3 molecule has a one-step relative inside the test set that the pipeline solves, that relative is a better seed than any database neighbour, and the mass difference names the edit. On the host's 250 `enveda-np-examples` structures (the test's own chemistry, instrument and pipeline), a measurable share has such a partner, and the partner pairs are visible from spectra alone.
- **Idea link:** idea_096 (transductive use of the test set); idea_069 (shift-based seeds), idea_041; exp_120 (class 3 loss buckets: 0.42 have no close relative in the pool)
- **Inputs / Upstream:** the competition train parquet only (`paths.TRAIN_PARQUET`, rows with `ingest_lib` = `enveda-np-examples` for the cohort; `inchikey14` and `ingest_lib` of all rows for the proxy). No upstream run.
- **Outputs:** `ckpts/exp_148/v1/<stamp>/`: `exp148_structure_pairs.parquet` (every delta-matched ordered pair, the edit's key count k, whether it makes the partner, Tanimoto), `exp148_spectral_pairs.parquet` (observed-mass pairs and their best modified cosine), `exp148_per_molecule.parquet`, `exp148_metrics.json`, `exp148_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU, High-RAM if available (the train read holds every spectrum list once). Train read 1–3 min; one-step edits enumerated once per (seed, edit, direction) and keyed with tautomer canonicalization at 0.05–0.3 s per product for a glycoside (measured locally on rutin), on `workers` processes (8 on High-RAM, 2 on standard): 2–10 min; spectral pairs under 1 min. About 5–15 min, unmeasured on the cohort. No GPU. Good/Better/Best identical.
- **Dataset eligibility:** competition data only (`external_data` False). No weights, no NIST.
- **Prediction:** seedable share 0.10–0.25 of the 250 (the examples may be picked for diversity, which lowers it; the hidden 400 can only have more partners per molecule). Hexose, methyl and oxygen steps carry most pairs. Median k 4–8. Spectral recall at modified cosine 0.7: 0.5–0.8 with precision 0.3–0.6 among mass-matched pairs. Scenario at solve rate 0.5: +0.003 to +0.012 on the board.
- **Declared read (pre-registered, on the seedable share of all 250):** FAMILIES_COMMON (≥ {CFG_148['common_bar']}): build the in-test seeding arm (pair hidden test molecules by observed mass and spectra, seed from the 0.481 leader of the solved partner, put the edit's products from slot 2). FAMILIES_SOME ({CFG_148['some_bar']}–{CFG_148['common_bar']}): build it only if the scenario at cosine {CFG_148['scenario_cosine']} and solve rate 0.5 is at least +0.005. FAMILIES_RARE (< {CFG_148['some_bar']}): idea_096 closed on this evidence.
- **Verdict:** _(fill after execution)_

## What it measures
1. **Structure.** Every ordered pair (seed Y, target X) whose exact masses differ by one step (hexose, deoxyhexose, pentose, hexuronic acid, methyl, oxygen, acetyl, malonyl, coumaroyl, caffeoyl, feruloyl, galloyl, sulfate, prenyl, H2) within {CFG_148['structure_tol_da']} Da. The step is applied to Y at every eligible site (add templates when X is heavier, one acyclic single-bond cut when X is lighter); X is *seedable* when its metric key is among the products. k = distinct keys the step makes from Y.
2. **Spectra, label free.** Each molecule's neutral mass from its own spectra (median, adduct shifts as everywhere else); pairs whose observed difference matches a step within {CFG_148['pair_ppm']} ppm; the best modified cosine (±{CFG_148['fragment_tol_da']} Da, same ionization mode). Recall and precision against the structural pairs at cosine {', '.join(map(str, CFG_148['cosine_thresholds']))}.
3. **Scenario.** {CFG_148['hidden_c3_share']} × seedable-and-found share × partner solve rate × E[RR] from slot 2.

## Board arithmetic
{BOARD}

## Limits
Proxies, not the hidden set: the examples are mostly database structures (C1 proxy: also in another training library; the rest C2/C3 proxy), and the scenario assumes the hidden class 3 molecules are as related to their neighbours as these are. Single-step only: a two-step relative (a glucoside of a methyl ether) counts as not seedable. Glycoside steps keep the ring form and ignore stereo, which the metric ignores too.

## Run instructions
Run after the PR merges and `casmi26-code` republishes (cell 02 checks the module revision). Colab CPU (High-RAM if available), Run All; Drive and the Kaggle secret are asked for in the first seconds. Independent of exp_149; the two can run at the same time.
'''

HEADER_149 = f'''# exp_149 — Glycoside cover: how many Enveda answers are a database aglycone plus sugars, and how many keys cover the sites?
- **exp_id:** exp_149 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** the metric key strips stereo, so glucose, galactose and mannose give one key (rhamnose and fucose another), and a new glycoside of a known aglycone is fixed, as far as the metric cares, by the aglycone, the sugar block and the site. Sites are few (a flavonol has five OH groups), so the whole set of site isomers fits in a handful of slots from slot 2. idea_112 was shelved because MS/MS rarely fixes the site; with 25 slots it does not have to. On the 250 `enveda-np-examples`, a measurable share are glycosides whose aglycone is in our candidate pool and whose site cover is small.
- **Idea link:** idea_112 (glycoside specialist); idea_069, idea_070 (shift localization); exp_136 (single class 3 pick E[RR] about 0.09)
- **Inputs / Upstream:** the competition train parquet (`paths.TRAIN_PARQUET`, `enveda-np-examples` rows); the union pool `{CFG_149['pool']}` (`pool.parquet`, columns `key` and `formula`; competition structures plus registered COCONUT).
- **Outputs:** `ckpts/exp_149/v1/<stamp>/`: `exp149_glycosides.parquet` (per structure: glycoside, blocks, site types, aglycone key and formula, aglycone in pool, pool structures sharing its formula, eligible sites, k, answer in cover, aglycone ion visible, sugar-loss flag), `exp149_metrics.json`, `exp149_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU, High-RAM if available. Train read 1–3 min; split and cover for 250 structures on `workers` processes (8 on High-RAM, 2 on standard), each placement keyed at 0.05–0.3 s, at most {CFG_149['enumeration_limit']} placements per structure: 1–5 min. About 3–8 min, unmeasured on the cohort. No GPU. Good/Better/Best identical.
- **Dataset eligibility:** competition data; registered COCONUT through the union pool. No weights, no NIST.
- **Prediction:** glycoside share 0.15–0.35; of those, aglycone in the pool 0.6–0.9 and one sugar block 0.6–0.8; median k 4–6; usable share (database aglycone, answer in the cover, k ≤ {CFG_149['max_k']}) 0.08–0.20 of the 250; aglycone ion visible for 0.5–0.8 of usable glycosides; sugar-loss flag false-positive rate on non-glycosides 0.05–0.20.
- **Declared read (pre-registered, on the usable share of all 250):** COVER_WORTH_BUILDING (≥ {CFG_149['worth_bar']}): build the glycoside cover arm (label free: a sugar loss in the spectrum, the aglycone ion's database matches, the site cover from slot 2). COVER_NARROW ({CFG_149['narrow_bar']}–{CFG_149['worth_bar']}): build it only if the sugar-loss flag's false-positive rate is at most 0.10. COVER_RARE (< {CFG_149['narrow_bar']}): idea_112 stays shelved.
- **Verdict:** _(fill after execution)_

## What it measures
1. **Share.** Sugar rings (5 or 6 atoms, one ring oxygen, sp3 carbons, not fused, enough exocyclic oxygens) joined to the rest through the anomeric carbon (O, aromatic C, N). Cutting those bonds leaves one aglycone and one or more sugar blocks; a block keeps its internal chain (rutin's rhamnosyl-glucose is one block) and its acyl groups.
2. **Database aglycone.** Whether the aglycone's metric key is in the pool, and how many pool structures share its formula (how hard picking it is).
3. **Cover.** Distinct keys from placing the true blocks on every eligible site (OH for O-glycosides, aromatic CH for C-glycosides, NH for N-glycosides), each block on its own site; k, and whether the answer is among them (a check: it should be 1.0).
4. **Spectra.** Whether the aglycone ion (precursor minus the block mass) is visible at relative intensity ≥ {CFG_149['min_intensity']} in the molecule's own spectra, and how often any common sugar loss shows up on non-glycosides (the label-free flag's false-positive rate).
5. **Scenario.** {CFG_149['hidden_c3_share']} × usable share with the aglycone ion visible × P(aglycone picked) × E[RR] from slot 2.

## Board arithmetic
{BOARD}

## Limits
Optimistic where stated: blocks keep their true internal structure (a disaccharide's linkage is not enumerated) and the ring form is taken as given. The examples are mostly database structures; the scenario assumes hidden class 3 molecules are glycosylated as often. Placements past `enumeration_limit` are cut and flagged `capped`; capped structures are not counted as usable.

## Run instructions
Run after the PR merges and `casmi26-code` republishes (cell 02 checks the module revision). Needs `{CFG_149['pool']}` on Drive (exp_089 and exp_145 used it). Colab CPU (High-RAM if available), Run All. Independent of exp_148; the two can run at the same time.
'''


def main():
    tree = ast.parse((ROOT / 'tools/build_reproduction_workflow.py').read_text(encoding='utf-8'))
    guard = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'GUARD' for t in n.targets))
    build('exp_148_test-families.ipynb', HEADER_148, CFG_148, colab_setup(guard, CPU_PINS, 'set_families', 1),
          "# [cell 03] One-step partners among the enveda examples: structure edits, spectral pairs, scenario\n"
          "METRICS = set_families.run(CONFIG, paths, OUT, CASMI_CODE_INFO)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| seedable:', METRICS['groups']['all']['seedable'])\n",
          sio_finish('exp148', 'Download this executed notebook for review; these are structure checks, not a leaderboard score.'))
    build('exp_149_glycoside-cover.ipynb', HEADER_149, CFG_149, colab_setup(guard, CPU_PINS, 'glycoside_cover', 1),
          "# [cell 03] Glycosides among the enveda examples: split, database aglycone, site cover, spectra, scenario\n"
          "METRICS = glycoside_cover.run(CONFIG, paths, OUT, CASMI_CODE_INFO)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| usable share:', round(METRICS['usable_share'], 3))\n",
          sio_finish('exp149', 'Download this executed notebook for review; these are structure checks, not a leaderboard score.'))


if __name__ == '__main__':
    main()
