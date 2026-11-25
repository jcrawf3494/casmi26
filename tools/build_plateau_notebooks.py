"""Author exp_145–147, the 2026-11-24 plan for moving the 0.481 lists, built in one PR at J's "build all".

Taxonomy: exp_145 (LOTUS chemotaxonomy prior: information test and replay on the 0.481 lists, Colab CPU).
Class 3 as ranking: exp_146 (proposal ranker with fragment localization and the promotion rule, Colab CPU).
Board read: exp_147 (the 0.481 lists with arm taxonomy, class3 or both, Kaggle).
Notebooks stay thin: each calls one function in src/casmi.
Run: python tools/build_plateau_notebooks.py
v2 (2026-11-25, J's choice after the exp_145 read): exp_145 v2 indexes LOTUS by metric key too; exp_147 v2 reads
at λ 0.02 through taxonomy_override and needs that package.
"""
import ast
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from build_qwen_check_notebooks import build, colab_setup, BASELINE_ATTACH  # noqa: E402
from build_aggressive_notebooks import (COMMON, CPU_PINS, EXP121_RUN, NON_C3_SHARES, KAGGLE, KAGGLE_RUNTIME,  # noqa: E402
                                        CREDIT_BASELINE, EDITS_UNPACK, KAGGLE_NOTE, kaggle_setup, sio_finish, finish)

DATE = '2026-11-24'
EXP136_RUN = 'ckpts/exp_136/v1/20261122-2143'
LOTUS_RECORD = 19360665
LOTUS_URL = f'https://zenodo.org/records/{LOTUS_RECORD}/files/260413_frozen_metadata.csv.gz?download=1'
FRAGMENTS = dict(max_pairs=300, h_shifts=2, ppm=20.0, min_da=0.005)  # exp_143's settings
LOTUS_CREDIT = ('LOTUS: Rutz A. et al. (2022) The LOTUS initiative for open knowledge management in natural products research, '
                f'eLife 11:e70780; frozen metadata Zenodo record {LOTUS_RECORD}, CC BY 4.0. Taxonomic reweighting after '
                'Rutz A. et al. (2019) Taxonomically informed scoring enhances confidence in natural products annotation, '
                'Front. Plant Sci. 10:1329 (bioRxiv 10.1101/702308).')

CFG_145 = dict(exp_id='exp_145', runs_on='colab', **dict(COMMON, revision='v2'), external_assets=['coconut', 'lotus'], union_run=None,
               pool='workflow/pool_v1', train_path=None, lotus_url=LOTUS_URL, lotus_record=LOTUS_RECORD,
               lotus_path='external/lotus/260413_frozen_metadata.csv.gz', lotus_chunksize=500000, key_workers=8,
               smoothing=20.0, cap=3.0, info_ppm=10.0, info_auc_bar=0.55, arms=['enveda', 'library', 'consensus', 'both'],
               select_roles=['train', 'calibration'], lambda_grid=[0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08],
               depth_grid=[5, 10, 25], genus_grid=[0.0, 0.5, 1.0], signed_grid=[False, True], bootstrap_draws=2000,
               publish=True, package_dataset='casmi26-taxonomy-v1')
CFG_146 = dict(exp_id='exp_146', runs_on='colab', **COMMON, external_assets=['coconut', 'lotus'], benchmark_run=None,
               judge_run=None, mined_edits_run=EXP121_RUN, router_run=EXP136_RUN, use_taxonomy=True, taxonomy_package=None,
               tax_cap=3.0, head=30, fragments=FRAGMENTS, workers=8, l2_grid=[0.01, 0.1, 1.0, 10.0], folds=5,
               hidden_c3_rate=0.39, hidden_molecules=400, public_molecules=125, non_c3_rank_shares=NON_C3_SHARES,
               safety_grid=[0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0], max_promotions=100, bootstrap_draws=2000,
               publish=True, package_dataset='casmi26-class3-ranker-v1')
ATTACH_147 = ['casmi26-code', 'casmi26-edit-pilot-v1', 'casmi26-mined-edits-v1', 'casmi26-router-gate-v1',
              'casmi26-taxonomy-v1', 'casmi26-class3-ranker-v1'] + BASELINE_ATTACH
DATE_147 = '2026-11-25'  # v2
TAXONOMY_LAM = 0.02  # v2: exp_145 packaged 0.005, which cannot swap slots 1 and 2 (0.005 * 6 = 0.03 < 1/4 - 1/5)
CFG_147 = dict(exp_id='exp_147', runs_on='kaggle', **dict(COMMON, revision='v2'), **dict(KAGGLE, external_assets=['public_baseline', 'coconut', 'lotus']),
               mined_dataset='casmi26-mined-edits-v1', gate_dataset='casmi26-router-gate-v1',
               taxonomy_dataset='casmi26-taxonomy-v1', ranker_dataset='casmi26-class3-ranker-v1',
               arm='taxonomy', taxonomy_source='enveda', taxonomy_override={'lam': TAXONOMY_LAM}, host_ruling=None,
               safety_override=None, max_promotions=None, min_taxonomy_changed=10, min_class3_complete_fraction=0.8,
               predicted_lb={'taxonomy': 0.485, 'class3': 0.483, 'both': 0.487})

HEADER_145 = f'''# exp_145 — Chemotaxonomy prior on the 0.481 lists: does the test's organism profile pick the right isomer?
- **exp_id:** exp_145 · **revision:** v2 · **Date:** {DATE_147} · **Author:** J
- **Hypothesis:** natural products in one test set come from a limited set of organisms. A LOTUS taxonomy term (log enrichment of a candidate's organism families and genera in a source profile against all of LOTUS) separates the true structure from same-formula decoys, and reranking the top of the 0.481 lists by it raises MRR. Rutz et al. 2019 moved top-1 annotation from 46% to 72% this way; the 0.481 pipeline has only a LOTUS membership flag, no organism term.
- **Idea link:** idea_185 (family consensus), idea_207; exp_089 (the 0.481 lists on the exposed C2 cohort), exp_126 (rank score 1/(3+rank))
- **Inputs / Upstream:** LOTUS frozen metadata (downloaded once by cell 03 into `MyDrive/casmi26/{CFG_145['lotus_path']}` from Zenodo record {LOTUS_RECORD}); the competition train parquet (`inchikey14`, `ingest_lib`); the union pool `{CFG_145['pool']}`; the completed exp_089 union run (`workflow/post079/union.json` or `union_run`).
- **Outputs:** `ckpts/exp_145/v2/<stamp>/`: `exp145_information_test.parquet`, `exp145_enveda_profile.parquet`, `exp145_replay_grid.parquet`, `exp145_<arm>_report_scores.parquet`, `exp145_publication.json`, `exp145_metrics.json`, `exp145_results.md`; `package/` (`exp145_taxonomy.json`, `exp145_taxonomy_table.parquet`, `exp145_enveda_keys.parquet`) published as a new version of the private Dataset `casmi26-taxonomy-v1` for exp_146/147 (the table now carries `metric_key`); pointer `workflow/class3/taxonomy.json`. Fixed-name exception (rules.md §1c): `dataset-metadata.json`, which the Kaggle API requires.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU High-RAM, internet ON for the Dataset upload (LOTUS, about 90 MB, is downloaded only if it is missing from Drive; v1 put it there). LOTUS read and table 3–6 min, metric keys for all 151,885 structures on {CFG_145['key_workers']} workers 2–10 min (2.8 ms each on one core for NP SMILES, measured locally), information test on 240 structures under 1 min, replay of four arms over about 12,800 list rows and the grid 3–8 min: about 12–25 min (v1 took 6.2 min). No GPU. Good/Better/Best identical.
- **Dataset eligibility:** competition data; LOTUS (CC BY 4.0, PROJECT_STATE §7 row and `REGISTERED_ASSETS['lotus']` added 2026-11-24; licence to confirm on the Zenodo record page before the run); registered COCONUT through the union pool. No weights, no NIST.
- **Prediction:** the enveda profile is concentrated (top-10 families hold 2–4x their background share). Information test: AUC 0.55–0.70 among same-formula decoys that are themselves in LOTUS. Replay: library arm +0.000 to +0.010 on report (the cohort's chemistry is mostly not Enveda's, and the 0.481 order is inflated by exposure); enveda arm near zero on non-Enveda molecules. v2: metric and standard keys agree for 0.87–0.91 of all LOTUS structures (v1 sample 0.889); information-test AUCs move by under 0.02 from v1 (LOTUS-only 0.819). The board read uses λ 0.02 through exp_147 v2's `taxonomy_override` (J's choice, 2026-11-25), so the replay's chosen λ does not set the deployment.
- **Declared read (pre-registered):** INFORMATIVE when the LOTUS-only information-test AUC lower CI is above {CFG_145['info_auc_bar']}. INFORMATIVE and the enveda arm not NOT_SUPPORTED on report: run exp_147 arm taxonomy with the packaged enveda settings. NOT_INFORMATIVE: the enveda profile carries no isomer signal; exp_147 runs arm class3 only. The consensus and both arms are not deployed until the host answers the transductive question (CONFIG `host_ruling` in exp_147).
- **Verdict:** _(fill after execution)_

## The prior
Each source structure spreads weight 1 over its LOTUS families, giving counts s_f over n structures; the same over all of LOTUS gives p_B. p_S(f) = (s_f + A p_B(f)) / (n + A) with A = `smoothing`, r(f) = p_S / p_B. A candidate's term is log of the mean r over its families (plus `w_genus` times the same over genera), floored at 0 when `signed` is False, capped at `cap`. Not in LOTUS: 0. Within the top `depth` of a list the order key is 1/(3 + rank) + λ·T; the rest keeps its place.

## Arms
`enveda` = the host's `enveda-np-examples` structures (cohort removed), deployable. `library` = the molecule's own training library (cohort removed), validation only. `consensus` = other molecules' 0.481 leaders, leave-one-out (transductive). `both` = enveda + consensus. λ, depth, w_genus and signed are chosen on the train and calibration roles; report is read once per arm.

## Limits
The exp_089 cohort is exposed C2 development evidence: the public models saw these molecules, so the 0.481 order is inflated and the replay understates headroom. The cohort is mostly non-Enveda chemistry, so the enveda arm's replay is a damage check there; its own evidence is the information test. v2 indexes LOTUS under both the standard InChIKey first block and the metric key computed from `structure_smiles_2D`, so metric-key lookups find the 11% of structures whose keys differ; the background still counts each structure once.

## Run instructions
Run after the PR merges and `casmi26-code` republishes. Colab CPU High-RAM, Run All. Cell 03 downloads LOTUS once (skipped when it is already on Drive), then prints the information test, the enveda profile's concentration, each arm's chosen settings and report read, and the publication record. Wait for `casmi26-taxonomy-v1` to process before exp_146 and exp_147.

Credits: {LOTUS_CREDIT} J's exp_089 union.

## Changelog
- v2 ({DATE_147}): LOTUS also indexed by metric key (taxonomy_prior revision 2). v1 found the standard InChIKey first block equal to the metric key for only 0.889 of structures, so metric-key lookups missed the rest. Cell 03 computes the metric key of every LOTUS structure (`key_workers`) and prints the agreement over all of them; the sampled check (`agreement_sample`) is gone. The package gains `metric_key`. Everything else is unchanged.
- v1 (2026-11-24): first version (run `ckpts/exp_145/v1/20261125-0314`: INFORMATIVE, AUC 0.819; replay a no-op).
'''

HEADER_146 = f'''# exp_146 — Class 3 as a ranking problem: rank mined-edit proposals, then promote by expected gain
- **exp_id:** exp_146 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** among a class 3 molecule's fresh mined-edit proposals, the answer is found for about 0.24 of absent molecules but is the judge's pick for only 0.06–0.10 (exp_136). A ranker that adds where the edit sits (fragment share explained by the proposal against its seed), seed similarity and the seed's taxonomy term picks the answer more often than the judge order; with q = P(top is right | class 3) calibrated and π from exp_136's gate shifted to the hidden rate 0.39, promoting at slot 1 or 2 only where π·q beats (1 − π)·m·L raises simulated board MRR on report.
- **Idea link:** idea_207; idea_200 (router), idea_206 (fragment explanation); exp_121 (proposals), exp_136 (gate), exp_137 (0.481 at slot 2, K 50), exp_143 (fragments)
- **Inputs / Upstream:** exp_099 benchmark and exp_100 judge (workflow pointers, with `relatives.parquet`); exp_121 `{EXP121_RUN}` (`proposals.parquet`, judge-scored `mined_edit` rows); exp_136 `{EXP136_RUN}` (`exp136_router_per_molecule.parquet`); exp_145's package (`workflow/class3/taxonomy.json` or `taxonomy_package`; set `use_taxonomy` False to run without it).
- **Outputs:** `ckpts/exp_146/v1/<stamp>/`: `exp146_proposal_features.parquet`, `exp146_safety_grid.parquet`, `exp146_publication.json`, `exp146_metrics.json`, `exp146_results.md`; `package/exp146_class3_ranker.json` published as the private Dataset `casmi26-class3-ranker-v1` for exp_147. Fixed-name exception (rules.md §1c): `dataset-metadata.json`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU High-RAM, internet ON for the upload. Fingerprints and fragment shares for up to {CFG_146['head']} proposals and 20 seeds per benchmark molecule on {CFG_146['workers']} workers 10–25 min; logistic fits and the safety grid 1–3 min: about 15–30 min, unmeasured. No GPU. Good/Better/Best identical.
- **Dataset eligibility:** competition data, registered COCONUT through exp_099/100/121, LOTUS through exp_145 (registered 2026-11-24), J's own judge, library and gate. No new weights, no NIST.
- **Prediction:** full ranker report top-1 among molecules with proposals 1.3–2x the judge order's; promotion rule report board gain +0.002 to +0.010 at the hidden mix, mostly slot 2, slot 1 on a handful of molecules.
- **Declared read (pre-registered):** RANKER_BEATS_JUDGE when the report top-1 delta lower CI is above 0. PROMOTION_PAYS when the report board-gain lower CI is above 0: run exp_147 arm class3 (or both, with exp_145's read). Neither: class 3 promotion stays closed.
- **Verdict:** _(fill after execution)_

## Board arithmetic
MRR = 0.16 m1 + 0.45 m2 + 0.39 m3; at 0.481 m3 ≈ 0. A promoted right answer gains 1 (slot 1) or 1/2 (slot 2) on a class 3 molecule; a promotion on a non-class-3 molecule loses L1 or L2 = Σ p_k (1/k − 1/(k+1)) over the assumed 0.481 rank shares (`non_c3_rank_shares`; L1 ≈ 0.38, L2 ≈ 0.015). exp_137 put 50 slot-2 proposals on the board and read 0.481; about 16 of them were public and none hit, which has probability about 0.3 at the benchmark's π·g, so it is weak evidence and none against a better pick.

## Limits
Benchmark class 3 is a deleted-answer proxy; the report role was read by exp_101–137. Seeds are reconstructed as the most similar judge relative (exp_121 does not keep them). π is the gate's benchmark calibration shifted by prior; the hidden precision is what exp_147 measures.

## Run instructions
Run exp_145 first (its package feeds `tax_seed`), after the PR merges and `casmi26-code` republishes. Colab CPU High-RAM, Run All. Wait for `casmi26-class3-ranker-v1` to process before exp_147.

Credits: J's exp_099/100, exp_121, exp_136 and exp_143 work; {LOTUS_CREDIT}
'''

HEADER_147 = f'''# exp_147 — Board read: the 0.481 lists with the taxonomy prior, the class 3 ranker, or both (Kaggle)
- **exp_id:** exp_147 · **revision:** v2 · **Date:** {DATE_147} · **Author:** J
- **Hypothesis:** on the hidden set, arm `taxonomy` (exp_145's enveda taxonomy rerank inside the top of each list), arm `class3` (exp_146's ranked mined-edit proposal promoted to slot 1 or 2 where expected gain is positive) or arm `both` raises public MRR@25 over the reproduced 0.481 lists.
- **Idea link:** idea_185, idea_207; exp_145, exp_146; exp_137 (router 0.481), exp_144 (duel 0.481)
- **Inputs / Upstream:** the SAME baseline attachments and versions as the scored exp_113 v3 / exp_129 v1 / exp_137 runs; `casmi26-edit-pilot-v1` (judge, pool, wheels); `casmi26-mined-edits-v1`; `casmi26-router-gate-v1`; the processed exp_145 `casmi26-taxonomy-v1`; the processed exp_146 `casmi26-class3-ranker-v1`.
- **Outputs:** `submission.csv` (Kaggle's required name), `exp147_baseline_submission.csv`, `exp147_participation.json`, `exp147_class3_execution.parquet` and `exp147_class3_proposals.parquet` (arms class3 / both), `exp147_submission_manifest.json`, `exp147_metrics.json`, `exp147_results.md`; `exp147_baseline_stage/` keeps the supplied pipeline's own file names.
- **Runs on:** kaggle
- **Attach on Kaggle:** {', '.join(ATTACH_147)}
- **Runtime plan:** {KAGGLE_RUNTIME}. Taxonomy: metric keys for the top of 400 lists 1–3 min. Class 3: window and relatives 3–8 min, mined proposals 18–35 min on 4 cores (exp_137), judge scoring 3–10 min, proposal features 5–15 min on 4 workers. Arm both about 3.5–4.2 h of 9 h. Good/Better/Best identical.
- **Dataset eligibility:** the exp_113 v3 baseline inputs under J's recorded v9 working assumption, registered COCONUT, LOTUS (registered 2026-11-24, CC BY 4.0, a derived table only), J's own judge, library, gate and ranker. No NIST.
- **Predicted LB (set before the run; class 3 to update from the exp_146 read before submitting):** taxonomy {CFG_147['predicted_lb']['taxonomy']} (0.476–0.497), class3 {CFG_147['predicted_lb']['class3']} (0.478–0.495), both {CFG_147['predicted_lb']['both']} (0.476–0.503). Taxonomy (v2, from exp_145): the enveda term beats same-formula LOTUS decoys with AUC 0.819 [0.784, 0.853], an upper bound, since the 0.481 runner-up is spectrally close. T is a log likelihood ratio, and at λ {TAXONOMY_LAM} a slot 1/2 swap needs ΔT > 2.5, the break-even at the assumed rank shares (0.74 / 0.06 ≈ 12 ≈ e^2.5). So few leaders move: a net one or two public leaders at about 0.004 each, plus reorders in slots 2–5, about +0.004. Class 3: exp_146's report board gain. Hidden C1/C2/C3 CV unavailable.
- **Read (set before the run):** taxonomy ≥ 0.486: the organism profile transfers; next read depth 25 or the consensus source once the host answers. 0.479–0.485: within noise; keep only if exp_145's information test was strong. ≤ 0.478: the prior moves right answers out of slot 1; closed. class3 ≥ 0.485: the ranked pick finds class 3 answers on the hidden set; raise `max_promotions`. Otherwise closed.
- **Verdict:** _(fill after execution)_

## What this run does
The supplied pipeline reproduces the 0.481 lists. Arm `taxonomy`: metric keys for the top `depth` entries of each list, the exp_145 enveda term per entry, and the rerank 1/(3 + rank) + λ·T inside that depth with exp_145's enveda settings (depth 5, w_genus 1, signed, cap 3), except λ: `taxonomy_override` sets it to {TAXONOMY_LAM} (exp_145 chose 0.005 on non-Enveda chemistry, which can only reorder slots 3–5). `taxonomy_source` consensus or both reads the other hidden molecules' leaders and refuses to run without `host_ruling`. Arm `class3`: the judge window and band relatives, the mined library's proposals, the gate's p, exp_146's ranker over the head proposals, q from its calibrator, π shifted to the hidden class 3 rate, and slot 1, slot 2 or nothing per molecule with exp_146's safety multiplier (`safety_override`), capped at `max_promotions` by expected gain. Arm `both`: taxonomy first, then class 3.

## Before submission.csv is written
Cell 03 prints lists reordered and leaders changed (taxonomy), promotions per slot and expected gain (class 3), fallbacks and runtime. The run raises and writes no submission.csv if taxonomy reordered fewer than `min_taxonomy_changed` lists or class 3 scored fewer than `min_class3_complete_fraction` of molecules, on the visible run and on Kaggle's hidden rerun.

## Run instructions
Run exp_145 v2 and then exp_146 first, and wait for both Datasets to process (`casmi26-taxonomy-v1` must be the version exp_145 v2 published). Set `arm` in cell 01 (taxonomy first if exp_145 is INFORMATIVE). Internet OFF, GPU T4 x2, attach the listed inputs (Add Input shows titles: CASMI26 exp145 taxonomy prior, CASMI26 exp146 class 3 ranker), Run All / Save Version; submit `submission.csv` only after a successful Save Version.

Credits: {CREDIT_BASELINE} {LOTUS_CREDIT}

## Changelog
- v2 ({DATE_147}): taxonomy λ {TAXONOMY_LAM} through `taxonomy_override`. exp_145 (INFORMATIVE, AUC 0.819) packaged λ 0.005, whose largest shift (0.03) is below the 0.05 gap between slots 1 and 2, so that read would return the 0.481 lists. Needs exp_145 v2's package (taxonomy_prior revision 2, LOTUS also indexed by metric key). Predicted LB taxonomy 0.485, both 0.487. Attachments and canary unchanged.
- v1 ({DATE}): first version.
'''


def rename(old, new):
    """A v2 renames the notebook (notebook-authoring: bump on every material change)."""
    if (ROOT / 'notebooks' / old).exists():
        subprocess.run(['git', 'mv', f'notebooks/{old}', f'notebooks/{new}'], check=True, cwd=ROOT)


def main():
    tree = ast.parse((ROOT / 'tools/build_reproduction_workflow.py').read_text(encoding='utf-8'))
    guard = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'GUARD' for t in n.targets))
    rename('exp_145_taxonomy-prior.ipynb', 'exp_145_taxonomy-prior_v2.ipynb')
    build('exp_145_taxonomy-prior_v2.ipynb', HEADER_145, CFG_145, colab_setup(guard, CPU_PINS, 'taxonomy_prior', 2),
          "# [cell 03] LOTUS once into Drive, information test, replay on the 0.481 lists, package\n"
          "from pathlib import Path\n"
          "taxonomy_prior.download_lotus(CONFIG['lotus_url'], Path(paths.WORK) / CONFIG['lotus_path'])\n"
          "METRICS = taxonomy_prior.run(CONFIG, paths, OUT, CASMI_CODE_INFO)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| settings:', METRICS['settings'], '| publication:', METRICS['publication'])\n",
          sio_finish('exp145', 'Download this executed notebook. Wait for casmi26-taxonomy-v1 to process, then exp_146.'))
    build('exp_146_class3-ranker.ipynb', HEADER_146, CFG_146, colab_setup(guard, CPU_PINS, 'class3_ranker', 1),
          "# [cell 03] Proposal features, ranker vs judge order, promotion rule on report, package\n"
          "METRICS = class3_ranker.run(CONFIG, paths, OUT, CASMI_CODE_INFO)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| publication:', METRICS['publication'])\n",
          sio_finish('exp146', 'Download this executed notebook. Wait for casmi26-class3-ranker-v1 to process, then exp_147.'))
    rename('exp_147_plateau-board-read.ipynb', 'exp_147_plateau-board-read_v2.ipynb')
    build('exp_147_plateau-board-read_v2.ipynb', HEADER_147, CFG_147,
          kaggle_setup(guard, ['mined_pilot', 'slot1_checks', 'router_board', 'class3_ranker', 'taxonomy_prior', 'plateau_board'],
                       [EDITS_UNPACK, ('MINED', 'mined_dataset', 'mined_pilot.unpack({src}, {work})'),
                        ('GATE', 'gate_dataset', 'router_board.unpack({src}, {work})'),
                        ('TAXONOMY', 'taxonomy_dataset', 'taxonomy_prior.unpack({src}, {work})'),
                        ('RANKER', 'ranker_dataset', 'class3_ranker.unpack({src}, {work})')],
                       {'edit_pilot': 2, 'mined_pilot': 1, 'slot1_checks': 1, 'router_board': 1, 'class3_ranker': 1,
                        'taxonomy_prior': 2, 'plateau_board': 1})
          + "mined_pilot.validate_package(MINED); slot1_checks.validate_package(GATE)\n"
            "TAX_MANIFEST = taxonomy_prior.validate_package(TAXONOMY); RANKER_MANIFEST = class3_ranker.validate_package(RANKER)\n"
            "assert CONFIG['arm'] in plateau_board.ARMS\n"
            "assert CONFIG['taxonomy_source'] == 'enveda' or CONFIG['host_ruling'], 'consensus / both need host_ruling'\n"
            "assert CONFIG['arm'] == 'class3' or TAX_MANIFEST['settings'][CONFIG['taxonomy_source']]['lam'] > 0 or CONFIG['taxonomy_override'], "
            "'exp_145 chose lambda 0: run arm class3'\n"
            "FOLDERS = dict(edit=EDITS, mined=MINED, gate=GATE, taxonomy=TAXONOMY, ranker=RANKER)\n"
            "print('[cell 02 preflight done] arm:', CONFIG['arm'], '| taxonomy settings:', TAX_MANIFEST['settings'].get(CONFIG['taxonomy_source']), "
            "'| ranker safety:', RANKER_MANIFEST['safety'], '| predicted LB:', CONFIG['predicted_lb'][CONFIG['arm']])\n",
          "# [cell 03] Workflow: reproduce the baseline, then the chosen arm (prints what changed; raises if too little ran)\n"
          "METRICS = plateau_board.infer(CONFIG, paths, OUT, FOLDERS)\n"
          "print('[cell 03 done]', METRICS['verdict'], json.dumps(METRICS['report'], indent=2, default=str))\n",
          finish('plateau_board', KAGGLE_NOTE).replace("METRICS['elapsed_seconds']", "METRICS['total_elapsed_seconds']"),
          attach=ATTACH_147)


if __name__ == '__main__':
    main()
