"""Author exp_150, exp_151 and exp_152: our own layers on the 0.481 lists, built at J's "build all" (2026-11-30).

Ideas read from the public 0.495-0.509 notebook line; the code and the fits are ours, trained at run time on the
competition train parquet and our registered pool (no other team's files).
exp_150 (Colab CPU): APRIOR / NPX / E180X priors fit with the 250 enveda-np-examples held out, tested against same-formula decoys.
exp_152 (Colab CPU): network, anchors, mass_sync, library and linked layers on the same 250.
exp_151 (Kaggle): the reproduced 0.481 lists with the layers exp_150 and exp_152 pass, each switchable.
Run: python tools/build_prior_layers_notebooks.py
"""
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from build_qwen_check_notebooks import build, colab_setup, BASELINE_ATTACH  # noqa: E402
from build_aggressive_notebooks import (COMMON, CPU_PINS, KAGGLE, KAGGLE_RUNTIME, CREDIT_BASELINE, EDITS_UNPACK, KAGGLE_NOTE,  # noqa: E402
                                        kaggle_setup, sio_finish, finish)

DATE = '2026-11-30'
MODEL = dict(fp_bits=1024, aprior_train=60000, gbm_rounds=200, min_leaf=20, npx_train_per_class=25000, npx_holdout=4000,
             aprior_lam=0.5, npx_lam=0.35, clip=4.0, npx_leader_p=0.02, npx_swap_p=0.6, npx_leader_swap=False, aprior_mode='observed')
CFG_150 = dict(exp_id='exp_150', runs_on='colab', **COMMON, external_assets=['coconut'], train_path=None, pool='workflow/pool_v1',
               coconut_pool='candidates/casmi26-coconut-pool/coconut_pool.parquet', union_run=None,
               workers=8, **MODEL, decoy_ppm=10.0, max_len=25, bootstrap_draws=2000)
NET = dict(net_tau=0.6, net_min_matches=6, net_lam=0.35, network_lock1=True, network_shield=0.9, anchor_k=5, sync_ppm=3.0,
           lib_tau_rank1=0.80, lib_tau_rank2=0.72, lib_min_matches=4, lib_ppm=15.0, lib_prec_ppm=20.0, linked_ppm=10.0, linked_max=2,
           linked_slot=3, linked_seed_cos=0.80)
CFG_152 = dict(exp_id='exp_152', runs_on='colab', **COMMON, external_assets=['coconut'], train_path=None, pool='workflow/pool_v1',
               workers=8, **NET, decoy_ppm=10.0, max_len=25, base_top1=0.40, bootstrap_draws=2000, replay_draws=20, auc_bar=0.55,
               lib_precision_bar=0.70, linked_min_reached=3, linked_max_displacement=0.002)
ATTACH_151 = ['casmi26-code', 'casmi26-edit-pilot-v1', 'casmi26-coconut-pool'] + BASELINE_ATTACH
CFG_151 = dict(exp_id='exp_151', runs_on='kaggle', **COMMON, **KAGGLE, **MODEL, **NET,
               layers=['aprior'], host_ruling=None, min_changed=20, max_leader_share=0.15, predicted_lb=0.484)
SOURCE = ('Ideas from the public notebook line credited there to goodpjw2008 and omerfarukmerey (APRIOR, E180X), kozykappa (NPX), '
          'and the N-1c / D-L1 / dual-mode mass sync / ExtLib overlay / linked-neighbour stages, read in rajrajak99\'s "Apex v2450" '
          'notebook (public LB 0.509, J 2026-11-30). No code, model or Dataset of theirs is used.')

HEADER_150 = f'''# exp_150 — Structure priors replayed on the archived 0.481 lists: adduct pattern, natural-product likeness, synthetic demotion
- **exp_id:** exp_150 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** evidence the 0.481 pipeline never uses improves the lists it has already ranked: (1) APRIOR, which adducts a structure is recorded with on the test's timsTOF campaign (learned on enveda-180); (2) NPX, natural-product likeness (COCONUT against enveda-180); (3) E180X, enveda-180 structures not in COCONUT are never the answer for a natural product.
- **Idea link:** public 0.495–0.509 line (see Credits); exp_145/147 (taxonomy: AUC 0.818 on same-formula decoys, a no-op frozen replay, then 0.463 on the board, so decoy AUC alone does not decide); exp_139 (UNIQ closed)
- **Inputs / Upstream:** the competition train parquet (`paths.TRAIN_PARQUET`); the registered COCONUT table `{CFG_150['coconut_pool']}` (`canonical_key`, `smiles`: membership, because the union pool keeps the competition row when a structure is in both); the exp_089 union run (`union_run`, or the `workflow/post079/union.json` pointer: `features.parquet`, `queries.parquet`, and the frozen benchmark's `baseline_input/test.parquet` for each molecule's adducts); the union pool `{CFG_150['pool']}` for part 1's decoys.
- **Outputs:** `ckpts/exp_150/v1/<stamp>/`: `exp150_candidates.parquet` (part 1: per Enveda example and candidate, both APRIOR log-likelihoods, p(natural product), E180X and COCONUT flags), `exp150_metrics.json`, `exp150_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU High-RAM. Train read 1–3 min; metric keys of enveda-180 structures 1–4 min; features for {MODEL['aprior_train']:,} + {2 * MODEL['npx_train_per_class']:,} structures on {CFG_150['workers']} workers 3–8 min; five gradient-boosted fits ({MODEL['gbm_rounds']} rounds each) 3–10 min; scoring the frozen lists 1–3 min. About 12–30 min, unmeasured. No GPU. Good/Better/Best identical.
- **Dataset eligibility:** competition data and registered COCONUT. The 250 Enveda examples and every replay answer are excluded from every fit (never from the E180X deployment set). No other team's weights or Datasets, no NIST.
- **Prediction:** frozen replay (report role, rank 1 fixed): APRIOR −0.002 to +0.006 with helped ≥ hurt; NPX on top of APRIOR −0.003 to +0.004; E180X buries 0–2 correct leaders. Part 1: APRIOR AUC 0.55–0.65, NPX 0.60–0.75, 0–3 Enveda answers inside the E180X set.
- **Declared read (pre-registered, report role, read once):** APRIOR's mode (`observed` rewards observed adducts only; `full` also penalizes missing ones) is chosen on the calibration role. `aprior` passes when its paired delta is positive and molecules helped exceed molecules hurt. `npx` passes when its delta is positive and APRIOR+NPX beats APRIOR alone. `e180x` passes only when it buries no correct leader, its delta is not negative, and no Enveda answer is in its set. Part 1 AUCs are information, not the gate. The first board slot goes to `aprior` alone if it passes. PRIORS_NOT_READY: no board read.
- **Verdict:** _(fill after execution)_

## The layers
APRIOR: four gradient-boosted classifiers, one per adduct in `[M+H]+, [M-H]-, [M+CH2O2-H]-, [M+Na]+`, on Morgan count bits, acid/base group counts and descriptors of enveda-180 structures; a candidate scores the log-likelihood of its molecule's adducts relative to the leader, and ranks 2–25 are reordered by −1.5 ln(rank) + {MODEL['aprior_lam']} · ll. NPX: COCONUT against enveda-180 not in COCONUT; ranks 2–25 by −1.5 ln(rank) + {MODEL['npx_lam']} · clip(logit p, −4, 4); the leader swap is off (`npx_leader_swap`). E180X: candidates whose metric key is an enveda-180 structure not in COCONUT go to the end of the list, rank 1 included.

## Limits
The frozen lists are exposed molecules (the public models saw them) from other libraries' instruments, so this is a transfer check on the 0.481 order, not hidden-set performance; APRIOR's adduct pattern is learned on the timsTOF campaign and may transfer worse to these spectra than to the hidden set. Part 1 decoys are easier than the 0.481 runner-ups.

## Run instructions
Run after the PR merges and `casmi26-code` republishes. Colab CPU High-RAM, Run All. Independent of exp_152.

Credits: {SOURCE}
'''

HEADER_151 = f'''# exp_151 — Board read: the 0.481 lists with our own layers, each switchable (Kaggle)
- **exp_id:** exp_151 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** the layers exp_150 and exp_152 pass raise public MRR@25 over the reproduced 0.481 lists. In the public line the same ideas were credited about +0.003 (APRIOR), +0.005 (NPX), +0.001 (E180X), and +0.002 to +0.010 for the network, D-L1 and library stages.
- **Idea link:** exp_150, exp_152; exp_148 (FAMILIES_SOME); public 0.495–0.509 line (see Credits)
- **Inputs / Upstream:** the SAME baseline attachments and versions as the scored exp_113 v3 / exp_129 v1 / exp_137 / exp_147 runs; `casmi26-edit-pilot-v1` (wheels and the registered pool, whose COCONUT rows train NPX); the competition train parquet (priors fit and the spectral library at run time); the baseline's own `frozen_candidate_evidence.parquet` (library_max, read if present).
- **Outputs:** `submission.csv` (Kaggle's required name), `exp151_baseline_submission.csv`, `exp151_participation.json`, `exp151_submission_manifest.json`, `exp151_metrics.json`, `exp151_results.md`; `exp151_baseline_stage/` keeps the supplied pipeline's own file names.
- **Runs on:** kaggle
- **Attach on Kaggle:** {', '.join(ATTACH_151)}
- **Runtime plan:** {KAGGLE_RUNTIME}. Layers: train spectra streamed into a library for anchors/library 15–35 min; test network 1–3 min; priors 15–40 min. About 3.5–4.2 h of 9 h, unmeasured. Good/Better/Best identical.
- **Dataset eligibility:** the exp_113 v3 baseline inputs under J's recorded v9 working assumption, registered COCONUT, competition train data (which already holds the GNPS, MassBank, MoNA, RIKEN and MS-DIAL releases, exp_055). No other team's weights or Datasets, no NIST.
- **Predicted LB (set before the run):** {CFG_151['predicted_lb']} (0.476–0.492) with APRIOR alone. Hidden C1/C2/C3 CV unavailable.
- **Read (set before the run):** ≥ 0.486: keep these layers in every later submission. 0.479–0.485: within noise; keep only the layers that passed with the largest margin. ≤ 0.478: closed.
- **Verdict:** _(fill after execution)_

## What this run does
The supplied pipeline reproduces the 0.481 lists. Then the layers in CONFIG `layers` run in this order: `network` (test-set network, N-1c), `anchors` (train-spectrum anchors, D-L1), `mass_sync` (dual-mode neutral mass), `library` (adduct-aware train library overlay: cosine ≥ {NET['lib_tau_rank1']} and {NET['lib_ppm']:.0f} ppm to rank 1, {NET['lib_tau_rank2']}–{NET['lib_tau_rank1']} to rank 2), `linked` (one edit of a neighbour's leader at rank 3, only when our library search matches that exact leader structure at cosine ≥ {NET['linked_seed_cos']}), then `aprior`, `npx`, `e180x` (rules in exp_150's and exp_152's headers). The default `layers` is `['aprior']` alone: the first board slot is one interpretable change against 0.481. Add a layer only after exp_150 or exp_152 passes it, and set `aprior_mode` to exp_150's printed choice.

## Reading the hidden set together
`network` and `linked` use other hidden molecules' spectra and lists (transductive, idea_185, as the exp_140/147 consensus arms). They refuse to run unless CONFIG `host_ruling` holds J's recorded basis for it. The default `layers` leaves them out.

## Before submission.csv is written
Cell 03 prints each layer's counts, lists and leaders changed, and runtime. The run raises and writes no submission.csv if fewer than {CFG_151['min_changed']} lists changed or more than {int(CFG_151['max_leader_share'] * 100)}% of leaders changed, on the visible run and on Kaggle's hidden rerun.

## Run instructions
Run exp_150 first (and exp_152 before adding any network layer). Internet OFF, GPU T4 x2, attach the listed inputs, set `layers` and `aprior_mode` (and `host_ruling` if you include network or linked), Run All / Save Version; submit `submission.csv` only after a successful Save Version.

Credits: {CREDIT_BASELINE} {SOURCE}
'''

HEADER_152 = f'''# exp_152 — Network, anchors, mass sync, library overlay and linked analogues on the 250 Enveda examples
- **exp_id:** exp_152 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** spectral evidence outside each molecule's own list separates the true structure from same-formula decoys: (1) `network`, matched test molecules' top 5 (N-1c); (2) `anchors`, matched train spectra of other structures (D-L1); (3) `mass_sync`, one neutral mass from both modes never removes the truth; (4) `library`, an adduct-aware train-library match at cosine ≥ {NET['lib_tau_rank1']} names the truth often enough to take rank 1; (5) `linked`, one edit of a neighbour's library-backed leader recovers answers the baseline missed entirely.
- **Idea link:** public 0.495–0.509 line (see Credits); exp_148 FAMILIES_SOME (48/250 seedable, exact-edit pair recall 23/31); exp_055 (GNPS/MassBank/MoNA are already train libraries: 99.73% of MassSpecGym keys in train)
- **Inputs / Upstream:** the competition train parquet (`paths.TRAIN_PARQUET`: spectra of `enveda-np-examples` as the queries; every other library as the spectral library); the union pool `{CFG_152['pool']}` for same-formula decoys.
- **Outputs:** `ckpts/exp_152/v1/<stamp>/`: `exp152_votes.parquet` (per example and candidate: network and anchor votes, truth flag), `exp152_metrics.json`, `exp152_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU High-RAM. Train spectra streamed into the library 10–25 min (2.5M rows, Python loop, unmeasured); library matches 2–6 min; network of 250 examples under 1 min; replays {CFG_152['replay_draws']} draws 2–5 min. About 20–40 min. No GPU. Good/Better/Best identical.
- **Dataset eligibility:** competition data and registered COCONUT (pool decoys). The `enveda-np-examples` rows are never in the library; anchors also drop the examples' own keys. No other team's weights or Datasets, no NIST.
- **Prediction:** network AUC 0.55–0.70; anchors AUC 0.60–0.80; mass_sync sinks no truth; library rank-1 tier precision 0.70–0.95 on 100–200 examples (all 250 have their key in another train library, exp_148); linked recovers 1–8 masked answers per draw (exp_148: 38/250 have a spectrally identifiable one-step partner) and costs the answer-present group 0 to −0.002.
- **Declared read (pre-registered):** `network` / `anchors` pass when the AUC lower CI is above {CFG_152['auc_bar']} and the replay delta is positive; `mass_sync` passes when it sinks no truth and its replay is not negative; `library` passes when its rank-1 tier precision is ≥ {CFG_152['lib_precision_bar']} and its replay is positive; `linked` passes when the masked group gains ≥ {CFG_152['linked_min_reached']} new exact answers per draw (mean) and the answer-present group loses no more than {CFG_152['linked_max_displacement']} MRR; read its new exact answers next to exp_121's recorded reach before building it into a board. Run exp_151 with `layers` = exp_150's plus exp_152's `layers_passed`; if `network_lock1` prints False, set it in exp_151. NETWORK_NOT_READY (none pass): no board read for these layers.
- **Verdict:** _(fill after execution)_

## How the check is built
Each example's list is the truth plus same-formula pool decoys. Baseline orders are simulated with the truth at rank 1 for {int(CFG_152['base_top1'] * 100)}% of examples (about the 0.481 lists' rate) and random otherwise; the network's neighbour evidence uses the same simulated lists. `linked` seeds from each neighbour's simulated leader only when our library search matches that exact structure (as on Kaggle), and is tested on two groups: masked (the target's answer removed from its list, so only an inserted edit can recover it; counts new exact answers in the top 25) and present (answer kept; measures what the rank-3 insertions displace). The library is train without the `enveda-np-examples` rows; `library` keeps the examples' own keys in other libraries (the C1 case) and reports hits per source library, `anchors` drops them (structures never seen). The library search keeps only same-adduct spectra within {NET['lib_prec_ppm']:.0f} ppm of the precursor before it takes the top hits, then checks the structure's exact mass within {NET['lib_ppm']:.0f} ppm.

## Limits
Same-formula decoys are easier than the 0.481 runner-ups and the 250 are all C1, so the replay is an upper bound and the library hit rate overstates the hidden set's. The 0.481 pipeline already matches against train, so a library hit it already used changes nothing on the board.

## Run instructions
Run after the PR merges and `casmi26-code` republishes. Colab CPU High-RAM, Run All. Independent of exp_150.

Credits: {SOURCE}
'''


def main():
    tree = ast.parse((ROOT / 'tools/build_reproduction_workflow.py').read_text(encoding='utf-8'))
    guard = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'GUARD' for t in n.targets))
    build('exp_150_structure-priors-check.ipynb', HEADER_150, CFG_150, colab_setup(guard, CPU_PINS, 'np_priors', 1),
          "# [cell 03] Fit the priors without the Enveda examples, test each layer against same-formula decoys, replay the rules\n"
          "METRICS = np_priors.check(CONFIG, paths, OUT, CASMI_CODE_INFO)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| layers passed:', METRICS['layers_passed'])\n",
          sio_finish('exp150', 'Download this executed notebook. Run exp_151 with CONFIG layers = the layers passed.'))
    build('exp_152_network-layers-check.ipynb', HEADER_152, CFG_152, colab_setup(guard, CPU_PINS, 'set_network', 1),
          "# [cell 03] Network, anchors, mass sync, library overlay and linked analogues on the 250 Enveda examples\n"
          "METRICS = set_network.check(CONFIG, paths, OUT, CASMI_CODE_INFO)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| layers passed:', METRICS['layers_passed'], '| network_lock1:', METRICS['network_lock1'])\n",
          sio_finish('exp152', 'Download this executed notebook. Run exp_151 with CONFIG layers = exp_150 plus exp_152 layers passed.'))
    build('exp_151_layers-board.ipynb', HEADER_151, CFG_151,
          kaggle_setup(guard, ['np_priors', 'set_network', 'layer_board'], [EDITS_UNPACK],
                       {'edit_pilot': 2, 'np_priors': 1, 'set_network': 1, 'layer_board': 1})
          + "assert CONFIG['layers'] and set(CONFIG['layers']) <= set(layer_board.ORDER), layer_board.ORDER\n"
            "assert not set(CONFIG['layers']) & set(set_network.TRANSDUCTIVE) or CONFIG['host_ruling'], 'network/linked need CONFIG host_ruling'\n"
            "import sklearn, scipy\n"
            "print('[cell 02 preflight done] layers:', CONFIG['layers'], '| scikit-learn', sklearn.__version__, '| scipy', scipy.__version__, "
            "'| predicted LB:', CONFIG['predicted_lb'])\n",
          "# [cell 03] Workflow: reproduce the baseline, apply the layers in order (prints what changed; raises if implausible)\n"
          "METRICS = layer_board.infer(CONFIG, paths, OUT, EDITS)\n"
          "print('[cell 03 done]', METRICS['verdict'], json.dumps(METRICS['report'], indent=2, default=str))\n",
          finish('layer_board', KAGGLE_NOTE).replace("METRICS['elapsed_seconds']", "METRICS['total_elapsed_seconds']"),
          attach=ATTACH_151)


if __name__ == '__main__':
    main()
