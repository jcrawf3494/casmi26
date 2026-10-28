EXTRA_CONFIG=dict(
    exp_id='exp_051',slug='scaffold-fragment-assembly',revision='v1',
    assembly_bank_train_keys=30000,assembly_bank_max_fragments=50000,
    assembly_bank_checkpoint_every=1000,assembly_parent_provenance_cap=4,
    assembly_single_cuts=12,assembly_double_cuts=16,assembly_min_piece_atoms=2,
    assembly_max_piece_atoms=80,assembly_evidence_peaks=64,assembly_evidence_batch=4096,
    assembly_hydrogen_shifts=[-2,-1,0,1,2],assembly_fragment_ppm=10.,assembly_fragment_da=.01,
    assembly_neutral_loss_weight=.5,assembly_frequency_weight=.01,
    assembly_terminal_seeds=512,assembly_centre_seeds=32,assembly_partners_per_mass=16,
    assembly_search_seconds=4.,assembly_max_joins=1500,assembly_products_per_route=64,
    assembly_relative_mass_da=200.,assembly_edit_seeds=4,
    assembly_generated_offsets=[0.,-1.,-2.],assembly_fusion_grid=['ranker','production'],
    assembly_max_regret=.005,assembly_min_calibration_hits=3)

HEADER='''# exp_051 — Scaffold-changing fragment assembly: a different generation bet

- **Hypothesis:** joining attachment fragments from different training molecules can recover more deleted natural-product structures than local graph edits at the same configured per-query search limits. The frozen scorer and calibration may allow some reconstructed answers into ranks 1–3.
- **Author:** J · **Date:** 2026-10-26 · **Idea:** existing idea_094 (substructure assembly), with idea_097 metric alignment; extends beyond the bounded local-edit wildcard.
- **Runs on:** Colab A100 + High-RAM recommended. Provisional total: **A100 3–10 h; L4 5–16 h; T4 8–24 h; CPU-only unsuitable for the full frozen neural scoring workload**. CPU fragment building and joining may dominate; these are unmeasured estimates. Search time caps exclude the spectral-prior calculation and GPU scoring, which are additional costs.
- **Good:** 5,000 bank training keys, 10,000-fragment cap, one-second query search: cheap feasibility only, with deliberately lower grammar reach. **Better:** full default bank/search on L4, candidate batch 128. **Best/default:** full 30,000 training-key bank, 50,000 fragment cap, four-second search per arm/query on A100, candidate batch 256. Change CONFIG explicitly; hardware does not silently change data.
- **Inputs:** completed own wildcard export and same original competition/exp_004/COCONUT assets. No new external model/data, no old decoder checkpoint and no prerequisite exp_049/050 result.
- **Outputs:** resumable training-only fragment bank, per-query assembly and local-edit proposals with provenance/censoring, calibration-frozen generation policy, full-25 predictions, oracle grammar diagnostics, paired class-proxy metrics and archived notebook.
- **Eligibility:** competition-derived structures/spectra, registered COCONUT CC0/CC BY 4.0, own weights, RDKit BSD-3/PyTorch BSD-3. No NIST or third-party pretrained model. The operational generator receives observed spectra/mass, never the true structure or formula.
- **Verdict:** _(fill after execution)_

## Why this branch exists

Wildcard v1 generated the deleted true answer in 17/240 cases, about 7.1%. That recorded candidate universe could not reach C3 MRR above 0.071 even with perfect ordering. Inference defects justify recovery first, but that reach motivates a separate grammar. This notebook joins fragments from different training molecules, allowing new linkers and combinations instead of requiring a database structure one or two small edits away.

The bank cuts one or two non-ring single bonds in supervised **training** structures. It retains explicit dummy attachment sites, canonical fragment strings, masses, counts and parent identities. Two-piece assembly joins two terminal pieces; three-piece assembly joins terminal–two-site centre–terminal. Products must be connected, sanitized, within the atom limit, metric-deduplicated and compatible with the observed neutral mass. At least two possible source-parent identities must support a proposal's parts. The grammar can construct different backbones and fragment combinations, but **cannot invent an arbitrary new ring core** or a bond order outside its single-bond joins.

Observed fragment peaks and neutral losses supply a soft priority for bank pieces; precursor mass determines which combinations are feasible. Half of the terminal frontier is reserved for deterministic exploration so peak matching is not a hard rejection rule. Limited adduct-retention and hydrogen-transfer assumptions can be wrong. The search reports censoring, attempted joins, retained products and elapsed time. A censored miss is not a proof that reconstruction is impossible. Separate final quotas preserve two- and three-piece products; an early frontier can still spend the search budget, so the diagnostic must be read alongside its censoring.

## The controls that decide whether to continue

1. **Truth-assisted grammar diagnostic, labelled separately.** Decompose the known development answer, check whether joining its pieces can recover its metric identity, and whether those pieces exist in the training bank. This prices grammar coverage and reconstruction bugs. It ignores operational seed/search limits, so it is not deployable recall, a novel-structure score, or evidence that the spectrum identified those pieces. It never feeds candidates into the operational branch.
2. **Matched configured search budgets.** Local edits use the same wall-time/attempt ceilings and a frozen-model selection of broad-mass relatives; the assembly arm uses its training-only bank. Operation counts are not equivalent work, and preprocessing/scoring costs differ. Report actual work and time rather than claiming equal total runtime. Both arms get the same final product cap.
3. **Generation-off remains selectable.** Non-NP calibration chooses the arm, generated-score offset and library fusion. Generation must produce at least three C3 top-25 calibration hits and preserve C1/C2 within 0.005 MRR of the corresponding database control. NP reporting occurs after this choice is frozen.
4. **Reach and early ranking separately.** Print candidate recall, top-1/top-3, MRR and paired costs. If bank support is low, broaden the vocabulary before training a larger scorer. If oracle support is high but operational recall low, improve search/conditioning. If proposal recall improves but MRR stays near zero, the scorer is the next bottleneck.

## What this means for 0.7

The goal remains 0.7. Under the unverified 16/45/39 example, perfect class-1/2 retrieval contributes at most 0.61, so substantial class-3 early ranking would still be required. This run measures whether a broader grammar materially changes that reach bottleneck. It is high risk: bank caps, precursor/adduct errors, missing ring cores, poor spectral priorities and scorer errors can each make it fail. An answer somewhere among 128 generated candidates is useful reach evidence but earns no MRR unless it reaches the first 25, preferably the first three.

The NP examples already informed this design; the report is iterative development. Do not interpret artificial deletion as verified absence from public databases. No training occurs here, and no model is silently replaced by weights from the other new experiments. A later combination with exp_049/050 requires its own calibration and a matching Kaggle-offline implementation.
'''

SECTIONS=[
('code','''# [cell 04] FRAGMENT BANK — supervised training identities only, checkpointed construction
from casmi import fragment_assembly as fa
BANK=fa.build_bank(CTX,PROGRESS)
print('[cell 04 done]',BANK['training_identities'],'training identities;',BANK['retained'],'attachment fragments')
'''),
('code','''# [cell 05] CALIBRATE — observed-input assembly versus local edits; generation off can win
CALIBRATION=lg.cases(CTX,'calibration',PROGRESS)
CAL_ARMS=fa.proposals(CTX,CALIBRATION,BANK,'calibration',PROGRESS)
SELECTED=fa.calibrate(CTX,CALIBRATION,CAL_ARMS,PROGRESS)
CAL_ORACLE=fa.oracle_diagnostic(CTX,BANK,CTX['manifest']['calibration_keys'],'calibration',PROGRESS)
print('[cell 05 done] selected policy:',SELECTED)
print('Truth-assisted diagnostic ONLY:',CAL_ORACLE)
'''),
('markdown','''## Keep oracle and operational results separate

The bank and calibration policy are now frozen. The next cell generates NP proposals from observed spectra only, then runs a separate diagnostic using their labels. No oracle fragment is inserted into operational candidates. Save the first report; changing search parameters after reading it creates another development run, not a fresh validation result.
'''),
('code','''# [cell 06] NP DEVELOPMENT REPORT — fixed policy, honest deletion, separate grammar oracle
NP_CASES=lg.cases(CTX,'report',PROGRESS)
NP_ARMS=fa.proposals(CTX,NP_CASES,BANK,'np_report',PROGRESS)
NP_ORACLE=fa.oracle_diagnostic(CTX,BANK,CTX['manifest']['report_keys'],'np_report',PROGRESS)
METRICS=fa.report(CTX,NP_CASES,NP_ARMS,SELECTED,dict(calibration=CAL_ORACLE,np_report=NP_ORACLE))
print('[cell 06 done]',METRICS['verdict'])
print('Selected MRR:',{k:METRICS['arms']['selected'][k]['mrr'] for k in ['C1','C2','C3']})
print('Paired versus database:',METRICS['paired_vs_database']['selected'])
print('Proposal work/censoring:',METRICS['search_diagnostics'])
''')]
