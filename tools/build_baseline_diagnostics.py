"""Generate the six attributed baseline diagnostic notebooks from the repo template."""
import json
from pathlib import Path
import subprocess
import sys
from build_reproduction_workflow import notebook, ROOT

ATTACH=['casmi26-baseline-source','casmi26-wheels','casmi26-attributed-v4g-reproduction-assets',
 'casmi26-pubchem-popularity-prior','casmi26-natural-product-panel-benchmark',
 'casmi26-natural-product-knowledge-table','casmi-spectrum-model-v1','casmi26-fold-safe-fpnet',
 'casmi26-lotus-candidates','casmi26-scorer-train-v80']
ADDUCTS=['[M+H]+','[M-H]-','[M+Na]+','[M+K]+','[M+NH4]+','[M+Cl]-','[M+2H]2+']
COMMON=dict(external_data=True,external_assets=['public_baseline'],
 evidence='workflow/baseline_audit_evidence.zip',bootstrap_draws=2000)
JOBS=[
 (81,'baseline-execution-audit','An instrumented baseline identifies executed stages, fallbacks and ranking changes without using hidden test data.',
  ['from pathlib import Path\nfrom casmi import baseline_audit as audit\nassert audit.REVISION >= 1\nINPUT=Path(paths.WORK).parent/"input"\nMETRICS=audit.run(CONFIG,OUT,INPUT,paths.WORK)'],
  dict(external_data=True,external_assets=['public_baseline'],molecules=128,batch_rows=32768,
       capture_ppm=40.,identity_budget_per_source_query=64,alternative_adducts=ADDUCTS),True,
  'Kaggle T4 ~2-8h; L4 ~1.5-6h; A100 ~1-4h, unmeasured; CPU infeasible for baseline neural/forward stages. Good: 8 molecules; Better: 64; Best: 128 (default), all spectra retained. Recommend Kaggle T4. Stage timers are measured in-run; original stage budget guards remain visible.'),
 (82,'candidate-retrieval-funnel','A source-to-final-list trace identifies the first observed loss of labeled answers while retaining unknown coverage.',
  ['from casmi import baseline_diagnostics as diagnostics\nfrom casmi.sprint_pipeline import resolve\nMETRICS=diagnostics.retrieval_funnel(resolve(paths.WORK,CONFIG["evidence"]),OUT,CONFIG)'],
  dict(COMMON),False,'CPU ~5-30 min; T4/L4/A100 same analysis workload, no GPU benefit. Good/Better/Best use the complete captured cohort; recommend CPU High-RAM. No model inference or source-wide recanonicalization.'),
 (83,'baseline-component-ablations','Removing one outer component at a time reveals paired ranking effects only after the cached control reproduces captured predictions.',
  ['from casmi import baseline_replay as replay\nfrom casmi.sprint_pipeline import resolve\nMETRICS=replay.ablations(resolve(paths.WORK,CONFIG["evidence"]),OUT,CONFIG)'],
  dict(COMMON,ablations=['remove_mass','remove_documentation','remove_natural_product','remove_spectral_prior','remove_physical','remove_public_neural','remove_v80_neural']),False,
  'CPU ~0.5-4h for original physical-rule replay, unmeasured; T4/L4/A100 same CPU workload. Good: one removal; Better: mass/prior/physical; Best: all seven removals. Recommend CPU High-RAM; each arm is saved/resumable. Inner engines and retrieval are frozen, not removed.'),
 (84,'spectrum-aggregation','Fixed-candidate comparisons reveal whether quality or adduct balancing improves neural evidence relative to equal weighting.',
  ['from casmi import baseline_diagnostics as diagnostics\nfrom casmi.sprint_pipeline import resolve\nMETRICS=diagnostics.spectrum_aggregation(resolve(paths.WORK,CONFIG["evidence"]),OUT,CONFIG)'],
  dict(COMMON,tail_neural_weight=.75),False,'CPU ~5-30 min; T4/L4/A100 same CPU workload. Per-spectrum public/v80 scores are computed once by 081. Good/Better/Best analyze all captured spectra, no truncation; recommend CPU High-RAM.'),
 (85,'mass-adduct-robustness','Operational mass offsets, retrieval widths and adduct hypotheses expose source-index retrieval sensitivity without truth insertion.',
  ['from casmi import baseline_diagnostics as diagnostics\nfrom casmi.sprint_pipeline import resolve\nMETRICS=diagnostics.mass_robustness(resolve(paths.WORK,CONFIG["evidence"]),OUT,CONFIG)'],
  dict(COMMON,ppm_windows=[5.,10.,15.,30.],offsets_ppm=[-3.,-1.5,0.,1.5,3.],alternative_adducts=ADDUCTS),False,
  'CPU ~5-40 min; T4/L4/A100 same CPU workload. Good: one width/offset; Better: observed adducts; Best: full captured grid, default. Recommend CPU High-RAM. Requests beyond the recorded 081 neighborhoods stop rather than claim missing answers.'),
 (86,'confidence-disagreement','Calibration-selected conservative leader rules and reliability bins identify when model agreement predicts correct leaders.',
  ['from casmi import baseline_diagnostics as diagnostics\nfrom casmi.sprint_pipeline import resolve\nMETRICS=diagnostics.confidence(resolve(paths.WORK,CONFIG["evidence"]),OUT,CONFIG)'],
  dict(COMMON,library_gates=[.78,.9],margin_gates=[.1,.5,1.],minimum_source_votes=2),False,
  'CPU ~5-30 min; T4/L4/A100 same CPU workload. Good/Better/Best use all captured rows with the same fixed six-rule grid; recommend CPU. Select on calibration only; report paired effects once. Unknown upstream exposure prevents a clean deployment claim.'),
]

for number,slug,hypothesis,body,cfg,kaggle,runtime in JOBS:
 notebook(number,slug,hypothesis,body,cfg,kaggle,ATTACH if kaggle else (),runtime)
 path=ROOT/'notebooks'/f'exp_{number:03d}_{slug}.ipynb'
 nb=json.loads(path.read_text(encoding='utf-8'))
 header=''.join(nb['cells'][0]['source']).replace('**Date:** 2026-11-08','**Date:** 2026-11-09').replace('v1 (2026-11-08)','v1 (2026-11-09)')
 header=header.replace('idea_140–145; docs/REPRODUCTION_TRANSFORMER_RUNBOOK.md',f'idea_{number+65}; docs/BASELINE_DIAGNOSTICS_RUNBOOK.md')
 header=header.replace('Upstream score 0.481 is author-reported, not a score of this workflow.','J reports 0.481 for exp_073; these diagnostic notebooks have no leaderboard score.').replace('New training implementation is ours; no claim of originating the credited methods.','Diagnostic adapters and analyses by J; upstream inference/model authors retain credit.')
 header+='\n## Diagnostic contract\nNo competition submission. Uses a labeled competition-training cohort with possible public-model exposure. MRR is descriptive; unknown C1/C2/C3 proxy classes remain null. 081 exports one evidence ZIP; 082-086 reuse it without 074/076. Read docs/BASELINE_DIAGNOSTICS_RUNBOOK.md. Credits from the 0.481 baseline remain in the notebook and exported evidence.\n'
 nb['cells'][0]['source']=header.splitlines(True)
 if not kaggle:
  for cell in nb['cells']:
   if cell['cell_type']=='code' and '[cell 02]' in ''.join(cell['source']):
    cell['source']=''.join(cell['source']).replace('"transformers==4.57.3",','').splitlines(True)
 path.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
 subprocess.run([sys.executable,str(ROOT/'tools/casmi_code.py'),'cell',str(path)],check=True)
