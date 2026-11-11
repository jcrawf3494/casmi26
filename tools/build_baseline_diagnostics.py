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
REPAIR = '# exp_081: repair namespace imports and the required cell-50 receipt.\nimport ast\nimport importlib\nfrom pathlib import Path\nfrom casmi import baseline_audit as audit, baseline_diagnostics as diagnostics\n\n# Bind our constants before the upstream pipeline loads its own casmi package.\np = Path(diagnostics.__file__)\ns = p.read_text(encoding="utf-8")\nlazy = "    from .sprint_data import ADDUCTS,SHIFTS\\n"\nif lazy in s:\n    assert "SCHEMA = 1" in s\n    s = s.replace(lazy, "", 1).replace(\n        "SCHEMA = 1", "from .sprint_data import ADDUCTS, SHIFTS\\n\\nSCHEMA = 1", 1\n    )\n    ast.parse(s)\n    p.write_text(s, encoding="utf-8")\n    importlib.invalidate_caches()\n    importlib.reload(diagnostics)\nassert "sprint_data" not in diagnostics.neutral_mass.__code__.co_names\n\n# Preserve cell 50: its original verification file is consumed by cell 52.\np = Path(audit.__file__).with_name("baseline_audit_runner.py")\ns = p.read_text(encoding="utf-8")\nif "if index in (28,50,54):" in s:\n    old = "            exec(compile(\'\'.join(cell[\'source\']),f\'original_engine_cell_{index}\',\'exec\'),scope)"\n    assert old in s, "Unexpected runner layout; stopping before editing."\n    new = \'\'\'            text = \'\'.join(cell[\'source\'])\n            if index == 28:\n                text = text.replace(\n                    "assert comp in {f\'/kaggle/input/{slug}\', f\'/kaggle/input/competitions/{slug}\'}",\n                    "assert comp == os.path.realpath(os.environ[\'CASMI_AUDIT_INPUT\'])",\n                    1,\n                )\n            exec(compile(text, f\'original_engine_cell_{index}\', \'exec\'), scope)\'\'\'\n    s = s.replace("if index in (28,50,54):", "if index==54:", 1).replace(old, new, 1)\n    ast.parse(s)\n    p.write_text(s, encoding="utf-8")\nassert "if index in (28,50,54):" not in s\nassert "if index==54:" in s\nassert "CASMI_AUDIT_INPUT" in s\nassert abs(diagnostics.neutral_mass(101.007276, "[M+H]+") - 100.0) < 1e-8\nassert "from .sprint_data import ADDUCTS, SHIFTS" in Path(diagnostics.__file__).read_text(encoding="utf-8")\nsio.write_json(OUT / "runtime_repairs.json", dict(\n    namespace_constants_bound=True, original_cell50_retained=True,\n    diagnostic_cell28_path=True, terminal_receipt54_replaced=True,\n))\nprint("[cell 02] Both audit repairs verified before starting the pipeline.")\n'

JOBS=[
 (81,'baseline-execution-audit','An instrumented baseline identifies executed stages, fallbacks and ranking changes without using hidden test data.',
  ['from pathlib import Path\nfrom casmi import baseline_audit as audit\nassert audit.REVISION >= 1\nINPUT=Path(paths.WORK).parent/"input"\nMETRICS=audit.run(CONFIG,OUT,INPUT,paths.WORK)'],
  dict(revision='v2',external_data=True,external_assets=['public_baseline'],molecules=128,batch_rows=32768,
       capture_ppm=40.,identity_budget_per_source_query=64,alternative_adducts=ADDUCTS),True,
  'Kaggle T4 ~2-8h; L4 ~1.5-6h; A100 ~1-4h, unmeasured; CPU infeasible for baseline neural/forward stages. Good: 8 molecules; Better: 64; Best: 128 (default), all spectra retained. Recommend Kaggle T4. Stage timers are measured in-run; original stage budget guards remain visible.'),
 (82,'candidate-retrieval-funnel','A source-to-final-list trace identifies the first observed loss of labeled answers while retaining unknown coverage.',
  ['from casmi import baseline_diagnostics as diagnostics\nfrom casmi.sprint_pipeline import resolve\nMETRICS=diagnostics.retrieval_funnel(resolve(paths.WORK,CONFIG["evidence"]),OUT,CONFIG)'],
  dict(COMMON),False,'CPU ~5-30 min; T4/L4/A100 same analysis workload, no GPU benefit. Good/Better/Best use the complete captured cohort; recommend CPU High-RAM. No model inference or source-wide recanonicalization.'),
 (83,'baseline-component-ablations','Removing one outer component at a time reveals paired ranking effects only after the cached control reproduces captured predictions.',
  ['from casmi import baseline_replay as replay\nfrom casmi.sprint_pipeline import resolve\nassert replay.REVISION >= 2, "Update casmi26-code before running 083 v2"\nphysical = resolve(paths.WORK, CONFIG["physical_input"])\nRUN_CONFIG = dict(CONFIG, physical_input=str(physical) if physical.is_file() else None)\nMETRICS=replay.ablations(resolve(paths.WORK,CONFIG["evidence"]),OUT,RUN_CONFIG)'],
  dict(COMMON,revision='v2',physical_input='workflow/e004_candidate_inputs.json',ablations=['remove_mass','remove_documentation','remove_natural_product','remove_spectral_prior','remove_physical','remove_public_neural','remove_v80_neural']),False,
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

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--only',type=int,nargs='+')
 args=parser.parse_args()
else:
 args=type('Args',(),{'only':[]})()

for number,slug,hypothesis,body,cfg,kaggle,runtime in JOBS:
 if args.only and number not in args.only:continue
 notebook(number,slug,hypothesis,body,cfg,kaggle,ATTACH if kaggle else (),runtime)
 suffix='_'+cfg['revision'] if cfg.get('revision','v1')!='v1' else ''
 path=ROOT/'notebooks'/f'exp_{number:03d}_{slug}{suffix}.ipynb'
 nb=json.loads(path.read_text(encoding='utf-8'))
 header=''.join(nb['cells'][0]['source']).replace('**Date:** 2026-11-08','**Date:** 2026-11-09').replace('v1 (2026-11-08)','v1 (2026-11-09)')
 header=header.replace('idea_140–145; docs/REPRODUCTION_TRANSFORMER_RUNBOOK.md',f'idea_{number+65}; docs/BASELINE_DIAGNOSTICS_RUNBOOK.md')
 header=header.replace('Upstream score 0.481 is author-reported, not a score of this workflow.','J reports 0.481 for exp_073; these diagnostic notebooks have no leaderboard score.').replace('New training implementation is ours; no claim of originating the credited methods.','Diagnostic adapters and analyses by J; upstream inference/model authors retain credit.')
 if number==83:
  header=header.replace('**Date:** 2026-11-09','**Date:** 2026-11-10')
  header=header.replace('## Changelog\n','## Changelog\n- v2 (2026-11-10): original physical-input preflight and staging; reject fallback, partial work and old cached success.\n',1)
  header+='\n## Repair run instructions\nUse Colab CPU High-RAM with updated casmi26-code containing baseline_replay REVISION2. Preserve the completed081 ZIP and old083 outputs. This v2 writes a new run folder. The older081 ZIP lacks e004_candidate_inputs.json: download the ORIGINAL file from that completed081 Kaggle version Output and place it at MyDrive/casmi26/workflow/e004_candidate_inputs.json. If unavailable, stop and recover the original output; do not substitute empty or reconstructed evidence. Newer complete ZIPs can supply it internally. Run All. Unexpected physical-stage fallbacks now stop instead of reporting a successful comparison. No training or079 rerun is needed.\n'
 if number==81:
  header=header.replace('**Date:** 2026-11-09','**Date:** 2026-11-10')
  header=header.replace('## Changelog\n','## Changelog\n- v2 (2026-11-10): automatically applies and verifies both audit adapter fixes before expensive work; preserves original cell 50 required by cell 52; works with the existing attached code dataset.\n',1)
  header+='\n## Fresh-session run\nUse Kaggle T4, internet OFF, with the same attachments as 073/081 v1. Run All. Both adapter repairs are built into Setup and verified before execution. No additional repair cell or code-publication wait is required. Use a fresh session; completed 074 Drive preparation is unrelated.\n'
  for cell in nb['cells']:
   if cell['cell_type']=='code' and '[cell 02]' in ''.join(cell['source']):
    lines=''.join(cell['source']).splitlines()
    position=next(i for i,l in enumerate(lines) if l.startswith('print("[cell 02 done]'))
    lines.insert(position,REPAIR)
    cell['source']='\n'.join(lines).splitlines(True)
 header+='\n## Diagnostic contract\nNo competition submission. Uses a labeled competition-training cohort with possible public-model exposure. MRR is descriptive; unknown C1/C2/C3 proxy classes remain null. 081 exports one evidence ZIP; 082-086 reuse it without 074/076. Read docs/BASELINE_DIAGNOSTICS_RUNBOOK.md. Credits from the 0.481 baseline remain in the notebook and exported evidence.\n'
 nb['cells'][0]['source']=header.splitlines(True)
 if not kaggle:
  for cell in nb['cells']:
   if cell['cell_type']=='code' and '[cell 02]' in ''.join(cell['source']):
    cell['source']=''.join(cell['source']).replace('"transformers==4.57.3",','').splitlines(True)
 path.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
 subprocess.run([sys.executable,str(ROOT/'tools/casmi_code.py'),'cell',str(path)],check=True)
