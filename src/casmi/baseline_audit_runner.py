"""Diagnostic subprocess adapter for the unmodified frozen engine cells (Author: J)."""
import json
import os
from pathlib import Path
import sys
import time


def main():
    from casmi import baseline_audit as audit, sprint_io as io, baseline_engine2 as coverage
    source=Path(sys.argv[1]);root=Path(sys.argv[3]).resolve()
    out=Path(os.environ['CASMI_AUDIT_OUT']);comp=Path(os.environ['CASMI_AUDIT_INPUT'])
    os.chdir(root);sys.path.insert(0,str(source.parent))
    # Upstream engines provide their own package named casmi. Keep observer objects
    # locally, then free that import name before the original engine imports it.
    for name in list(sys.modules):
        if name=='casmi' or name.startswith('casmi.'):sys.modules.pop(name)
    scope={'__name__':'__main__'};stages=[]
    for index,cell in enumerate(json.loads(source.read_text(encoding='utf-8'))['cells']):
        if cell['cell_type']!='code':continue
        # Only the terminal inventory receipt has no downstream consumers.
        # Cell 50 must run: cell 52 verifies its same-run control receipt.
        if index==54:
            stages.append(dict(cell=index,status='replaced_observer',seconds=0))
            io.write_json(out/'engine_stage_parts'/f'{index:02d}.json',stages[-1]);continue
        started=time.monotonic();status='ok';observe_seconds=0
        print(f'PIPELINE CELL {index} START',flush=True)
        try:
            text=''.join(cell['source'])
            engine_contract = index == 32 and 'eng_runner.py' in text
            if engine_contract:
                text = coverage.adapt(text)
            if index==28:
                original="assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}"
                replacement="assert comp == os.path.realpath(os.environ['CASMI_AUDIT_INPUT'])"
                if original in text:
                    text=text.replace(original,replacement,1)
                    status='diagnostic_path_preflight'
            exec(compile(text,f'original_engine_cell_{index}','exec'),scope)
            if engine_contract:
                coverage.verify(scope, out, comp)
            if index==26:scope['COMP']=str(comp)
            observed=time.monotonic()
            audit.observe(scope,index,out)
            observe_seconds=time.monotonic()-observed
        except Exception:
            status='failed';raise
        finally:
            stages.append(dict(cell=index,status=status,seconds=time.monotonic()-started,
                               observer_seconds=locals().get('observe_seconds',0)))
            io.write_json(out/'engine_stage_parts'/f'{index:02d}.json',stages[-1])
        print(f'PIPELINE CELL {index} DONE',flush=True)
    io.write_json(out/'engine_stages.json',stages)
    from export_evidence import export
    export(scope,root)
    io.write_json(root/'execution_receipt.json',dict(mode='visible_labeled_diagnostic',
        is_full_run=True,processed_molecules=int(scope['te'].molecule_id.nunique()),
        source_adaptations=['explicit diagnostic COMP path','preflight 28 path adapted; original receipt 50 retained',
                            'terminal inventory receipt 54 replaced','read-only candidate observers']))


if __name__=='__main__':main()
