"""Re-evaluate completed exp_049--051 checkpoints with corrected library fusion.

Original run folders are authenticated and read only. No training function is
called. Selection uses calibration, then the existing NP development report.
"""
from __future__ import annotations
import copy
import gc
import json
from pathlib import Path
import numpy as np
from . import next72 as n72, experiment_validation as ev, wildcard_recovery as wr
from . import wildcard_model as wm


def _source(ctx, number, relative):
    root=Path(ctx['paths'].CKPTS).resolve()
    folder=(root/relative).resolve()
    if not folder.is_relative_to(root):raise ValueError('Pilot source must remain inside CKPTS')
    identity_path=folder/'run_identity.json'
    manifest_path=folder/'split_manifest.json'
    if not identity_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError('Pilot needs its original run identity and split manifest: '+str(folder))
    identity=json.loads(identity_path.read_text())
    if wr.fingerprint(identity)[:20]!=folder.name:
        raise ValueError('Pilot source identity does not match its digest folder')
    cfg=identity['config']
    if cfg['exp_id']!='exp_'+number:
        raise ValueError('Pilot experiment number does not match selected source')
    manifest=json.loads(manifest_path.read_text())
    if manifest!=ctx['manifest']:
        raise ValueError('Pilot source and finishing run do not share the exact frozen split')
    if identity['inputs'].get('parent')!=ctx['parent']['parent_digest']:
        raise ValueError('Pilot source used a different wildcard parent')
    return folder,cfg,dict(source=str(folder),source_identity=ev.file_digest(identity_path),
                           source_manifest=ev.file_digest(manifest_path),source_stamp=identity['code_stamp'])


def _context(ctx, number, config, provenance):
    child=dict(ctx)
    child['cfg']=dict(config)
    for name in ('finish_library_ppm','finish_library_candidates'):
        if name in ctx['cfg']:child['cfg'][name]=ctx['cfg'][name]
    child['out']=Path(ctx['out'])/('pilot_'+number)/provenance['asset_digest'][:20]
    child['out'].mkdir(parents=True,exist_ok=True)
    child['cases_cache']={}
    n72.atomic_json(dict(**provenance,training_resumed=False,
                        evaluation='Corrected independent library; original training configuration and weights.'),
                    child['out']/'source_provenance.json')
    return child


def _cases(folder,template,label,progress):
    """Use the pilot's actual saved neural universe, including any explicit CONFIG edits."""
    result={}
    for proxy,case in template.items():
        base=folder/label/proxy
        files=sorted((base/'unary').glob('*.json'))
        if {p.stem for p in files}!=set(case['nodes']):
            raise ValueError('Pilot saved cohort differs from the shared frozen query population: '+str(base))
        value=dict(case,nodes={},generation={})
        for path in progress(files,desc='Read pilot '+label+'/'+proxy+' neural states'):
            key=path.stem;node=json.loads(path.read_text())
            node['legacy_library_top']=node['library_top']
            node['independent_library']=copy.deepcopy(case['nodes'][key]['independent_library'])
            node['library_top']=max((r['score'] for r in node['independent_library']),default=0.)
            value['nodes'][key]=node
            cached=base/'generation'/path.name
            if not cached.is_file():raise FileNotFoundError('Missing completed pilot cache: '+str(cached))
            value['generation'][key]=json.loads(cached.read_text())
        result[proxy]=value
    return result


def _weight_file(folder, candidates):
    for relative in candidates:
        path=folder/relative
        if path.is_file():return path
    raise FileNotFoundError('Missing completed pilot checkpoint: '+str(folder)+'; expected '+str(candidates))


def _check_generated(saved):
    for row in saved['rows']:
        if row['key']!=__import__('casmi.metric',fromlist=['smiles_to_inchikey14']).smiles_to_inchikey14(row['smiles']):
            raise ValueError('Pilot saved generated SMILES/key mismatch')
        scores=np.asarray(row['scores'],dtype=float)
        if scores.shape!=(2,) or not np.isfinite(scores).all():
            raise ValueError('Pilot saved generated scores are invalid')


def _assembly_arms(folder, cases, label, progress):
    arms={name:copy.deepcopy(cases) for name in ('assembly','local_edit')}
    files={}
    for name,arm in arms.items():
        for proxy,case in arm.items():
            for key in progress(sorted(case['nodes']),desc='Read pilot 051 '+label+'/'+proxy+'/'+name):
                path=folder/'generation'/label/proxy/name/(key+'.json')
                if not path.is_file():
                    raise FileNotFoundError('Pilot 051 must finish its cached proposals before replay: '+str(path))
                saved=json.loads(path.read_text());_check_generated(saved)
                case['generation'][key]=saved
                files[str(path.relative_to(folder))]=ev.file_digest(path)
    return arms,files


def run(ctx, calibration, report, sources, progress):
    """sources={'049':'exp_049/v1/<digest>',...}; empty strings skip explicitly."""
    import torch
    from . import hard_negative as hn, forward_spectrum as fs, fragment_assembly as fa
    unknown=set(sources)-{'049','050','051'}
    if unknown:raise ValueError('Unknown pilot source numbers: '+str(sorted(unknown)))
    results={}
    for number in ('049','050','051'):
        relative=sources.get(number,'')
        if not relative:
            results[number]=dict(status='SKIPPED',reason='No completed source run selected; no training started.')
            print('Pilot',number,'skipped: enter its completed run directory to re-evaluate.',flush=True)
            continue
        folder,config,provenance=_source(ctx,number,relative)
        marker=folder/{'049':'hard_negative_metrics.json','050':'forward_metrics.json','051':'assembly_metrics.json'}[number]
        if not marker.is_file():raise FileNotFoundError('Pilot must finish before checkpoint replay: '+str(marker))
        # A changed checkpoint/candidate cache gets a distinct replay namespace.
        inventory=[marker]+sorted((folder/'calibration').rglob('*.json'))+sorted((folder/'np_report').rglob('*.json'))
        if number=='049':
            inventory += [_weight_file(folder,[a+'_selected_weights.pt','finetune_'+a+'/best.pt']) for a in ('random','hard')]
        elif number=='050':inventory += [_weight_file(folder,['forward_training/best.pt'])]
        else:inventory += [folder/'fragment_bank'/'bank.json']+sorted((folder/'generation').rglob('*.json'))
        inventory_hashes={str(p.relative_to(folder)):ev.file_digest(p) for p in inventory}
        provenance['asset_digest']=wr.fingerprint(inventory_hashes)
        child=_context(ctx,number,config,provenance)
        n72.atomic_json(inventory_hashes,child['out']/'input_hashes.json')
        pilot_cal=_cases(folder,calibration,'calibration',progress)
        pilot_report=_cases(folder,report,'np_report',progress)
        hashes={}
        print('Pilot',number,'read-only source:',folder,flush=True)
        if number=='049':
            models={}
            for arm in ('random','hard'):
                path=_weight_file(folder,[arm+'_selected_weights.pt','finetune_'+arm+'/best.pt'])
                hashes[str(path.relative_to(folder))]=ev.file_digest(path)
                model=wm.make_model(child['model_cfg'])
                model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
                model.to(child['device']).eval().requires_grad_(False);models[arm]=model
            result=hn.final_report(child,models,pilot_cal,pilot_report,child['cfg'])
            del models,model
        elif number=='050':
            path=_weight_file(folder,['forward_training/best.pt'])
            hashes[str(path.relative_to(folder))]=ev.file_digest(path)
            model=fs.make_model(child['cfg'])
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
            model.to(child['device']).eval().requires_grad_(False)
            policy,grid=fs.select(child,model,pilot_cal,progress)
            result=fs.run_report(child,model,pilot_report,policy)
            del model
        else:
            bank_path=folder/'fragment_bank'/'bank.json'
            if not bank_path.is_file():raise FileNotFoundError('Missing original completed fragment bank: '+str(bank_path))
            hashes[str(bank_path.relative_to(folder))]=ev.file_digest(bank_path)
            cal_arms,cal_hashes=_assembly_arms(folder,pilot_cal,'calibration',progress)
            selected=fa.calibrate(child,pilot_cal,cal_arms,progress)
            del cal_arms;gc.collect()
            np_arms,np_hashes=_assembly_arms(folder,pilot_report,'np_report',progress)
            old_metrics=folder/'assembly_metrics.json'
            oracle=(json.loads(old_metrics.read_text()).get('truth_assisted_oracle',{}) if old_metrics.is_file()
                    else dict(status='Original oracle summary unavailable; not rerun in checkpoint-only replay.'))
            result=fa.report(child,pilot_report,np_arms,selected,oracle)
            hashes.update(cal_hashes);hashes.update(np_hashes)
            del np_arms
        result['checkpoint_replay']=dict(training_resumed=False,source=provenance,asset_hashes=hashes,
            scope='Same saved learned weights/proposals; corrected independent library/fusion evaluation. NP is iterative development.')
        n72.atomic_json(result,child['out']/'replay_metrics.json')
        results[number]=dict(status='COMPLETED',output=str(child['out']),metrics=result)
        del pilot_cal,pilot_report
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    n72.atomic_json(results,Path(ctx['out'])/'pilot_replay_metrics.json')
    return results
