"""Prepare first. Long training requires an explicit --train --approve-training command."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import uuid
import numpy as np
import pandas as pd
import torch
from .core import log,sha,digest,read_json,save_json,versions,resolve_device,run_lock,seed_all,set_log_path
from .model import MODELS,AdaptiveECG
from .data import validate_config,prepare_project,SplitData,POLICIES,verify_cache,session_plan
from .legacy import preprocessing as legacy
from .engine import train,evaluate,stream,probe_storage,class_weights
from .report import generate


def source_identity():
    root=Path(__file__).parent
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*.py'))}


def inspect(project):
    project=Path(project)
    raw=project/'data'/'mitdb'
    baseline=project/'ecg_comparative_research'/'baselines'
    state=dict(project=str(project),raw=str(raw),raw_headers=len(list(raw.glob('*.hea'))),
        baseline_folders=[str(p) for p in baseline.glob('xia2023_cnn_transformer*') if p.is_dir()],
        grid_workspace_exists=(project/'ecg_comparative_research'/'transformer_grid_search').exists(),
        adaptive_models=list(MODELS),python=sys.version,packages=versions(),
        gpu_state='read-only inventory below; no model/GPU job launched')
    print(state,flush=True)
    try:
        result=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=10)
        print(result.stdout or result.stderr,flush=True)
    except (OSError,subprocess.TimeoutExpired):
        print('nvidia-smi unavailable',flush=True)
    return state


def smoke(root,config,keys=('A','B'),limit=8):
    """At most eight real TRAIN predictions per model/dataset on CPU; never full training."""
    root=Path(root)
    output=root/'reports'; output.mkdir(exist_ok=True)
    result=dict(status='PASS',device='cpu',maximum_predictions_per_case=limit,cases=[],long_training_started=False,
        config_digest=digest(config),train_input_hashes={k:sha(root/'inputs'/k/'train'/'COMPLETE.json') for k in keys})
    for key in keys:
        with SplitData(root/'inputs'/key/'train') as data:
            weights=class_weights(data,config['class_weights'],torch.device('cpu'))
            for name in MODELS:
                seed_all(config['seed'],config['cpu_threads'])
                model=AdaptiveECG(name,config).cpu()
                optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
                score,prob,indices,chunks=stream(model,data,config,torch.device('cpu'),optimizer,weights,max_predictions=limit)
                probe_storage(root/'smoke_storage')
                with tempfile.TemporaryDirectory(prefix='roundtrip_',dir=root/'smoke_storage'/'model_weights') as directory:
                    path=Path(directory)/'model.pt'
                    torch.save(model.state_dict(),path)
                    restored=AdaptiveECG(name,config)
                    restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                    for k,v in restored.state_dict().items():
                        torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)
                result['cases'].append(dict(model=name,dataset=key,status='PASS',predictions=len(indices),
                    finite=bool(np.isfinite(prob).all()),gru_gradient_norm=[c['gru_gradient_norm'] for c in chunks],
                    train_beat_ids=data.meta.iloc[indices].beat_id.tolist(),parameter_count=model.specification()['parameter_count'],
                    train_only_class_weights=None if weights is None else weights.tolist()))
                log(f'SMOKE PASS {name}_{key}: {len(indices)} chronological Train predictions')
    save_json(output/'actual_input_smoke.json',result)
    return result


def auto_run(args,config,project,workspace):
    """User-authorized full pipeline. All stage switches are explicit and checkpoint-safe."""
    execution=config.get('execution',{})
    if execution.get('train') and not (execution.get('training_authorized') or args.approve_training):
        raise ValueError('Full training is not authorized in this configuration')
    root=Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    if root is not None and args.new_run:
        raise ValueError('Use either --new-run or a fixed --run-dir')
    if root is None and not args.new_run and (workspace/'LATEST_RUN.json').exists():
        candidate=Path(read_json(workspace/'LATEST_RUN.json')['root'])
        if (candidate/'RUN.json').exists():
            state=read_json(candidate/'RUN.json')
            compatible=(state['project']==str(project) and state['config']==config and
                        state['sources']==source_identity() and state['versions']==versions())
            if args.phase1: compatible=compatible and Path(state['phase1'])==Path(args.phase1).expanduser().resolve()
            if args.raw: compatible=compatible and Path(state['raw'])==Path(args.raw).expanduser().resolve()
            if args.baseline: compatible=compatible and Path(state.get('baseline') or '')==Path(args.baseline).expanduser().resolve()
            partial=any(p.is_dir() and any(p.iterdir()) and not (p/'COMPLETE.json').exists()
                        for p in (candidate/'inputs').glob('*/*')) if (candidate/'inputs').exists() else False
            if compatible and not partial:
                root=candidate
                log('AUTO: resume matching run '+str(root))
            else:
                log('AUTO: preserve previous run; configuration/source/environment/partial inputs differ')
    if root is None:
        root=workspace/'runs'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_v2_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True,exist_ok=True)
    common=['--project',str(project),'--run-dir',str(root)]
    for option in ['config','baseline','phase1','raw','input_policy']:
        value=getattr(args,option)
        if value: common+=['--'+option.replace('_','-'),str(value)]
    subset=['--models',*args.models,'--datasets',*args.datasets]
    stages=[('prepare',['--prepare']),('smoke',['--smoke']),
            ('train',['--train','--approve-training',*subset]),
            ('evaluate',['--evaluate',*subset]),('report',['--report'])]
    with run_lock(root/'auto_driver'):
        try:
            for stage,command in stages:
                if not execution.get(stage,False): continue
                # Completed scientific outputs are reused without allocating GPU memory again.
                if stage=='smoke' and (root/'reports'/'actual_input_smoke.json').exists():
                    prior=read_json(root/'reports'/'actual_input_smoke.json')
                    if prior.get('status')=='PASS' and len(prior.get('cases',[]))==20 and prior.get('config_digest')==digest(config):
                        log('AUTO smoke: matching completed gate reused'); continue
                if stage=='train' and all((root/'experiments'/f'{name}_{key}'/'TRAINING_COMPLETE.json').exists() for name in args.models for key in args.datasets):
                    # Calls train() on CPU to verify signatures and Best checkpoint checksums, without optimization.
                    for key in args.datasets:
                        for name in args.models: train(root,name,key,config,torch.device('cpu'))
                    log('AUTO train: all selected completed checkpoints verified and reused'); continue
                if stage=='evaluate' and all((root/'experiments'/f'{name}_{key}/test/COMPLETE.json').exists() and
                                             (root/'experiments'/f'{name}_{key}/validation/COMPLETE.json').exists()
                                             for name in args.models for key in args.datasets):
                    from .engine import verify_evaluation
                    for key in args.datasets:
                        for name in args.models:
                            for split in ['validation','test']: verify_evaluation(root/'experiments'/f'{name}_{key}'/split)
                    log('AUTO evaluation: completed artifacts verified and reused'); continue
                save_json(root/'AUTO_RUN_STATE.json',dict(status='RUNNING',stage=stage,execution=execution))
                log('AUTO stage: '+stage+' | '+str(root))
                main(common+command)
            completed=sum((root/'experiments'/f'{name}_{key}/test/COMPLETE.json').exists() for name in MODELS for key in ['A','B'])
            save_json(root/'AUTO_RUN_STATE.json',dict(status='COMPLETED' if completed==20 else 'REQUESTED_STAGES_FINISHED',
                completed_test_experiments=completed,total_test_experiments=20,execution=execution))
            log(f'AUTO FINISHED: {completed}/20 evaluated experiments. Report: {root/"reports"/"experiment_report.html"}')
        except BaseException as error:
            save_json(root/'AUTO_RUN_ERROR.json',dict(status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'FAILED',error=repr(error),traceback=traceback.format_exc()))
            raise
    return root


def local_cache_smoke(baseline,output,config):
    """Local downloaded MIT-BIH caches: provenance checked, original raw audit NOT available."""
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    for key in ['A','B']:
        cache=Path(baseline)/'cache'/key/'train'
        verify_cache(cache)
        meta=legacy.read_frame(cache/'input_manifest.csv')
        # Full Train metadata is needed for Train-only class weights; only 8 wave predictions are executed.
        meta=meta.copy().reset_index(drop=True)
        meta['wave_index']=np.arange(len(meta))
        meta,sessions=session_plan(meta,config)
        folder=output/'inputs'/key/'train'; folder.mkdir(parents=True)
        meta.to_csv(folder/'beats.csv',index=False)
        save_json(folder/'sessions.json',sessions)
        save_json(folder/'source_reference.json',dict(waves_path=str((cache/'waves.npy').resolve()),cache=str(cache.resolve())))
        save_json(folder/'COMPLETE.json',dict(status='PASS',signature='real-cache-prefix-smoke-only',
            hashes={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    result=smoke(output,config)
    result.update(real_MIT_BIH_cached_train_waveforms=True,original_raw_and_phase1_audit_completed=False,
                  limitation='Downloaded Train metadata and 8 predictions per case only. Not a full raw/split audit or trained experiment.')
    save_json(output/'reports'/'actual_input_smoke.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',default='.')
    parser.add_argument('--config')
    parser.add_argument('--phase1')
    parser.add_argument('--raw')
    parser.add_argument('--baseline')
    parser.add_argument('--input-policy',choices=POLICIES)
    parser.add_argument('--run-dir')
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--inspect',action='store_true')
    actions.add_argument('--prepare',action='store_true')
    actions.add_argument('--smoke',action='store_true')
    actions.add_argument('--train',action='store_true')
    actions.add_argument('--evaluate',action='store_true')
    actions.add_argument('--report',action='store_true')
    actions.add_argument('--test',action='store_true')
    actions.add_argument('--all',action='store_true',help='Run all enabled stages sequentially')
    parser.add_argument('--new-run',action='store_true',help='Preserve old runs and begin a new authorized full pipeline')
    parser.add_argument('--approve-training',action='store_true')
    parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    parser.add_argument('--datasets',nargs='+',choices=['A','B'],default=['A','B'])
    args=parser.parse_args(argv)
    if args.train and not args.approve_training:
        parser.error('Long training is disabled. After approval explicitly use --train --approve-training.')
    project=Path(args.project).expanduser().resolve()
    workspace=project/'ecg_comparative_research'/'patient_adaptive_experiments'
    config=read_json(args.config or Path(__file__).parent/'config.json')
    if args.input_policy:
        config['input_policy']=args.input_policy
    validate_config(config)
    seed_all(config['seed'],config['cpu_threads'])
    if args.test:
        import unittest
        from . import tests
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(tests))
        if not result.wasSuccessful():
            raise SystemExit(1)
        return
    no_action=not any([args.inspect,args.prepare,args.smoke,args.train,args.evaluate,args.report,args.test,args.all])
    if args.all or (no_action and config.get('execution',{}).get('auto_run',False)):
        return auto_run(args,config,project,workspace)
    if args.inspect or no_action:
        inspect(project); return
    if args.prepare:
        phase1=legacy.locate_phase1(project,args.phase1)
        raw=Path(args.raw).resolve() if args.raw else project/'data'/'mitdb'
        if args.run_dir:
            root=Path(args.run_dir).expanduser().resolve()
        else:
            root=workspace/'runs'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
        root.mkdir(parents=True,exist_ok=True)
        set_log_path(root/'logs'/'workflow.log')
        identity=digest(dict(config=config,sources=source_identity(),versions=versions()))
        if (root/'RUN.json').exists():
            state=read_json(root/'RUN.json')
            if state['identity']!=identity or state['project']!=str(project):
                raise ValueError('Existing run identity differs. Use a new run directory.')
        else:
            unexpected=[p.name for p in root.iterdir() if p.name not in {'auto_driver','logs','AUTO_RUN_STATE.json'}]
            if unexpected:
                raise FileExistsError('Unrecognized existing run files preserved; select a new run directory: '+str(unexpected))
            save_json(root/'RUN.json',dict(identity=identity,project=str(project),phase1=str(phase1),raw=str(raw),
                config=config,sources=source_identity(),versions=versions(),synthetic=False,baseline=args.baseline))
            save_json(root/'config.json',config)
        with run_lock(root):
            log('Preparing immutable A/B sessions on CPU; existing GPU/grid processes are untouched')
            prepare_project(project,phase1,raw,root,config,args.baseline)
            selected_baseline=args.baseline
            if not selected_baseline and config['input_policy']=='offline_legacy_tend':
                cache_roots={str(Path(read_json(root/'inputs'/k/s/'source_reference.json')['cache']).parents[2])
                             for k in ['A','B'] for s in ['train','validation','test']}
                if len(cache_roots)==1:
                    selected_baseline=next(iter(cache_roots))
                else:
                    log('Multiple existing cache roots: pass --baseline to select a Baseline for comparison; no silent result selection')
            run_state=read_json(root/'RUN.json'); run_state['baseline']=selected_baseline
            save_json(root/'RUN.json',run_state)
            for name in MODELS:
                for key in ['A','B']:
                    probe_storage(root/'experiments'/f'{name}_{key}')
                    save_json(root/'configs'/f'{name}_{key}.json',dict(model=name,dataset=key,**config))
            save_json(root/'PREPARED.json',dict(status='PASS',oracle=True,input_policy=config['input_policy'],
                hashes={f'{k}/{s}':sha(root/'inputs'/k/s/'COMPLETE.json') for k in ['A','B'] for s in ['train','validation','test']}))
            save_json(workspace/'LATEST_RUN.json',dict(root=str(root)))
            generate(root,selected_baseline)
        log('PREPARATION PASS; no long training launched. Run directory: '+str(root)); return
    root=Path(args.run_dir).expanduser().resolve() if args.run_dir else Path(read_json(workspace/'LATEST_RUN.json')['root'])
    set_log_path(root/'logs'/'workflow.log')
    state=read_json(root/'RUN.json')
    if state['project']!=str(project):
        raise ValueError('Run belongs to another project path')
    if state['config']!=config or state['sources']!=source_identity() or state['versions']!=versions():
        raise ValueError('Config/source differs from prepared run; explicitly create a new run rather than overwrite existing results')
    if read_json(root/'PREPARED.json')['status']!='PASS':
        raise ValueError('Preparation has not passed')
    for relative,expected in read_json(root/'PREPARED.json')['hashes'].items():
        if sha(root/'inputs'/relative/'COMPLETE.json')!=expected:
            raise ValueError('Prepared input inventory changed')
    baseline=args.baseline or state.get('baseline')
    with run_lock(root):
        if args.smoke:
            smoke(root,config,args.datasets); return
        if args.report:
            generate(root,baseline); return
        if args.train:
            smoke_result=root/'reports'/'actual_input_smoke.json'
            if not smoke_result.exists() or read_json(smoke_result)['status']!='PASS' or len(read_json(smoke_result)['cases'])!=20 or read_json(smoke_result).get('config_digest')!=digest(config):
                raise ValueError('Run --smoke for both A/B and all 10 models before training')
            case_ids={(r['model'],r['dataset']) for r in read_json(smoke_result)['cases']}
            if case_ids!={(n,k) for n in MODELS for k in ['A','B']}:
                raise ValueError('Smoke gate does not cover every model/dataset')
        # Raw originals and Phase1 inventories checked again immediately before any long learning/evaluation.
        legacy.preflight(state['phase1'],state['raw'])
        device,resource_state=resolve_device(config)
        save_json(root/'reports'/'resources.json',resource_state)
        for key in args.datasets:
            for name in args.models:
                folder=root/'experiments'/f'{name}_{key}'
                try:
                    if args.train:
                        train(root,name,key,config,device)
                    else:
                        evaluate(root,name,key,config,device,'validation')
                        evaluate(root,name,key,config,device,'test')
                    generate(root,baseline)
                except BaseException as error:
                    folder.mkdir(parents=True,exist_ok=True)
                    save_json(folder/'status.json',dict(status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'FAILED',
                        error=repr(error),traceback=traceback.format_exc()))
                    log(f'{name}_{key} stopped: {error!r}')
                    raise  # storage/OOM/model failures never silently continue through all 20
        legacy.preflight(state['phase1'],state['raw'])
        log('Requested phase finished. Test runs are explicit --evaluate only; no Test-based checkpoint selection.')


if __name__=='__main__':
    main()
