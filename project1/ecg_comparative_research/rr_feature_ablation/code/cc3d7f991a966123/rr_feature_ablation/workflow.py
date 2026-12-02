"""User-authorized Dataset B R0/R1/R2 automatic training; explicit stage commands remain available."""
import argparse
from pathlib import Path
from datetime import datetime
import uuid
import subprocess
import sys
import time
import tempfile
import traceback
import numpy as np
import pandas as pd
import torch
from .core import sha,digest,read_json,save_json,log,set_log_path,versions,seed_all,run_lock,resolve_device
from .data import validate_config,prepare,verify_complete,ReferenceDataset
from .legacy import preprocessing as legacy
from .model import MODELS,NormalReferenceClassifier
from .engine import train_until,evaluate,weights_from_train,common_initial_hash,component_hashes
from .storage import probe_storage
from .report import generate,pilot_report


def sources():
    parent=Path(__file__).parent
    return {p.relative_to(parent).as_posix():sha(p) for p in sorted(parent.rglob('*.py'))}


def inspect(project):
    print(dict(project=str(project),python=sys.version,packages=versions(),
        original_mitdb_headers=len(list((project/'data'/'mitdb').glob('*.hea'))),
        baseline_folders=[str(p) for p in (project/'ecg_comparative_research'/'baselines').glob('xia2023_cnn_transformer*')],
        policy='read-only inventory; existing W1/grid processes are never signaled'),flush=True)
    try:
        r=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=10)
        print(r.stdout or r.stderr,flush=True)
    except (OSError,subprocess.TimeoutExpired): print('nvidia-smi unavailable',flush=True)


def smoke(root,config,device):
    root=Path(root); results=[]; common=[]
    with ReferenceDataset(root/'inputs'/'B'/'train') as data:
        batch=None
        weights=weights_from_train(data,config,device)
        for name in MODELS:
            data.rr_variant=name
            batch=next(iter(data.loader(min(config['batch_size'],len(data)))))
            seed_all(config['seed'],config['cpu_threads'])
            model=NormalReferenceClassifier(name,config).to(device); common.append(component_hashes(model))
            optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
            current=batch['current'].to(device).detach().clone().requires_grad_(True)
            reference=batch['reference'].to(device).detach().clone().requires_grad_(True) if name in MODELS else None
            mapping=batch['reference_map'].to(device); rr=batch['rr'].to(device); target=batch['labels'].to(device)
            shapes={}; handles=[]
            for i,layer in enumerate(model.cnn.convolutions):
                def hook(module,args,output,i=i): shapes[f'cnn_{i}_{module.__class__.__name__}']=list(output.shape)
                handles.append(layer.register_forward_hook(hook))
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(device)
            start=time.perf_counter(); trace={}
            logits=model(current,reference,mapping,rr,trace)
            loss=torch.nn.functional.cross_entropy(logits,target,weight=weights)
            loss.backward()
            if tuple(logits.shape)!=(len(target),3) or not torch.isfinite(loss): raise ValueError('Smoke shape/loss failure')
            if name in MODELS and (reference.grad is None or reference.grad.abs().sum()<=0): raise ValueError('Normal reference CNN graph disconnected')
            if current.grad is None or current.grad.abs().sum()<=0: raise ValueError('Current CNN graph disconnected')
            if name=='NO_ATTENTION':
                if model.attention.query.weight.grad is None or model.attention.key.weight.grad is None:
                    raise ValueError('Q/K graph disconnected')
            torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip_norm'],error_if_nonfinite=True)
            optimizer.step()
            if device.type=='cuda': torch.cuda.synchronize(device)
            seconds=time.perf_counter()-start
            for handle in handles: handle.remove()
            probe_storage(root/'smoke_storage')
            with tempfile.TemporaryDirectory(prefix='roundtrip_',dir=root/'smoke_storage'/'model_weights') as directory:
                path=Path(directory)/'weights.pt'; torch.save(model.state_dict(),path)
                restored=NormalReferenceClassifier(name,config)
                restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                for k,v in restored.state_dict().items(): torch.testing.assert_close(v,model.state_dict()[k].cpu(),rtol=0,atol=0)
            entry=dict(model=name,status='PASS',device=str(device),batch_size=len(target),parameter_count=model.specification()['parameter_count'],
                batch_forward_backward_seconds=seconds,rough_train_epoch_seconds=seconds*np.ceil(len(data)/len(target)),
                timing_note='single-batch extrapolation, not a measured full GPU epoch',
                gpu_peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
                current_shape=list(current.shape),normal_shape=list(reference.shape) if reference is not None else None,embedding_shape=list(trace['current_embedding'].shape),
                normal_embedding_shape=list(trace['normal_embeddings'].shape) if trace['normal_embeddings'] is not None else None,
                RR_feature_shape=list(rr.shape),signed_difference_shape=list(trace['signed_difference'].shape) if trace['signed_difference'] is not None else None,
                classifier_input_shape=list(trace['features'].shape),output_shape=list(logits.shape),cnn_layer_shapes=shapes,
                normal_gradient_sum=float(reference.grad.abs().sum()) if reference is not None else None,CNN_encoded_waveforms=trace['cnn_encoded_waveforms'],
                train_only_weights=None if weights is None else weights.cpu().tolist())
            if name=='NO_ATTENTION': entry.update(attention_weight_shape=list(trace['head_weights'].shape),
                Q_gradient_norm=float(model.attention.query.weight.grad.norm()),K_gradient_norm=float(model.attention.key.weight.grad.norm()))
            results.append(entry); log(f'SMOKE PASS {name}: batch={len(target)} time={seconds:.3f}s, params={entry["parameter_count"]}')
    if len({r['CNN'] for r in common})!=1 or len({r['MLP_output'] for r in common})!=1 or False:
        raise ValueError('R0/R1/R2 shared component initialization differs')
    result=dict(status='PASS',models=results,common_initial_component_hashes=common,config_digest=digest(config),
        run_identity=read_json(root/'RUN.json')['identity'],input_train_sha256=sha(root/'inputs'/'B'/'train'/'COMPLETE.json'),
        CPU_smoke_not_GPU_benchmark=device.type=='cpu',main_training_started=False)
    output=root/'reports'/('smoke_'+str(device).replace(':','_')+'.json'); save_json(output,result)
    return result


def verify_prepared(root):
    prepared=read_json(root/'PREPARED.json')
    if sha(root/'rr_feature_policy.json')!=prepared['rr_feature_policy_sha256']: raise ValueError('RR feature policy changed')
    if prepared['status']!='PASS': raise ValueError('Preparation did not pass')
    if sha(root/'rr_clipping.json')!=prepared['rr_clipping_sha256']: raise ValueError('Train-only RR clipping changed')
    for split,expected in prepared['input_hashes'].items():
        path=root/'inputs'/'B'/split
        if sha(path/'COMPLETE.json')!=expected: raise ValueError('Prepared inventory changed')
        verify_complete(path)
        source=read_json(path/'source_reference.json')
        if sha(Path(source['cache'])/'COMPLETE.json')!=source['cache_complete_sha256']: raise ValueError('External cache inventory changed')
        verify_complete(source['cache'])


def auto_run(args,config,project,workspace):
    """Full run authorized by the user's request; scientific/diagnostic guards remain active."""
    execution=config.get('execution',{})
    if execution.get('train') and not execution.get('training_authorized'):
        raise ValueError('Automatic main training is not authorized')
    identity=digest(dict(config=config,sources=sources(),versions=versions()))
    root=Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    if root is None and not args.new_run and (workspace/'LATEST_RUN.json').exists():
        candidate=Path(read_json(workspace/'LATEST_RUN.json')['root'])
        if (candidate/'RUN.json').exists():
            prior=read_json(candidate/'RUN.json')
            if prior['identity']==identity and prior['project']==str(project): root=candidate
    if root is None: root=workspace/'runs'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_auto_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True,exist_ok=True)
    common=['--project',str(project),'--run-dir',str(root)]
    for option in ['config','phase1','raw','baseline','grid']:
        value=getattr(args,option)
        if value: common+=['--'+option,str(value)]
    stages=[('prepare',['--prepare']),('smoke',['--smoke']),('pilot',['--pilot']),
            ('train',['--train','--approve-main-training']),('evaluate',['--evaluate']),('report',['--report'])]
    with run_lock(root/'auto_driver'):
        try:
            for stage,command in stages:
                if not execution.get(stage,False): continue
                # Reuse whole completed phases without allocating another GPU context.
                if stage in ['pilot','train']:
                    marker='PILOT_COMPLETE.json' if stage=='pilot' else 'TRAINING_COMPLETE.json'
                    if all((root/'experiments'/name/marker).exists() for name in MODELS):
                        for name in MODELS: train_until(root,name,config,torch.device('cpu'),'pilot' if stage=='pilot' else 'main')
                        log('AUTO '+stage+': completed checkpoints verified/reused'); continue
                if stage=='evaluate' and all((root/'experiments'/name/split/'COMPLETE.json').exists() for name in MODELS for split in ['validation','test']):
                    from .storage import verify_evaluation
                    for name in MODELS:
                        for split in ['validation','test']: verify_evaluation(root/'experiments'/name/split)
                    log('AUTO evaluation: completed artifacts verified/reused'); continue
                save_json(root/'AUTO_RUN_STATE.json',dict(status='RUNNING',stage=stage,execution=execution))
                log('AUTO stage: '+stage+' | '+str(root))
                main(common+command)
            count=sum((root/'experiments'/name/'test'/'COMPLETE.json').exists() for name in MODELS)
            save_json(root/'AUTO_RUN_STATE.json',dict(status='COMPLETED' if count==3 else 'REQUESTED_STAGES_FINISHED',completed_test_models=count,planned=3))
            log(f'AUTO FINISHED: {count}/3 Test results. Report: {root/"reports"/"comparison_summary.html"}')
        except BaseException as error:
            save_json(root/'AUTO_RUN_ERROR.json',dict(status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'FAILED',error=repr(error),traceback=traceback.format_exc()))
            raise
    return root


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',default='.')
    parser.add_argument('--config'); parser.add_argument('--phase1'); parser.add_argument('--raw'); parser.add_argument('--baseline'); parser.add_argument('--grid')
    parser.add_argument('--run-dir'); parser.add_argument('--new-run',action='store_true')
    parser.add_argument('--approve-main-training',action='store_true')
    parser.add_argument('--smoke-device',default='cpu')
    actions=parser.add_mutually_exclusive_group()
    for name in ['inspect','prepare','smoke','pilot','train','evaluate','report','test','all']:
        actions.add_argument('--'+name,action='store_true')
    args=parser.parse_args(argv)
    if args.train and not args.approve_main_training:
        parser.error('Main training requires pilot timing/diagnostics review and explicit --approve-main-training. No main training started.')
    config=read_json(args.config or Path(__file__).parent/'config.json'); validate_config(config)
    seed_all(config['seed'],config['cpu_threads']); project=Path(args.project).expanduser().resolve()
    if args.test:
        import unittest
        from . import tests
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(tests))
        if not result.wasSuccessful(): raise SystemExit(1)
        return
    if args.inspect: inspect(project); return
    workspace=project/'ecg_comparative_research'/'rr_feature_ablation'
    default=not any(getattr(args,k) for k in ['prepare','smoke','pilot','train','evaluate','report'])
    if args.all or (default and config.get('execution',{}).get('auto_run',False)):
        return auto_run(args,config,project,workspace)
    root=Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    identity=digest(dict(config=config,sources=sources(),versions=versions()))
    if root is None and not args.new_run and (workspace/'LATEST_RUN.json').exists():
        candidate=Path(read_json(workspace/'LATEST_RUN.json')['root'])
        if (candidate/'RUN.json').exists() and read_json(candidate/'RUN.json')['identity']==identity:
            root=candidate
    if default or args.prepare:
        phase1=legacy.locate_phase1(project,args.phase1)
        raw=Path(args.raw).resolve() if args.raw else project/'data'/'mitdb'
        if root is None: root=workspace/'runs'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
        root.mkdir(parents=True,exist_ok=True); set_log_path(root/'logs'/'workflow.log')
        if (root/'RUN.json').exists():
            state=read_json(root/'RUN.json')
            if state['identity']!=identity or state['project']!=str(project) or state['phase1']!=str(phase1):
                raise ValueError('Existing run differs; use --new-run')
        else:
            if any(p.name not in ['logs','auto_driver','AUTO_RUN_STATE.json','AUTO_RUN_ERROR.json'] for p in root.iterdir()):
                raise FileExistsError('Unknown run files preserved; choose a new folder')
            save_json(root/'RUN.json',dict(identity=identity,project=str(project),phase1=str(phase1),raw=str(raw),config=config,sources=sources(),versions=versions(),
                baseline=args.baseline,grid=args.grid,synthetic=False))
            save_json(root/'config.json',config)
        with run_lock(root):
            prepare(project,phase1,raw,root,config,args.baseline)
            baseline=args.baseline or str(Path(read_json(root/'inputs'/'B'/'train'/'source_reference.json')['cache']).parents[2])
            grid=args.grid
            pointer=project/'ecg_comparative_research'/'transformer_grid_search'/'LATEST_RUN.json'
            if grid is None and pointer.exists(): grid=read_json(pointer)['root']
            state=read_json(root/'RUN.json'); state.update(baseline=baseline,grid=grid); save_json(root/'RUN.json',state)
            for name in MODELS: probe_storage(root/'experiments'/name)
            save_json(root/'PREPARED.json',dict(status='PASS',rr_feature_policy_sha256=sha(root/'rr_feature_policy.json'),rr_clipping_sha256=sha(root/'rr_clipping.json'),input_hashes={s:sha(root/'inputs'/'B'/s/'COMPLETE.json') for s in ['train','validation','test']}))
            save_json(workspace/'LATEST_RUN.json',dict(root=str(root)))
            if default: smoke(root,config,torch.device('cpu'))
            generate(root,baseline,grid)
        log('PREPARATION PASS. No pilot/main GPU training started. When GPU is free run --pilot. Run: '+str(root))
        return
    if root is None: raise FileNotFoundError('Run --prepare first or provide --run-dir')
    state=read_json(root/'RUN.json'); set_log_path(root/'logs'/'workflow.log')
    if state['identity']!=identity or state['project']!=str(project): raise ValueError('Run/source/config/version mismatch')
    with run_lock(root):
        verify_prepared(root)
        baseline=args.baseline or state.get('baseline'); grid=args.grid or state.get('grid')
        if args.report:
            pilot_report(root,config); generate(root,baseline,grid); return
        if args.smoke:
            device,resources=resolve_device(dict(config,device=args.smoke_device)); save_json(root/'reports'/'smoke_resources.json',resources)
            smoke(root,config,device); return
        # Strict original source audit before any pilot/main/evaluation computation.
        legacy.preflight(state['phase1'],state['raw'])
        if args.train:
            review=pilot_report(root,config)
            if review['status']!='PASS': raise ValueError('Pilot incomplete or severe prediction-collapse diagnostic: review/fix before main training')
        if args.evaluate and not all((root/'experiments'/n/'TRAINING_COMPLETE.json').exists() for n in MODELS):
            raise ValueError('All three main trainings must finish before final Test')
        device,resources=resolve_device(config); save_json(root/'reports'/'resources.json',resources)
        if args.pilot:
            # Actual chosen-device gradient/memory probe happens before the five-epoch pilot.
            smoke(root,config,device)
        for name in MODELS:
            try:
                if args.pilot or args.train:
                    train_until(root,name,config,device,'pilot' if args.pilot else 'main')
                else:
                    evaluate(root,name,config,device,'validation'); evaluate(root,name,config,device,'test')
            except BaseException as error:
                save_json(root/'experiments'/name/'status.json',dict(status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'FAILED',
                    error=repr(error),traceback=traceback.format_exc()))
                raise
        verify_prepared(root); legacy.preflight(state['phase1'],state['raw'])
        if args.pilot:
            review=pilot_report(root,config)
            log(f'PILOT FINISHED: {review["status"]}; remaining maximum budget estimate {review["remaining_max_budget_seconds"]/3600:.2f}h. Report before requesting main-training approval.')
        generate(root,baseline,grid)
        log('Requested stage complete')


if __name__=='__main__': main()
