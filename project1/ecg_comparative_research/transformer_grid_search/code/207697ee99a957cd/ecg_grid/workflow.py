"""Sequential configured grid -> frozen top6 -> six CLS -> final Test evaluations."""
import argparse
import itertools
import os
from pathlib import Path
import traceback
import numpy as np
import pandas as pd
import torch
from .core import log,sha,digest,read_json,save_json,versions,resolve_device,run_lock,seed_all
from .data import locate_phase1,audited_phase1,prepare_inputs,verify_inputs,GridDataset,loader,managed_inputs
from .models import ECGTransformer
from .engine import train_run,evaluate_run,make_model,verify_weight_storage
from .report import save_tables,select_top,generate_report
from .xia_compat.model import focal_loss


def grid_specs(config):
    specs=[]
    for model,length,rr,key in itertools.product(config['models'],config['sequence_lengths'],config['rr_dimensions'],config['datasets']):
        identifier=f'{model}_SEQ{length}_RR{rr}_DATASET_{key}_SEED{config["seed"]}'
        specs.append(dict(id=identifier,model=model,sequence_length=length,rr_dim=rr,dataset=key,cls=False))
    expected=3*len(config['sequence_lengths'])*3*2
    if len(specs)!=expected or len({s['id'] for s in specs})!=expected: raise ValueError('Grid conditions are not unique/complete')
    return specs


def validate_config(config):
    for name,expected in [('models',['M1','M2','M3']),('rr_dimensions',[1,2,3]),('datasets',['A','B'])]:
        if config[name]!=expected: raise ValueError('Fixed scientific grid mismatch: '+name)
    for name,value in [('seed',42),('embedding_dim',128),('attention_heads',8),('ffn_dim',256),('dropout',.1),('batch_size',16),('training_stride',3),('top_k_per_dataset',3)]:
        if config[name]!=value: raise ValueError(f'This grid fixes {name}={value}')
    if config['sequence_lengths'] not in [[10,15],[5,10,15]]: raise ValueError('Supported sequence grid: [10,15] or [5,10,15]')
    if config['epochs']<1 or config.get('cls_epochs',100)<1 or config.get('early_stopping_patience',10)<1 or not 1<=config['micro_batch_size']<=16 or config['cpu_threads'] not in {1,2}:
        raise ValueError('Invalid epochs/micro-batch/thread configuration')


def source_hashes():
    root=Path(__file__).parent
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*.py')) if not p.name.startswith('test_')}


@managed_inputs
def shape_tests(root,config,device,actual_inputs=True):
    seed_all(config['seed'],config['cpu_threads'])
    shapes=[]
    for model,length,rr,cls in itertools.product(['M1','M2','M3'],[5,10,15],[1,2,3],[False,True]):
        log(f'Shape/backward gate: {model} SEQ{length} RR{rr} CLS={cls}')
        network=ECGTransformer(model,rr,length,cls,.1).to(device)
        wave=torch.randn(1,length,280,device=device); features=torch.ones(1,length,rr,device=device)
        valid=torch.ones(1,length,dtype=torch.bool,device=device); valid[:,-1]=False
        labels=torch.arange(length,device=device)[None,:]%3; labels[~valid]=-100
        trace={}; logits=network(wave,features,valid,trace)
        if tuple(logits.shape)!=(1,length,3): raise ValueError('Invalid seq2seq output shape')
        loss=focal_loss(logits,labels,valid,.25,2.); loss.backward()
        if not torch.isfinite(loss) or not all(p.grad is None or torch.isfinite(p.grad).all() for p in network.parameters()):
            raise ValueError('Invalid shape test gradient')
        if cls and not (network.cls_token.grad.abs().sum()>0): raise ValueError('CLS has no beat-loss gradient')
        shapes.append(dict(network.specification(),**trace,status='PASS'))
        del network,logits,loss
    pd.DataFrame([{k:v for k,v in row.items() if not isinstance(v,list)} for row in shapes]).to_csv(Path(root)/'reports'/'model_catalog.csv',index=False)
    tests=dict(shape_and_backward_configurations=len(shapes),status='PASS',real_data_batches=[])
    if actual_inputs:
        for key in ['A','B']:
            data=GridDataset(Path(root)/'inputs'/key/'train',15,3,training=True)
            batch=next(iter(loader(data,1)))
            for model,cls in itertools.product(['M1','M2','M3'],[False,True]):
                seed_all(config['seed'],config['cpu_threads'])
                network=ECGTransformer(model,3,15,cls,.1).to(device)
                optimizer=torch.optim.RMSprop(network.parameters(),lr=.001,alpha=.9,eps=1e-7)
                logits=network(batch['waves'].to(device),batch['rr'].to(device),batch['valid'].to(device))
                loss=focal_loss(logits,batch['labels'].to(device),batch['valid'].to(device),.25,2.)
                loss.backward()
                if not torch.isfinite(loss) or not all(p.grad is None or torch.isfinite(p.grad).all() for p in network.parameters()):
                    raise ValueError('Actual-data smoke loss/gradient is nonfinite')
                optimizer.step()
                path=Path(root)/'reports'/'smoke_state.pt.tmp'; torch.save(network.state_dict(),path)
                restored=ECGTransformer(model,3,15,cls,.1)
                restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); path.unlink()
                for name,value in restored.state_dict().items():
                    torch.testing.assert_close(value,network.state_dict()[name].detach().cpu(),rtol=0,atol=0)
                tests['real_data_batches'].append(dict(dataset=key,model=model,cls=cls,status='PASS',batch_sequences=1,
                    original_beat_ids=data.meta.iloc[data.windows[0][data.windows[0]>=0]].beat_id.tolist()))
                del optimizer,network,restored,logits,loss
    save_json(Path(root)/'reports'/'smoke_tests.json',tests)
    return tests


def update_state(root,grid,cls=None,phase='grid'):
    table=save_tables(root,grid,cls)
    completed=int(table.status.eq('COMPLETED').sum())
    cls_completed=sum((Path(root)/'experiments'/s['id']/'TRAINING_COMPLETE.json').exists() for s in cls or [])
    tested=sum((Path(root)/'experiments'/s['id']/'test'/'COMPLETE.json').exists() for s in grid+(cls or []))
    value=dict(phase=phase,completed_grid_training=completed,total_grid=len(grid),completed_cls_training=cls_completed,
               total_cls=6,completed_test_evaluation=tested,total_test=len(grid)+6)
    save_json(Path(root)/'STATUS.json',value)
    return value


def attempt(root,spec,config,device):
    folder=Path(root)/'experiments'/spec['id']; folder.mkdir(parents=True,exist_ok=True)
    try: train_run(root,spec,config,device); return True
    except KeyboardInterrupt:
        previous=read_json(folder/'status.json') if (folder/'status.json').exists() else {}
        save_json(folder/'status.json',dict(previous,status='INTERRUPTED',error='KeyboardInterrupt; rerun the same command to resume'))
        raise
    except Exception as error:
        previous=read_json(folder/'status.json') if (folder/'status.json').exists() else {}
        status='OOM' if isinstance(error,torch.cuda.OutOfMemoryError) else 'FAILED'
        save_json(folder/'status.json',dict(previous,status=status,error=repr(error),traceback=traceback.format_exc()))
        log(spec['id']+' '+status+': '+repr(error))
        if isinstance(error,PermissionError):
            raise PermissionError('Storage permission failure; workflow stopped before wasting further runs. See '+str(folder/'status.json')) from error
        return False


def run(root,project,phase1,raw,config,baseline_cache=None,prepare_only=False,max_grid_runs=None):
    validate_config(config); root=Path(root)
    with run_lock(root):
        device,resource_state=resolve_device(config); save_json(root/'reports'/'resources.json',resource_state)
        log(f'Checking model_weights storage for all {len(grid_specs(config))} grid experiments')
        for spec in grid_specs(config): verify_weight_storage(root/'experiments'/spec['id'])
        log('Weight storage write/rename/read checks PASS')
        log('Preparing common inputs (never changes Phase1 split manifests)')
        audit,summary=prepare_inputs(project,phase1,raw,root,config,baseline_cache)
        verify_inputs(root)
        save_json(root/'INPUTS_COMPLETE.json',dict(status='PASS',input_hashes={f'{k}/{s}':sha(root/'inputs'/k/s/'COMPLETE.json') for k in ['A','B'] for s in ['train','validation','test']}))
        if not (root/'reports'/'smoke_tests.json').exists():
            log('Checking all 54 tensor configurations and 12 actual-input training batches')
            shape_tests(root,config,device,actual_inputs=True)
        if read_json(root/'reports'/'smoke_tests.json')['status']!='PASS': raise ValueError('Smoke gate did not pass')
        grid=grid_specs(config); save_json(root/f'grid_plan_{len(grid)}.json',grid); update_state(root,grid,phase='READY')
        if prepare_only:
            log('Preparation and actual-input smoke tests PASS; no grid model trained.'); return
        limit=len(grid) if max_grid_runs is None else min(max_grid_runs,len(grid))
        for number,spec in enumerate(grid[:limit],1):
            log(f'GRID {number}/{len(grid)}: {spec["id"]}')
            try: attempt(root,spec,config,device)
            finally: state=update_state(root,grid)
        if state['completed_grid_training']!=len(grid):
            log('Grid incomplete. Inspect grid_results CSV/status.json; rerun the same command to continue. No top6/Test selection was performed.')
            return
        decision=select_top(root,grid,3)
        cls=[]
        for original in decision['selected']:
            spec=dict(original); spec.update(id=original['id']+'_CLS',cls=True,parent_id=original['id']); cls.append(spec)
        save_json(root/'cls_plan_6.json',cls)
        for number,spec in enumerate(cls,1):
            log(f'CLS {number}/6: {spec["id"]}')
            try: attempt(root,spec,config,device)
            finally: state=update_state(root,grid,cls,phase='CLS')
        if state['completed_cls_training']!=6:
            log('CLS training incomplete; no final Test evaluation yet. Rerun to resume.'); return
        # Test is opened for metrics only AFTER Validation selection and ALL training finalization.
        for number,spec in enumerate(grid+cls,1):
            log(f'FINAL TEST {number}/{len(grid)+len(cls)}: {spec["id"]}')
            evaluate_run(root,spec,config,device); update_state(root,grid,cls,phase='FINAL_TEST')
        generate_report(root,grid,cls)
        audited_phase1(phase1,raw); verify_inputs(root)  # Catch source edits during long-running workflow.
        state=update_state(root,grid,cls,phase='COMPLETED')
        save_json(root/'COMPLETE.json',dict(status='PASS',**state))
        log(f'{len(grid)+len(cls)} trainings and final evaluations completed. Report: '+str(root/'reports'/'research_summary.md'))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project'); parser.add_argument('--phase1'); parser.add_argument('--baseline-cache')
    parser.add_argument('--config'); parser.add_argument('--run-label',default='default')
    parser.add_argument('--prepare-only',action='store_true'); parser.add_argument('--status',action='store_true')
    parser.add_argument('--max-grid-runs',type=int)
    args=parser.parse_args(argv)
    if args.max_grid_runs is not None and not 1<=args.max_grid_runs<=54:
        raise ValueError('--max-grid-runs must be between 1 and 54')
    project=Path(args.project).expanduser().resolve() if args.project else None
    if project is None:
        candidates=[p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data'/'mitdb').is_dir()]
        if len(candidates)!=1: raise ValueError('Set --project to the actual project1 directory')
        project=candidates[0].resolve()
    workspace=project/'ecg_comparative_research'/'transformer_grid_search'
    if args.status:
        pointer=read_json(workspace/'LATEST_RUN.json'); print(read_json(Path(pointer['root'])/'STATUS.json')); return
    config=read_json(Path(__file__).parent/'config.json')
    if args.config:
        custom=read_json(args.config)
        if 'preprocessing' in custom:
            custom['preprocessing']=dict(config['preprocessing'],**custom['preprocessing'])
        config.update(custom)
    validate_config(config)
    phase1=locate_phase1(project,args.phase1); raw=project/'data'/'mitdb'
    audit,_=audited_phase1(phase1,raw)
    identity=dict(config=config,source_hashes=source_hashes(),phase1_signature=audit['manifest_signature'],
                  package_versions=versions(),run_label=args.run_label)
    base=workspace/'runs'/digest(identity)[:16]
    # Only unfinished INPUT preparation selects a new attempt. Finished training is automatically reused/resumed.
    root=base
    for number in range(10000):
        root=base if number==0 else base.with_name(base.name+f'_attempt{number:03d}')
        if not root.exists() or (root/'INPUTS_COMPLETE.json').exists(): break
        if not (root/'inputs').exists() and not (root/'source_cache').exists(): break
        log('Preserving partial input preparation: '+str(root))
    root.mkdir(parents=True,exist_ok=True)
    marker=root/'workflow.json'
    if marker.exists() and read_json(marker)['identity']!=identity: raise ValueError('Workflow identity mismatch')
    save_json(marker,dict(identity=identity,project=str(project),phase1=str(phase1),raw=str(raw)))
    save_json(root/'full_config.json',config); save_json(workspace/'LATEST_RUN.json',dict(root=str(root)))
    log('WORKFLOW ROOT: '+str(root))
    # Mirror console output to Python-owned logs; notebook autosave is never used.
    class Tee:
        def __init__(self,*streams): self.streams=streams
        def write(self,text):
            for stream in self.streams: stream.write(text)
        def flush(self):
            for stream in self.streams: stream.flush()
    import sys
    with (root/'workflow.log').open('a',encoding='utf-8',buffering=1) as stream:
        previous=sys.stdout; sys.stdout=Tee(previous,stream)
        try: run(root,project,phase1,raw,config,args.baseline_cache,args.prepare_only,args.max_grid_runs)
        except BaseException:
            save_json(root/'WORKFLOW_ERROR.json',dict(traceback=traceback.format_exc(),note='Rerun same command; incomplete runs are not completed results'))
            raise
        finally: sys.stdout=previous


if __name__=='__main__': main()
