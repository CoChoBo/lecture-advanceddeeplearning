from pathlib import Path
import random
import time
import numpy as np
import pandas as pd
import torch
from .model import XiaCNNTransformer, focal_loss
from .dataset import BeatSequenceDataset, loader
from .evaluate import predict_unique, verify_cache
from .preprocessing import preflight
from .utils import (CLASSES, EXPERIMENTS, save_json, read_json, digest, sha, seed_all,
                   source_code_hashes, get_device, resources, validate_config)


def optimizer_for(model,config):
    return torch.optim.RMSprop(model.parameters(),lr=config['learning_rate'],alpha=config['rmsprop_alpha'],
        eps=config['rmsprop_epsilon'],momentum=0.,weight_decay=0.,centered=False)


def save_checkpoint(path,payload):
    path=Path(path)
    temp=path.with_name(path.name+'.tmp')
    torch.save(payload,temp)
    temp.replace(path)


def smoke_test(baseline,config,include_actual_inputs=True):
    """One forward/backward batch only; does not create training checkpoints."""
    validate_config(config)
    baseline=Path(baseline)
    seed_all(config['seed'],config['cpu_threads'])
    device=get_device(config['device'],config['minimum_free_gpu_MiB'])
    report=dict(resources=resources(),device=str(device),tests={})
    for key in (['synthetic','A','B'] if include_actual_inputs else ['synthetic']):
        seed_all(config['seed'],config['cpu_threads'])
        model=XiaCNNTransformer(config['dropout'],config['head_dim']).to(device)
        opt=optimizer_for(model,config)
        if key=='synthetic':
            waves=torch.randn(2,15,280); rr=torch.ones(2,15,1)
            valid=torch.ones(2,15,dtype=torch.bool); valid[-1,-3:]=False
            labels=torch.arange(30).reshape(2,15)%3; labels[~valid]=-100
        else:
            cache=baseline/'cache'/key/'train'
            verify_cache(cache)
            data=BeatSequenceDataset(cache)
            batch=next(iter(loader(data,batch_size=2)))
            waves,rr,valid,labels=(batch[n] for n in ['waves','rr','valid','labels'])
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
        trace={}
        logits=model(waves.to(device),rr.to(device),valid.to(device),trace)
        loss=focal_loss(logits,labels.to(device),valid.to(device),config['focal_alpha'],config['focal_gamma'])
        opt.zero_grad(); loss.backward()
        if not torch.isfinite(loss) or not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError('Nonfinite smoke forward/backward')
        opt.step()
        report['tests'][key]=dict(status='PASS',loss=float(loss.detach().cpu()),shapes=trace,
            parameter_count=sum(p.numel() for p in model.parameters()),
            gpu_peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None)
        del opt,model
    save_json(baseline/'reports'/'smoke_test.json',report)
    return report


def train_baseline(key,phase1,raw,baseline,config,resume=False):
    validate_config(config)
    if key not in {'A','B'}: raise ValueError('Choose A or B')
    baseline=Path(baseline)
    audit,sets=preflight(phase1,raw,baseline/'reports'/'preflight.json')
    cache_train=baseline/'cache'/key/'train'
    cache_val=baseline/'cache'/key/'validation'
    cache_hashes={s:verify_cache(baseline/'cache'/key/s) for s in ['train','validation']}
    # Bind preprocessing settings to the verified source and the current config.
    for split in ['train','validation']:
        signature=read_json(baseline/'cache'/key/split/'COMPLETE.json')['signature']
        from .preprocessing import PREPROCESS_VERSION
        frame=sets[key][split]
        expected=digest(dict(manifest_signature=audit['manifest_signature'],preprocessing=config['preprocessing'],
            version=PREPROCESS_VERSION,split=split,records=sorted(frame.record_id.unique())))
        if signature!=expected: raise ValueError('Cache preprocessing configuration mismatch')
    import importlib.metadata
    versions={name:importlib.metadata.version(name) for name in ['torch','numpy','pandas','scipy','wfdb','matplotlib']}
    run=dict(experiment_id=EXPERIMENTS[key],dataset=key,config=config,code_hashes=source_code_hashes(),package_versions=versions,
             manifest_signature=audit['manifest_signature'],cache_hashes=cache_hashes)
    experiment=baseline/'experiments'/('intra_patient' if key=='A' else 'inter_patient')
    experiment.mkdir(parents=True,exist_ok=True)
    config_path=experiment/'config.json'
    if config_path.exists():
        if read_json(config_path)!=run: raise ValueError('Frozen experiment configuration differs. Use a new baseline run directory.')
        if (experiment/'TRAINING_COMPLETE.json').exists():
            complete=read_json(experiment/'TRAINING_COMPLETE.json')
            if complete['config_digest']!=digest(run) or sha(experiment/'best.pt')!=complete['best_checkpoint_sha256']:
                raise ValueError('Completed experiment was changed')
            print(f'{EXPERIMENTS[key]} already completed; preserved.')
            return complete
        if not resume: raise FileExistsError('Existing unfinished experiment. Set resume=True to continue it.')
    else:
        if any(experiment.iterdir()): raise FileExistsError('Unrecognized files in experiment directory; preserved')
        if resume: raise FileNotFoundError('No existing experiment to resume')
        save_json(config_path,run)
    seed_all(config['seed'],config['cpu_threads'])
    device=get_device(config['device'],config['minimum_free_gpu_MiB'])
    save_json(experiment/'resources_at_start.json',resources())
    train_data,val_data=BeatSequenceDataset(cache_train),BeatSequenceDataset(cache_val)
    for label in CLASSES:
        if label not in set(train_data.meta.aami_class) or label not in set(val_data.meta.aami_class):
            raise ValueError(f'Train/Validation lacks class after preprocessing: {label}')
    model=XiaCNNTransformer(config['dropout'],config['head_dim']).to(device)
    initial_hash=digest({n:sha_tensor(t) for n,t in model.state_dict().items()})
    opt=optimizer_for(model,config)
    generator=torch.Generator().manual_seed(config['seed'])
    history=[]; first_epoch=1; best=-1.; elapsed=0.
    if resume and (experiment/'last.pt').exists():
        checkpoint=torch.load(experiment/'last.pt',map_location='cpu',weights_only=False)
        if checkpoint['config_digest']!=digest(run): raise ValueError('Resume checkpoint configuration mismatch')
        model.load_state_dict(checkpoint['model']); opt.load_state_dict(checkpoint['optimizer'])
        # Move optimizer state after CPU checkpoint load.
        for state in opt.state.values():
            for name,value in state.items():
                if isinstance(value,torch.Tensor): state[name]=value.to(device)
        first_epoch=checkpoint['epoch']+1; best=checkpoint['best_macro_f1']
        history=checkpoint['history']; elapsed=checkpoint['training_wall_seconds']
        generator.set_state(checkpoint['loader_rng'])
        torch.set_rng_state(checkpoint['torch_rng'])
        random.setstate(checkpoint['python_rng']); np.random.set_state(checkpoint['numpy_rng'])
        if device.type=='cuda' and checkpoint['cuda_rng'] is not None: torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    for epoch in range(first_epoch,config['epochs']+1):
        start=time.perf_counter(); model.train(); total_loss=0.; total_tokens=0
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
        for batch in loader(train_data,config['batch_size'],shuffle=True,generator=generator):
            waves,rr,labels,valid=(batch[n].to(device) for n in ['waves','rr','labels','valid'])
            opt.zero_grad(set_to_none=True)
            logits=model(waves,rr,valid)
            loss=focal_loss(logits,labels,valid,config['focal_alpha'],config['focal_gamma'])
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            loss.backward(); opt.step()
            tokens=int(valid.sum()); total_loss+=float(loss.detach())*tokens; total_tokens+=tokens
        train_seconds=time.perf_counter()-start
        validation,_,_=predict_unique(model,val_data,device,config['batch_size'],config['focal_alpha'],config['focal_gamma'])
        epoch_seconds=time.perf_counter()-start; elapsed+=epoch_seconds
        row=dict(epoch=epoch,train_loss=total_loss/total_tokens,validation_loss=validation['loss'],
            validation_macro_f1=validation['macro_f1'],train_seconds=train_seconds,
            epoch_wall_seconds=epoch_seconds,training_wall_seconds=elapsed,
            gpu_peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0.,
            gpu_peak_reserved_MiB=torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else 0.)
        for label in CLASSES:
            row['validation_'+label+'_f1']=validation['per_class'][label]['f1']
        history.append(row)
        improved=validation['macro_f1']>best
        if improved: best=validation['macro_f1']
        checkpoint=dict(epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),
            config_digest=digest(run),best_macro_f1=best,history=history,training_wall_seconds=elapsed,
            initial_weights_digest=initial_hash,loader_rng=generator.get_state(),torch_rng=torch.get_rng_state(),
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None)
        if improved: save_checkpoint(experiment/'best.pt',checkpoint)
        save_checkpoint(experiment/'last.pt',checkpoint)
        history_path=experiment/'training_history.csv'
        pd.DataFrame(history).to_csv(history_path.with_suffix('.csv.tmp'),index=False)
        history_path.with_suffix('.csv.tmp').replace(history_path)
        print(f"{EXPERIMENTS[key]} epoch {epoch}/{config['epochs']} train={row['train_loss']:.5f} val={row['validation_loss']:.5f} macro-F1={validation['macro_f1']:.4f}",flush=True)
    if not (experiment/'best.pt').exists() or not history or history[-1]['epoch']!=config['epochs']:
        raise ValueError('Training not finalized')
    result=dict(status='PASS',epochs=config['epochs'],best_macro_f1=best,config_digest=digest(run),
        best_checkpoint_sha256=sha(experiment/'best.pt'),last_checkpoint_sha256=sha(experiment/'last.pt'),
        training_wall_seconds=elapsed,parameter_count=sum(p.numel() for p in model.parameters()),
        initial_weights_digest=initial_hash,train_unique_beats=len(train_data.meta),train_windows=len(train_data),
        validation_unique_beats=len(val_data.meta),validation_windows=len(val_data))
    save_json(experiment/'TRAINING_COMPLETE.json',result)
    return result


def sha_tensor(tensor):
    import hashlib
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()
