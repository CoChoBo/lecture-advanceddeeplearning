import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .core import CLASSES,log,sha,digest,save_json,read_json,seed_all,atomic_checkpoint,load_checkpoint
from .data import GridDataset,loader,managed_inputs
from .models import ECGTransformer
from .xia_compat.model import focal_loss  # EXACT existing paper-form loss; no categorical focal replacement
from .xia_compat.utils import metrics
from .statistics import export_extended


def make_model(spec,config):
    return ECGTransformer(spec['model'],spec['rr_dim'],spec['sequence_length'],spec.get('cls',False),config['dropout'])


def dataset_for(root,spec,split):
    return GridDataset(Path(root)/'inputs'/spec['dataset']/split,spec['sequence_length'],spec['rr_dim'],
                       training=split=='train')


def predict(model,data,device,config,micro):
    model.eval(); sums=np.zeros((len(data.meta),3),dtype='float64'); votes=np.zeros(len(data.meta),dtype=np.int64)
    amp=bool(config['amp'] and device.type=='cuda')
    if device.type=='cuda': torch.cuda.synchronize(device)
    start=time.perf_counter()
    last_progress=start
    with torch.inference_mode():
        evaluation_loader=loader(data,micro)
        for batch_index,batch in enumerate(evaluation_loader,1):
            if batch_index==1 or time.perf_counter()-last_progress>=15:
                log(f'Evaluation batch {batch_index}/{len(evaluation_loader)}'); last_progress=time.perf_counter()
            with torch.autocast(device_type=device.type,enabled=amp):
                logits=model(batch['waves'].to(device),batch['rr'].to(device),batch['valid'].to(device))
            prob=logits.float().softmax(-1).cpu().numpy(); valid=batch['valid'].numpy()
            indices=batch['indices'].numpy()[valid]
            np.add.at(sums,indices,prob[valid]); np.add.at(votes,indices,1)
    if device.type=='cuda': torch.cuda.synchronize(device)
    seconds=time.perf_counter()-start
    if not np.all(votes>0): raise ValueError('Evaluation omitted common beats')
    probabilities=sums/votes[:,None]; labels=np.array(data.labels,copy=True)
    loss=float(focal_loss(torch.tensor(np.log(np.clip(probabilities,1e-12,1)),dtype=torch.float32),
        torch.from_numpy(labels),torch.ones(len(labels),dtype=torch.bool),config['focal_alpha'],config['focal_gamma']))
    result=metrics(labels,probabilities.argmax(-1))
    result.update(loss=loss,inference_seconds=seconds,max_votes=int(votes.max()),
                  common_ids_sha256=sha(data.folder/'common_evaluation_ids.csv') if hasattr(data,'folder') else digest(data.meta.beat_id.tolist()))
    return result,probabilities,votes


def save_predictions(folder,data,result,probabilities,votes):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    predictions=data.meta[['beat_id','record_id','patient_group_id','rpeak_sample','aami_class']].copy()
    predictions['prediction']=[CLASSES[int(i)] for i in probabilities.argmax(-1)]
    predictions['prediction_votes']=votes
    for i,label in enumerate(CLASSES): predictions['probability_'+label]=probabilities[:,i]
    if predictions.beat_id.duplicated().any(): raise ValueError('Duplicate final original-beat predictions')
    predictions.to_csv(folder/'beat_predictions.csv',index=False)
    export_extended(folder,data,probabilities,result)
    pd.DataFrame(result['per_class']).T.to_csv(folder/'classification_report.csv',index_label='class')
    pd.DataFrame(result['confusion_matrix'],index=CLASSES,columns=CLASSES).to_csv(folder/'confusion_matrix.csv',index_label='true_class')
    per_record=[]
    for record,part in predictions.groupby('record_id'):
        idx=part.index.to_numpy(); m=metrics(np.asarray(data.labels)[idx],probabilities[idx].argmax(-1))
        row=dict(record_id=record,total=m['total'],accuracy=m['accuracy'],macro_f1=m['macro_f1'])
        for label in CLASSES:
            row.update({label+'_'+name:value for name,value in m['per_class'][label].items()})
        per_record.append(row)
    pd.DataFrame(per_record).to_csv(folder/'per_record_metrics.csv',index=False)
    save_json(folder/'metrics.json',result)
    save_json(folder/'COMPLETE.json',dict(status='PASS',hashes={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='COMPLETE.json'}))


def verify_result(folder):
    folder=Path(folder); state=read_json(folder/'COMPLETE.json')
    for name,expected in state['hashes'].items():
        if sha(folder/name)!=expected: raise ValueError('Changed prediction/metric artifact: '+str(folder/name))
    return read_json(folder/'metrics.json')


def checkpoint_descriptor(folder,kind):
    desc=read_json(Path(folder)/(kind+'_checkpoint.json'))
    path=(Path(folder)/desc['file']).resolve()
    if Path(folder).resolve() not in path.parents or sha(path)!=desc['sha256']:
        raise ValueError('Checkpoint pointer/integrity mismatch')
    return desc,path


def verify_weight_storage(folder):
    """Probe actual torch serialization, atomic rename, read and cleanup before training."""
    import tempfile
    weights=Path(folder)/'model_weights'
    weights.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='storage_probe_',dir=weights) as directory:
        temporary=Path(directory)/'probe.pt.tmp'
        committed=Path(directory)/'probe.pt'
        torch.save({'probe':torch.tensor([42],dtype=torch.int64)},temporary)
        temporary.replace(committed)
        state=torch.load(committed,map_location='cpu',weights_only=True)
        if state['probe'].tolist()!=[42]: raise RuntimeError('Weight storage read-back mismatch')


def save_epoch(folder,payload,improved):
    folder=Path(folder); checkpoints=folder/'model_weights'; checkpoints.mkdir(exist_ok=True)
    target=checkpoints/f"epoch_{payload['epoch']:04d}.pt"
    temp=target.with_suffix('.pt.tmp'); torch.save(payload,temp); temp.replace(target)
    desc=dict(file=target.relative_to(folder).as_posix(),sha256=sha(target),epoch=payload['epoch'])
    previous=read_json(folder/'last_checkpoint.json') if (folder/'last_checkpoint.json').exists() else None
    save_json(folder/'last_checkpoint.json',desc)  # Only committed generations are resumable.
    if improved: save_json(folder/'best_checkpoint.json',desc)
    keep={desc['file'],read_json(folder/'best_checkpoint.json')['file']}
    if previous: keep.add(previous['file'])
    # Retain Best, Last and previous committed epoch; prune only our own old generations.
    for path in checkpoints.glob('epoch_*.pt'):
        if path.relative_to(folder).as_posix() not in keep:
            if path.resolve().parent!=checkpoints.resolve(): raise ValueError('Unsafe checkpoint path')
            path.unlink()


def frozen_identity(root,spec,config):
    return dict(spec=spec,config=config,workflow=read_json(Path(root)/'workflow.json')['identity'],
                inputs={s:sha(Path(root)/'inputs'/spec['dataset']/s/'COMPLETE.json') for s in ['train','validation','test']})


@managed_inputs
def _train_attempt(root,spec,config,device,micro):
    folder=Path(root)/'experiments'/spec['id']; folder.mkdir(parents=True,exist_ok=True)
    identity=frozen_identity(root,spec,config); signature=digest(identity)
    if (folder/'config.json').exists():
        if read_json(folder/'config.json')!=identity: raise ValueError('Saved experiment does not match current scientific configuration')
    else: save_json(folder/'config.json',identity)
    if (folder/'TRAINING_COMPLETE.json').exists():
        complete=read_json(folder/'TRAINING_COMPLETE.json')
        if complete['signature']!=signature: raise ValueError('Completed checkpoint/config mismatch')
        descriptor,_=checkpoint_descriptor(folder,'best')
        if descriptor['sha256']!=complete['best_checkpoint_sha256']: raise ValueError('Completed best checkpoint changed')
        verify_result(folder/'validation')
        log(spec['id']+': reuse completed training')
        return complete
    verify_weight_storage(folder)
    seed_all(config['seed'],config['cpu_threads'])
    train,val=dataset_for(root,spec,'train'),dataset_for(root,spec,'validation')
    model=make_model(spec,config).to(device)
    save_json(folder/'model_structure.json',model.specification())
    optimizer=torch.optim.RMSprop(model.parameters(),lr=config['learning_rate'],alpha=config['rmsprop_alpha'],
        eps=config['rmsprop_epsilon'],momentum=0,weight_decay=0,centered=False)
    amp=bool(config['amp'] and device.type=='cuda')
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    generator=torch.Generator().manual_seed(config['seed'])
    history=[]; first=1; best=-1.; best_epoch=0; elapsed=0.
    max_epochs=config.get('cls_epochs',config['epochs']) if spec.get('cls',False) else config['epochs']
    patience=config.get('early_stopping_patience',10)
    early_stopping=config.get('cls_early_stopping',True) if spec.get('cls',False) else config.get('early_stopping',True)
    log(f"{spec['id']}: max_epochs={max_epochs}, early_stopping={early_stopping}, patience={patience}, monitor=validation_macro_f1")
    if (folder/'last_checkpoint.json').exists():
        descriptor,path=checkpoint_descriptor(folder,'last')
        state=torch.load(path,map_location='cpu',weights_only=False)
        if state['signature']!=signature: raise ValueError('Resume checkpoint identity mismatch')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scaler.load_state_dict(state['scaler'])
        for group in optimizer.state.values():
            for name,value in group.items():
                if isinstance(value,torch.Tensor): group[name]=value.to(device)
        first=state['epoch']+1; best=state['best']; best_epoch=state['best_epoch']; history=state['history']; elapsed=state['elapsed']
        generator.set_state(state['loader_rng']); torch.set_rng_state(state['torch_rng'])
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        if device.type=='cuda' and state['cuda_rng'] is not None: torch.cuda.set_rng_state_all(state['cuda_rng'])
        if best_epoch==state['epoch']: save_json(folder/'best_checkpoint.json',descriptor)  # Repair interrupted pointer commit.
        log(f"{spec['id']}: resume epoch {first}, micro-batch={micro}, effective batch={config['batch_size']}")
    for epoch in range(first,max_epochs+1):
        # Reconstruct stopping state from the last committed epoch, including resume.
        if early_stopping and history and history[-1]['epoch']-best_epoch>=patience:
            log(f"{spec['id']}: early stopping after {history[-1]['epoch']} epochs (no improvement for {patience})")
            break
        start=time.perf_counter(); model.train(); loss_sum=0.; token_sum=0
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
        training_loader=loader(train,config['batch_size'],shuffle=True,generator=generator)
        last_progress=start
        for batch_index,batch in enumerate(training_loader,1):
            if batch_index==1 or time.perf_counter()-last_progress>=15:
                log(f"{spec['id']} epoch {epoch} batch {batch_index}/{len(training_loader)} micro={micro}"); last_progress=time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            total=int(batch['valid'].sum())
            for offset in range(0,len(batch['waves']),micro):
                chunk={name:value[offset:offset+micro].to(device) for name,value in batch.items() if name!='indices'}
                valid_count=int(chunk['valid'].sum())
                with torch.autocast(device_type=device.type,enabled=amp):
                    logits=model(chunk['waves'],chunk['rr'],chunk['valid'])
                # Existing focal formula in float32 even under AMP.
                loss=focal_loss(logits.float(),chunk['labels'],chunk['valid'],config['focal_alpha'],config['focal_gamma'])
                if not torch.isfinite(loss): raise ValueError('Nonfinite focal loss')
                scaler.scale(loss*(valid_count/total)).backward()
                loss_sum+=float(loss.detach())*valid_count; token_sum+=valid_count
            scaler.step(optimizer); scaler.update()
        validation,_,_=predict(model,val,device,config,micro)
        epoch_seconds=time.perf_counter()-start; elapsed+=epoch_seconds
        improved=validation['macro_f1']>best
        if improved: best=validation['macro_f1']; best_epoch=epoch
        row=dict(epoch=epoch,train_loss=loss_sum/token_sum,validation_loss=validation['loss'],validation_macro_f1=validation['macro_f1'],
            epoch_seconds=epoch_seconds,training_seconds=elapsed,micro_batch_size=micro,effective_batch_size=config['batch_size'],amp=amp,
            gpu_peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0.,
            gpu_peak_reserved_MiB=torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else 0.)
        row.update({'validation_'+c+'_f1':validation['per_class'][c]['f1'] for c in CLASSES}); history.append(row)
        payload=dict(signature=signature,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
            best=best,best_epoch=best_epoch,history=history,elapsed=elapsed,micro_batch_size=micro,amp=amp,
            loader_rng=generator.get_state(),torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None)
        save_epoch(folder,payload,improved)
        temp=folder/'history.csv.tmp'; pd.DataFrame(history).to_csv(temp,index=False); temp.replace(folder/'history.csv')
        save_json(folder/'status.json',dict(status='RUNNING',epoch=epoch,micro_batch_size=micro))
        log(f"{spec['id']} epoch {epoch}/{max_epochs} train={row['train_loss']:.5f} val-F1={validation['macro_f1']:.5f}")
    descriptor,best_path=checkpoint_descriptor(folder,'best')
    state=torch.load(best_path,map_location='cpu',weights_only=False); model.load_state_dict(state['model'])
    result,prob,votes=predict(model,val,device,config,micro)
    save_predictions(folder/'validation',val,result,prob,votes)
    completion=dict(status='COMPLETED',signature=signature,epochs=history[-1]['epoch'],max_epochs=max_epochs,
        early_stopping=early_stopping,early_stopping_patience=patience,stop_reason='early_stopping' if early_stopping and history[-1]['epoch']-best_epoch>=patience else 'max_epochs',best_epoch=state['epoch'],
        best_checkpoint_sha256=descriptor['sha256'],validation_macro_f1=result['macro_f1'],
        validation_S_f1=result['per_class']['S']['f1'],validation_V_f1=result['per_class']['V']['f1'],
        parameter_count=sum(p.numel() for p in model.parameters()),training_seconds=elapsed,micro_batch_size=micro,
        effective_batch_size=config['batch_size'],amp=amp,unique_training_beats=len(train.meta),training_windows=len(train))
    save_json(folder/'TRAINING_COMPLETE.json',completion); save_json(folder/'status.json',completion)
    return completion


def train_run(root,spec,config,device):
    folder=Path(root)/'experiments'/spec['id']; folder.mkdir(parents=True,exist_ok=True)
    micro=config['micro_batch_size']
    if (folder/'runtime.json').exists(): micro=min(micro,read_json(folder/'runtime.json')['micro_batch_size'])
    while True:
        save_json(folder/'runtime.json',dict(micro_batch_size=micro,effective_batch_size=config['batch_size']))
        try: return _train_attempt(root,spec,config,device,micro)
        except torch.cuda.OutOfMemoryError as error:
            save_json(folder/'status.json',dict(status='OOM',error=str(error),micro_batch_size=micro))
            if not config['oom_recovery'] or micro==1: raise
            new=max(1,micro//2)
            with (folder/'oom_recovery.jsonl').open('a',encoding='utf-8') as stream:
                import json
                stream.write(json.dumps(dict(previous=micro,new=new,effective_batch=config['batch_size'],action='replay interrupted epoch from committed checkpoint'))+'\n')
            log(f"{spec['id']}: CUDA OOM; retry micro-batch {micro}->{new}, effective batch remains {config['batch_size']}")
            import gc
            error.__traceback__=None
            gc.collect(); torch.cuda.empty_cache(); micro=new


@managed_inputs
def evaluate_run(root,spec,config,device):
    folder=Path(root)/'experiments'/spec['id']; complete=read_json(folder/'TRAINING_COMPLETE.json')
    if complete['signature']!=digest(frozen_identity(root,spec,config)): raise ValueError('Evaluation identity changed')
    descriptor,path=checkpoint_descriptor(folder,'best')
    if descriptor['sha256']!=complete['best_checkpoint_sha256']: raise ValueError('Best checkpoint changed after model selection')
    target=folder/'test'
    if (target/'COMPLETE.json').exists(): return verify_result(target)
    if target.exists() and any(target.iterdir()):
        for i in range(1,10000):
            archived=folder/f'test_interrupted_{i:03d}'
            if not archived.exists(): break
        if target.resolve().parent!=folder.resolve() or archived.resolve().parent!=folder.resolve(): raise ValueError('Unsafe evaluation archive path')
        target.rename(archived)
    model=make_model(spec,config).to(device); model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
    data=dataset_for(root,spec,'test'); micro=complete['micro_batch_size']
    while True:
        try: result,prob,votes=predict(model,data,device,config,micro); break
        except torch.cuda.OutOfMemoryError:
            if not config['oom_recovery'] or micro==1: raise
            micro=max(1,micro//2); torch.cuda.empty_cache()
    result.update(inference_micro_batch_size=micro,amp=bool(config['amp'] and device.type=='cuda'),training_seconds=complete['training_seconds'])
    save_predictions(target,data,result,prob,votes)
    return result
