"""Batched R0/R1/R2 learning, five-epoch pilot, approval-gated continuation to epoch30."""
from pathlib import Path
import hashlib
import random
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from .core import CLASSES,sha,digest,read_json,save_json,log,seed_all
from .model import NormalReferenceClassifier,MODELS
from .data import ReferenceDataset
from .statistics import extended_metrics,export_extended
from .legacy.utils import metrics
from .storage import probe_storage,save_checkpoint,load_checkpoint,verify_evaluation


def weights_from_train(data,config,device):
    counts=np.bincount(data.labels[data.targets],minlength=3)
    if not (counts>0).all(): raise ValueError('A target class is absent from eligible Train; inspect coverage')
    return None if config['class_weights']=='none' else torch.tensor(len(data)/(3*counts),dtype=torch.float32,device=device)


def common_initial_hash(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        if name.startswith(('cnn.','classifier.')):
            h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def component_hashes(model):
    result={}
    for component,prefix in [('CNN','cnn.'),('MLP_output','classifier.2.'),('MLP_all','classifier.')]:
        h=hashlib.sha256()
        for name,value in model.state_dict().items():
            if name.startswith(prefix): h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
        result[component]=h.hexdigest()
    return result


def synchronize(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


def epoch_train(model,data,optimizer,weights,config,device,generator):
    model.train(); numerator=0.; denominator=0.; seen=[]; batch_rows=[]; last=time.perf_counter()
    synchronize(device); start=time.perf_counter()
    loader=data.loader(config['batch_size'],True,generator,include_reference=model.name in MODELS)
    for number,batch in enumerate(loader,1):
        if number==1 or time.perf_counter()-last>=15:
            log(f'{model.name} Train batch {number}/{len(loader)} (batch={len(batch["labels"])})'); last=time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        normal=batch['reference'].to(device) if 'reference' in batch else None
        logits=model(batch['current'].to(device),normal,batch['reference_map'].to(device),batch['rr'].to(device))
        target=batch['labels'].to(device)
        losses=nn.functional.cross_entropy(logits.float(),target,weight=weights,reduction='none')
        normalizer=torch.tensor(float(len(target)),device=device) if weights is None else weights[target].sum()
        loss=losses.sum()/normalizer
        if not torch.isfinite(loss): raise ValueError('Nonfinite weighted CE')
        loss.backward()
        attention_grad=None
        if model.name=='NO_ATTENTION':
            attention_grad=float(sum(float(p.grad.square().sum()) for p in model.attention.parameters() if p.grad is not None)**.5)
        norm=float(nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip_norm'],error_if_nonfinite=True))
        optimizer.step()
        numerator+=float(losses.detach().sum()); denominator+=float(normalizer)
        seen.extend(batch['indices'].tolist())
        batch_rows.append(dict(batch=number,beats=len(target),unique_normal_sets=len(batch['reference']) if 'reference' in batch else 0,gradient_norm=norm,attention_gradient_norm=attention_grad))
    if sorted(seen)!=data.targets.tolist() or len(set(seen))!=len(data): raise ValueError('Training dropped or oversampled original targets')
    synchronize(device)
    return dict(loss=numerator/denominator,seconds=time.perf_counter()-start,batches=len(batch_rows),batch_log=batch_rows)


@torch.no_grad()
def predict(model,data,config,device,weights=None,attention_analysis=False):
    model.eval(); synchronize(device); start=time.perf_counter()
    cache=None
    if model.name in MODELS:
        cache=torch.empty(len(data.references),5,128,device=device)
        for offset in range(0,len(cache),config['normal_cache_batch_size']):
            groups=np.arange(offset,min(offset+config['normal_cache_batch_size'],len(cache)))
            cache[offset:offset+len(groups)]=model.encode_references(torch.from_numpy(data.normal_waves(groups)).to(device))
    probabilities=[]; indices=[]; analysis=[]; numerator=0.; denominator=0.; last=time.perf_counter()
    loader=data.loader(config['evaluation_batch_size'],include_reference=False)
    for number,batch in enumerate(loader,1):
        if number==1 or time.perf_counter()-last>=15:
            log(f'{model.name} evaluation batch {number}/{len(loader)}'); last=time.perf_counter()
        current=model.cnn(batch['current'][:,0].to(device))
        normal=cache[batch['groups'].to(device)] if cache is not None else None
        trace={} if attention_analysis else None
        logits=model.classify_embeddings(current,normal,batch['rr'].to(device),trace)
        target=batch['labels'].to(device)
        losses=nn.functional.cross_entropy(logits.float(),target,weight=weights,reduction='none')
        numerator+=float(losses.sum()); denominator+=float(len(target) if weights is None else weights[target].sum())
        p=logits.softmax(-1).cpu().numpy()
        if not np.isfinite(p).all(): raise ValueError('Nonfinite probabilities')
        probabilities.append(p); indices.extend(batch['indices'].tolist())
        if attention_analysis:
            a=trace['attention_weights']
            entropy=-(a*a.clamp_min(1e-12).log()).sum(1)
            dist=(trace['current_embedding']-trace['reference']).norm(dim=1)
            mean_dist=(trace['current_embedding']-trace['mean_reference']).norm(dim=1)
            for j,index in enumerate(batch['indices'].tolist()):
                row=dict(beat_id=data.meta.iloc[index].beat_id,aami_class=data.meta.iloc[index].aami_class,
                    prediction=CLASSES[int(p[j].argmax())],entropy=float(entropy[j]),normalized_entropy=float(entropy[j]/np.log(5)),
                    distance_to_attended_reference=float(dist[j]),distance_to_mean_reference=float(mean_dist[j]))
                row.update({'weight_'+str(k+1):float(a[j,k]) for k in range(5)})
                if trace['head_weights'] is not None:
                    row.update({f'head_{h+1}_normal_{k+1}':float(trace['head_weights'][j,h,k]) for h in range(4) for k in range(5)})
                refs=data.references[int(batch['groups'][j])]
                row.update({'normal_beat_'+str(k+1):data.meta.iloc[int(refs[k])].beat_id for k in range(5)})
                analysis.append(row)
    if indices!=data.targets.tolist() or len(set(indices))!=len(data): raise ValueError('Evaluation population/order/duplicate mismatch')
    probability=np.concatenate(probabilities); y=data.labels[indices]
    result=metrics(y,probability.argmax(1))
    synchronize(device)
    result.update(loss=numerator/denominator,inference_seconds=time.perf_counter()-start,
        prediction_counts={c:int((probability.argmax(1)==i).sum()) for i,c in enumerate(CLASSES)},
        true_counts={c:int((y==i).sum()) for i,c in enumerate(CLASSES)},normal_embedding_cache='this evaluation pass only, weights fixed')
    return result,probability,indices,analysis


def pilot_diagnostics(history):
    severe=[]; warnings=[]
    if len(history)>=2:
        tail=history[-2:]
        if all(max(r['validation_prediction_counts'].values())/sum(r['validation_prediction_counts'].values())>=.995 for r in tail):
            severe.append('Validation predictions collapsed to one class for the last two pilot epochs')
    if history and history[-1]['validation_S_f1']==0: warnings.append('Last pilot Validation S F1 is zero')
    return dict(status='REVIEW_REQUIRED' if severe else 'PASS',severe=severe,warnings=warnings,
                interpretation='Diagnostic only; a five-epoch pilot does not establish model superiority')


def experiment_identity(root,name,config):
    root=Path(root)
    return dict(model=name,config=config,run=read_json(root/'RUN.json')['identity'],
                inputs={s:sha(root/'inputs'/'B'/s/'COMPLETE.json') for s in ['train','validation','test']})


def train_until(root,name,config,device,phase):
    root=Path(root); folder=root/'experiments'/name; folder.mkdir(parents=True,exist_ok=True)
    identity=experiment_identity(root,name,config); signature=digest(identity)
    if (folder/'config.json').exists() and read_json(folder/'config.json')!=identity: raise ValueError('Experiment mismatch; preserve old run')
    save_json(folder/'config.json',identity)
    marker=folder/('PILOT_COMPLETE.json' if phase=='pilot' else 'TRAINING_COMPLETE.json')
    if marker.exists():
        result=read_json(marker)
        if result['signature']!=signature: raise ValueError('Completion identity mismatch')
        load_checkpoint(folder,'best'); log(name+' '+phase+': completed result preserved/reused'); return result
    probe_storage(folder); seed_all(config['seed'],config['cpu_threads'])
    model=NormalReferenceClassifier(name,config).to(device)
    initial_hash=common_initial_hash(model)
    save_json(folder/'model_structure.json',dict(model.specification(),common_initial_weights_sha256=initial_hash,component_initial_hashes=component_hashes(model)))
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    generator=torch.Generator().manual_seed(config['seed'])
    history=[]; first=1; best=-1.; best_epoch=0; elapsed=0.
    if (folder/'last_checkpoint.json').exists():
        state=load_checkpoint(folder,'last')
        if state['signature']!=signature: raise ValueError('Resume signature mismatch')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        first=state['epoch']+1; best=state['best']; best_epoch=state['best_epoch']; history=state['history']; elapsed=state['elapsed']
        generator.set_state(state['loader_rng']); torch.set_rng_state(state['torch_rng'])
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        if device.type=='cuda' and state['cuda_rng'] is not None: torch.cuda.set_rng_state_all(state['cuda_rng'])
        if best_epoch==state['epoch']: save_json(folder/'best_checkpoint.json',read_json(folder/'last_checkpoint.json'))
    limit=config['pilot_epochs'] if phase=='pilot' else config['max_epochs']
    with ReferenceDataset(root/'inputs'/'B'/'train') as training,ReferenceDataset(root/'inputs'/'B'/'validation') as validation:
        training.rr_variant=name; validation.rr_variant=name
        weights=weights_from_train(training,config,device)
        save_json(folder/'loss_policy.json',dict(train_only_class_weights=None if weights is None else weights.cpu().tolist(),
            reduction='sum(weight_i*CE_i)/sum(weight_i) per batch; original-beat unweighted evaluation metrics'))
        for epoch in range(first,limit+1):
            if phase=='main' and history and history[-1]['epoch']-best_epoch>=config['early_stopping_patience']: break
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
            start=time.perf_counter()
            t=epoch_train(model,training,optimizer,weights,config,device,generator)
            v,_,_,_=predict(model,validation,config,device,weights)
            seconds=time.perf_counter()-start; elapsed+=seconds
            improved=v['macro_f1']>best
            if improved: best=v['macro_f1']; best_epoch=epoch
            row=dict(epoch=epoch,phase=phase,train_loss=t['loss'],validation_loss=v['loss'],validation_macro_f1=v['macro_f1'],
                validation_prediction_counts=v['prediction_counts'],epoch_seconds=seconds,train_seconds=t['seconds'],
                validation_seconds=v['inference_seconds'],training_seconds=elapsed,
                gpu_peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0.,
                gpu_peak_reserved_MiB=torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else 0.)
            row.update({'validation_'+c+'_f1':v['per_class'][c]['f1'] for c in CLASSES})
            history.append(row)
            payload=dict(signature=signature,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),best=best,best_epoch=best_epoch,
                history=history,elapsed=elapsed,loader_rng=generator.get_state(),torch_rng=torch.get_rng_state(),
                python_rng=random.getstate(),numpy_rng=np.random.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None)
            save_checkpoint(folder,payload,improved)
            pd.DataFrame(t['batch_log']).to_csv(folder/f'batch_log_epoch_{epoch:03d}.csv',index=False)
            flat=[dict(r,validation_prediction_counts=str(r['validation_prediction_counts'])) for r in history]
            temp=folder/'train_history.csv.tmp'; pd.DataFrame(flat).to_csv(temp,index=False); temp.replace(folder/'train_history.csv')
            save_json(folder/'history.json',history)
            save_json(folder/'status.json',dict(status='RUNNING',phase=phase,epoch=epoch,best_epoch=best_epoch))
            log(f'{name} {phase} epoch {epoch}/{limit}: loss={t["loss"]:.5f} val-F1={v["macro_f1"]:.4f} predictions={v["prediction_counts"]} time={seconds:.1f}s')
    result=dict(status='PASS',signature=signature,epochs=history[-1]['epoch'],best_epoch=best_epoch,best_validation_macro_f1=best,
        parameter_count=model.specification()['parameter_count'],training_seconds=elapsed,phase=phase,
        common_initial_weights_sha256=initial_hash,diagnostics=pilot_diagnostics(history) if phase=='pilot' else None)
    save_json(marker,result); save_json(folder/'status.json',dict(result,status='PILOT_COMPLETE' if phase=='pilot' else 'TRAINING_COMPLETE'))
    return result


def evaluate(root,name,config,device,split):
    root=Path(root); folder=root/'experiments'/name
    if not (folder/'TRAINING_COMPLETE.json').exists(): raise ValueError('Final Test/evaluation requires finalized main training')
    identity=experiment_identity(root,name,config); signature=digest(identity)
    if read_json(folder/'config.json')!=identity or read_json(folder/'TRAINING_COMPLETE.json')['signature']!=signature:
        raise ValueError('Evaluation identity mismatch')
    out=folder/split
    if (out/'COMPLETE.json').exists(): return verify_evaluation(out)
    if out.exists() and any(out.iterdir()):
        for number in range(1,10000):
            backup=out.with_name(out.name+f'_interrupted_{number:03d}')
            if not backup.exists(): out.rename(backup); break
    out.mkdir(parents=True,exist_ok=True)
    model=NormalReferenceClassifier(name,config).to(device)
    state=load_checkpoint(folder,'best')
    if state['signature']!=signature: raise ValueError('Best checkpoint mismatch')
    model.load_state_dict(state['model'])
    with ReferenceDataset(root/'inputs'/'B'/'train') as training,ReferenceDataset(root/'inputs'/'B'/split) as data:
        training.rr_variant=name; data.rr_variant=name
        weights=weights_from_train(training,config,device)
        result,probability,indices,analysis=predict(model,data,config,device,weights,attention_analysis=name=='NO_ATTENTION')
        meta=data.meta.iloc[indices].copy().reset_index(drop=True)
        export_extended(out,SimpleNamespace(meta=meta,labels=data.labels[indices]),probability,result)
        meta['true_label']=meta.aami_class; meta['predicted_label']=[CLASSES[i] for i in probability.argmax(1)]; meta['prediction_votes']=1
        for i,c in enumerate(CLASSES): meta['probability_'+c]=probability[:,i]
        meta.to_csv(out/'beat_predictions.csv',index=False)
        meta[['beat_id','true_label','predicted_label','rr_ratio_prev','rr_ratio_normal','rr_ratio_prev_raw','rr_ratio_normal_raw']].to_csv(out/'relative_rr_analysis.csv',index=False)
        pd.DataFrame(result['per_class']).T.to_csv(out/'classification_report.csv',index_label='class')
        pd.DataFrame(result['confusion_matrix'],index=CLASSES,columns=CLASSES).to_csv(out/'confusion_matrix.csv',index_label='true_class')
        result.update(model=name,dataset='B',training_signature=signature,best_epoch=state['epoch'],
            parameter_count=model.specification()['parameter_count'],coverage=read_json(data.folder/'coverage.json'))
        save_json(out/'metrics.json',result)
        if analysis:
            a=pd.DataFrame(analysis); a.to_csv(out/'attention_analysis.csv',index=False)
            a.groupby('aami_class')[['weight_'+str(i+1) for i in range(5)]+['entropy','normalized_entropy','distance_to_attended_reference','distance_to_mean_reference']].agg(['mean','std','count']).to_csv(out/'attention_class_summary.csv')
        save_json(out/'COMPLETE.json',dict(status='PASS',hashes={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='COMPLETE.json'}))
    return result
