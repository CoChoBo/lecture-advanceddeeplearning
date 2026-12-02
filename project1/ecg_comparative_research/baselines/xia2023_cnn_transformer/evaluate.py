from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from .dataset import BeatSequenceDataset, loader
from .model import XiaCNNTransformer, focal_loss
from .utils import (CLASSES, EXPERIMENTS, metrics, save_json, read_json, sha, digest,
                   get_device, seed_all, source_code_hashes, validate_config)
from .preprocessing import preflight


def verify_cache(cache):
    cache=Path(cache)
    state=read_json(cache/'COMPLETE.json')
    if state['status']!='PASS':
        raise ValueError('Input cache not complete')
    for relative,expected in state['hashes'].items():
        if sha(cache/relative)!=expected:
            raise ValueError(f'Cached input changed: {cache/relative}')
    return sha(cache/'COMPLETE.json')


def predict_unique(model,dataset,device,batch_size=16,alpha=.25,gamma=2.):
    model.eval()
    sums=np.zeros((len(dataset.meta),3),dtype='float64')
    votes=np.zeros(len(dataset.meta),dtype='int64')
    if device.type=='cuda': torch.cuda.synchronize(device)
    start=time.perf_counter()
    with torch.inference_mode():
        for batch in loader(dataset,batch_size):
            logits=model(batch['waves'].to(device),batch['rr'].to(device),batch['valid'].to(device))
            prob=logits.softmax(-1).cpu().numpy()
            mask=batch['valid'].numpy()
            indices=batch['indices'].numpy()[mask]
            np.add.at(sums,indices,prob[mask])
            np.add.at(votes,indices,1)
    if device.type=='cuda': torch.cuda.synchronize(device)
    seconds=time.perf_counter()-start
    if not np.all(votes>0):
        raise ValueError('Some valid input beats were not evaluated')
    # Normally votes=1 (nonoverlapping eval windows). Generic mean prevents double counting.
    prob=sums/votes[:,None]
    labels=np.array(dataset.labels,copy=True)
    loss=float(focal_loss(torch.tensor(np.log(np.clip(prob,1e-12,1)),dtype=torch.float32),
                          torch.from_numpy(labels),torch.ones(len(labels),dtype=torch.bool),alpha,gamma))
    result=metrics(labels,prob.argmax(-1))
    result.update(loss=loss,inference_wall_seconds=seconds,
                  inference_seconds_per_beat=seconds/len(labels),max_prediction_votes=int(votes.max()))
    return result,prob,votes


def evaluate_baseline(key,phase1,raw,baseline,config):
    validate_config(config)
    baseline=Path(baseline)
    experiment=baseline/'experiments'/('intra_patient' if key=='A' else 'inter_patient')
    # Missing/changed Phase 1 manifests stop evaluation as well as training.
    audit,sets=preflight(phase1,raw,baseline/'reports'/'preflight.json')
    run=read_json(experiment/'config.json')
    import importlib.metadata
    versions={name:importlib.metadata.version(name) for name in ['torch','numpy','pandas','scipy','wfdb','matplotlib']}
    if run['package_versions']!=versions:
        raise ValueError('Package versions differ from the frozen training environment')
    complete=read_json(experiment/'TRAINING_COMPLETE.json')
    if run['config']!=config or run['code_hashes']!=source_code_hashes() or run['manifest_signature']!=audit['manifest_signature']:
        raise ValueError('Evaluation configuration/source/manifests differ from the frozen training run')
    if complete['config_digest']!=digest(run) or sha(experiment/'best.pt')!=complete['best_checkpoint_sha256']:
        raise ValueError('Best checkpoint changed or model selection not finalized')
    cache=baseline/'cache'/key/'test'
    cache_hash=verify_cache(cache)
    from .preprocessing import PREPROCESS_VERSION
    frame=sets[key]['test']
    expected=digest(dict(manifest_signature=audit['manifest_signature'],preprocessing=config['preprocessing'],
        version=PREPROCESS_VERSION,split='test',records=sorted(frame.record_id.unique())))
    if read_json(cache/'COMPLETE.json')['signature']!=expected:
        raise ValueError('Test preprocessing configuration differs from training configuration')
    device=get_device(config['device'],config['minimum_free_gpu_MiB'])
    seed_all(config['seed'],config['cpu_threads'])
    evaluation=experiment/'evaluation'
    identity=dict(best_checkpoint_sha256=sha(experiment/'best.pt'),test_cache_sha256=cache_hash,config_digest=digest(run))
    if (evaluation/'COMPLETE.json').exists():
        saved=read_json(evaluation/'COMPLETE.json')
        if saved['identity']!=identity:
            raise ValueError('Existing test result belongs to another checkpoint/cache')
        for relative,expected in saved['hashes'].items():
            if sha(evaluation/relative)!=expected: raise ValueError('Existing test result changed')
        print(f'{EXPERIMENTS[key]}: existing final evaluation verified')
        return read_json(evaluation/'metrics.json')
    if evaluation.exists() and any(evaluation.iterdir()):
        raise FileExistsError('Partial evaluation output preserved; use a new baseline run directory')
    evaluation.mkdir(parents=True,exist_ok=True)
    checkpoint=torch.load(experiment/'best.pt',map_location='cpu',weights_only=False)
    if checkpoint['config_digest']!=digest(run): raise ValueError('Checkpoint/run mismatch')
    model=XiaCNNTransformer(config['dropout'],config['head_dim']).to(device)
    model.load_state_dict(checkpoint['model'])
    data=BeatSequenceDataset(cache)
    result,prob,votes=predict_unique(model,data,device,config['batch_size'],config['focal_alpha'],config['focal_gamma'])
    result.update(experiment_id=EXPERIMENTS[key],best_epoch=int(checkpoint['epoch']),
        parameter_count=sum(p.numel() for p in model.parameters()),
        training_wall_seconds=complete['training_wall_seconds'],
        phase1_test_targets=read_json(cache/'summary.json')['phase1_target_beats'],
        preprocessing_excluded_test_beats=read_json(cache/'summary.json')['excluded_beats'],
        evaluation_coverage=read_json(cache/'summary.json')['coverage'])
    prediction=data.meta.copy()
    prediction['true_label']=[CLASSES[int(i)] for i in data.labels]
    prediction['predicted_label']=[CLASSES[int(i)] for i in prob.argmax(-1)]
    prediction['prediction_votes']=votes
    for i,label in enumerate(CLASSES): prediction['probability_'+label]=prob[:,i]
    if prediction.beat_id.duplicated().any(): raise ValueError('Final test beats counted twice')
    prediction.to_csv(evaluation/'beat_predictions.csv',index=False)
    per_record=[]
    for record,group in prediction.groupby('record_id',sort=True):
        idx=group.index.to_numpy()
        report=metrics(np.asarray(data.labels)[idx],prob[idx].argmax(-1))
        row=dict(record_id=record,total=report['total'],accuracy=report['accuracy'],macro_f1=report['macro_f1'])
        for label in CLASSES:
            for metric,value in report['per_class'][label].items(): row[label+'_'+metric]=value
        per_record.append(row)
    pd.DataFrame(per_record).to_csv(evaluation/'per_record_metrics.csv',index=False)
    pd.DataFrame(result['per_class']).T.to_csv(evaluation/'per_class_metrics.csv',index_label='class')
    pd.DataFrame(result['confusion_matrix'],index=CLASSES,columns=CLASSES).to_csv(evaluation/'confusion_matrix.csv',index_label='true_class')
    save_json(evaluation/'metrics.json',result)
    hashes={p.name:sha(p) for p in evaluation.iterdir() if p.is_file()}
    save_json(evaluation/'COMPLETE.json',dict(status='PASS',identity=identity,hashes=hashes))
    print(f"{EXPERIMENTS[key]} Test: accuracy={result['accuracy']:.4f}, macro-F1={result['macro_f1']:.4f}",flush=True)
    return result
