"""Chronological sessions, first-prediction feedback, chunk TBPTT, epoch resume."""
from pathlib import Path
import random
import time
import tempfile
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from .model import AdaptiveECG, UNKNOWN
from .core import CLASSES, log, sha, digest, read_json, save_json, seed_all
from .data import SplitData
from .legacy.utils import metrics
from .statistics import export_extended


def fixed_feedback(indices, first_predictions, device):
    # Caller supplies only stored predictions and oracle initialization IDs, never post-init truth.
    values = [first_predictions.get(int(i), UNKNOWN) for i in indices]
    values[-1] = UNKNOWN
    return torch.tensor([values], dtype=torch.long, device=device)


def register_first_prediction(store, index, prediction):
    if int(index) in store:
        raise ValueError('Attempt to overwrite first prediction')
    store[int(index)] = int(prediction)


def gradient_norm(module):
    return float(sum(float(p.grad.detach().square().sum()) for p in module.parameters() if p.grad is not None) ** .5)


def class_weights(data, policy, device):
    if policy == 'none':
        return None
    y = data.labels[data.meta.evaluation_eligible.to_numpy()]
    counts = np.bincount(y, minlength=3)
    if not (counts > 0).all():
        raise ValueError('Cannot compute Train-only inverse-frequency weights: class absent')
    return torch.tensor(len(y)/(3*counts), dtype=torch.float32, device=device)


def stream(model, data, config, device, optimizer=None, weights=None, max_predictions=None):
    """One pass, one prediction per eligible beat. No state survives session boundaries."""
    training = optimizer is not None
    model.train(training)
    length, chunk_length = config['window_size'], config['tbptt_steps']
    probabilities, evaluated, records = [], [], []
    total_loss, count, last_message = 0., 0, time.perf_counter()
    if device.type=='cuda': torch.cuda.synchronize(device)
    start_time = time.perf_counter()
    for session in data.sessions:
        if not session['initialized']:
            continue
        indices = session['prediction_indices']
        hidden = None
        feedback = {int(i):0 for i in session['init_indices']}  # the ONLY oracle labels in feedback
        normal_rr = torch.tensor([[session['normal_rr_mean']]], dtype=torch.float32, device=device)
        for offset in range(0, len(indices), chunk_length):
            selected = indices[offset:offset+chunk_length]
            if max_predictions is not None:
                selected = selected[:max_predictions-count]
            if not selected:
                break
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                # Recompute both prototype and overlapping window features after EVERY optimizer step.
                init = torch.tensor(data.wave(session['init_indices']), device=device)[None]
                prototype = model.prototype(init)
                first, stop = selected[0]-length+1, selected[-1]+1
                embeddings = model.cnn(torch.tensor(data.wave(range(first, stop)), device=device))
                rr = torch.tensor(data.meta.iloc[first:stop].rr_previous_seconds.to_numpy(dtype='float32'), device=device)
                losses = []
                for index in selected:
                    local = index-first
                    window_indices = list(range(index-length+1, index+1))
                    labels_in = fixed_feedback(window_indices, feedback, device)
                    logits, hidden = model.forward_features(embeddings[local-length+1:local+1][None],
                        rr[local-length+1:local+1][None, :, None], prototype, normal_rr, labels_in, hidden)
                    if not torch.isfinite(logits).all():
                        raise ValueError('Nonfinite chronological logits')
                    prob = logits.detach().softmax(-1)[0].cpu().numpy()
                    register_first_prediction(feedback, index, int(prob.argmax()))
                    # Truth used only for the supervised loss / later metric calculation.
                    target = torch.tensor([int(data.labels[index])], device=device)
                    loss = nn.functional.cross_entropy(logits, target, weight=weights, reduction='sum')
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite cross entropy')
                    losses.append(loss)
                    probabilities.append(prob); evaluated.append(index)
                    count += 1
                chunk_loss = torch.stack(losses).mean()
                total_loss += float(torch.stack(losses).detach().sum())
                if training:
                    chunk_loss.backward()
                    gru_norm = gradient_norm(model.gru) if model.use_gru else None
                    norm = float(nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'], error_if_nonfinite=True))
                    optimizer.step()
                else:
                    gru_norm, norm = None, None
            records.append(dict(session_id=session['session_id'], first_beat_id=data.meta.iloc[selected[0]].beat_id,
                last_beat_id=data.meta.iloc[selected[-1]].beat_id, beats=len(selected), loss=float(chunk_loss.detach()),
                gradient_norm_before_clip=norm, gru_gradient_norm=gru_norm, prototype_recomputed=True))
            # Preserve the recurrent value but release its old graph ONLY at a TBPTT boundary.
            hidden = hidden.detach() if hidden is not None else None
            if time.perf_counter()-last_message > 15:
                log(f'{model.name} {"train" if training else "evaluation"}: {count} chronological predictions, session {session["session_id"]}')
                last_message = time.perf_counter()
            if max_predictions is not None and count >= max_predictions:
                break
        if max_predictions is not None and count >= max_predictions:
            break
    if not count:
        raise ValueError('No eligible chronological predictions')
    if len(set(evaluated)) != count:
        raise ValueError('Duplicate original beat evaluation')
    if max_predictions is None:
        expected = data.meta.index[data.meta.evaluation_eligible].tolist()
        if evaluated != expected:
            raise ValueError('Prediction population/order differs from shared eligible IDs')
    probability = np.asarray(probabilities)
    if device.type=='cuda': torch.cuda.synchronize(device)
    y = data.labels[evaluated]
    result = metrics(y, probability.argmax(1))
    result.update(loss=total_loss/count, inference_seconds=time.perf_counter()-start_time,
                  total=count, max_votes=1, oracle_initialization=True)
    return result, probability, evaluated, records


def probe_storage(folder):
    weights = Path(folder)/'model_weights'
    weights.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='probe_', dir=weights) as directory:
        path = Path(directory)/'weight.pt.tmp'
        torch.save({'x':torch.tensor([42])}, path)
        final = path.with_suffix(''); path.replace(final)
        if torch.load(final, weights_only=True)['x'].item() != 42:
            raise ValueError('Storage read-back failed')


def save_checkpoint(folder, payload, improved):
    target = Path(folder)/'model_weights'/f'epoch_{payload["epoch"]:04d}.pt'
    temporary = target.with_suffix('.pt.tmp')
    torch.save(payload, temporary); temporary.replace(target)
    descriptor = dict(file=target.relative_to(folder).as_posix(), sha256=sha(target), epoch=payload['epoch'])
    previous = read_json(Path(folder)/'last_checkpoint.json') if (Path(folder)/'last_checkpoint.json').exists() else None
    save_json(Path(folder)/'last_checkpoint.json', descriptor)
    if improved:
        save_json(Path(folder)/'best_checkpoint.json', descriptor)
    keep = {descriptor['file'], read_json(Path(folder)/'best_checkpoint.json')['file']}
    if previous:
        keep.add(previous['file'])
    for path in target.parent.glob('epoch_*.pt'):
        if path.relative_to(folder).as_posix() not in keep:
            path.unlink()  # only generations owned by this unique run; best/last/previous are retained


def load_checkpoint(folder, kind, device='cpu'):
    folder = Path(folder).resolve()
    descriptor = read_json(folder/(kind+'_checkpoint.json'))
    path = (folder/descriptor['file']).resolve()
    if folder not in path.parents or sha(path) != descriptor['sha256']:
        raise ValueError('Checkpoint path/hash mismatch')
    return torch.load(path, map_location=device, weights_only=False)


def export_predictions(folder, data, result, probability, indices):
    folder = Path(folder)
    if (folder/'COMPLETE.json').exists():
        raise FileExistsError('Completed evaluation preserved: '+str(folder))
    folder.mkdir(parents=True, exist_ok=True)
    meta = data.meta.iloc[indices].copy().reset_index(drop=True)
    view = SimpleNamespace(meta=meta, labels=data.labels[indices])
    export_extended(folder, view, probability, result)
    meta['true_label'] = meta.aami_class
    meta['predicted_label'] = [CLASSES[i] for i in probability.argmax(1)]
    meta['prediction_votes'] = 1
    for i, c in enumerate(CLASSES):
        meta['probability_'+c] = probability[:, i]
    meta.to_csv(folder/'beat_predictions.csv', index=False)
    pd.DataFrame(result['confusion_matrix'], index=CLASSES, columns=CLASSES).to_csv(folder/'confusion_matrix.csv', index_label='true_class')
    pd.DataFrame(result['per_class']).T.to_csv(folder/'per_class_metrics.csv', index_label='class')
    save_json(folder/'metrics.json', result)
    save_json(folder/'COMPLETE.json', dict(status='PASS', hashes={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='COMPLETE.json'}))


def verify_evaluation(folder):
    complete = read_json(Path(folder)/'COMPLETE.json')
    if complete['status'] != 'PASS':
        raise ValueError('Evaluation incomplete')
    for name, value in complete['hashes'].items():
        if sha(Path(folder)/name) != value:
            raise ValueError('Evaluation artifact changed: '+str(Path(folder)/name))
    return read_json(Path(folder)/'metrics.json')


def train(root, name, key, config, device):
    root = Path(root)
    folder = root/'experiments'/f'{name}_{key}'
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(model=name, dataset=key, config=config, run_identity=read_json(root/'RUN.json')['identity'],
        inputs={split:sha(root/'inputs'/key/split/'COMPLETE.json') for split in ['train','validation','test']})
    signature = digest(identity)
    if (folder/'config.json').exists() and read_json(folder/'config.json') != identity:
        raise ValueError('Experiment scientific identity mismatch')
    save_json(folder/'config.json', identity)
    if (folder/'TRAINING_COMPLETE.json').exists():
        complete = read_json(folder/'TRAINING_COMPLETE.json')
        if complete['signature'] != signature:
            raise ValueError('Completed experiment identity mismatch')
        load_checkpoint(folder, 'best')
        log(f'{name}_{key}: completed training reused')
        return complete
    probe_storage(folder)
    seed_all(config['seed'], config['cpu_threads'])
    model = AdaptiveECG(name, config).to(device)
    save_json(folder/'model_structure.json', model.specification())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    history, first, best, best_epoch, elapsed = [], 1, -1., 0, 0.
    if (folder/'last_checkpoint.json').exists():
        state = load_checkpoint(folder, 'last')
        if state['signature'] != signature:
            raise ValueError('Resume checkpoint signature mismatch')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        for values in optimizer.state.values():
            for k,v in values.items():
                if isinstance(v,torch.Tensor):
                    values[k]=v.to(device)
        first, best, best_epoch = state['epoch']+1, state['best'], state['best_epoch']
        history, elapsed = state['history'], state['elapsed']
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng']); torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda' and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        if best_epoch == state['epoch']:
            save_json(folder/'best_checkpoint.json', read_json(folder/'last_checkpoint.json'))
        log(f'{name}_{key}: resume epoch {first}; session states reset and interrupted epoch replayed')
    with SplitData(root/'inputs'/key/'train') as training, SplitData(root/'inputs'/key/'validation') as validation:
        weights = class_weights(training, config['class_weights'], device)
        save_json(folder/'loss_policy.json', dict(loss='cross_entropy', train_only_class_weights=None if weights is None else weights.cpu().tolist(),
            reduction='sum(weight_i * CE_i) / number_of_predictions in each TBPTT chunk'))
        for epoch in range(first, config['max_epochs']+1):
            if history and history[-1]['epoch']-best_epoch >= config['early_stopping_patience']:
                break
            start = time.perf_counter()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            train_metrics, _, _, chunks = stream(model, training, config, device, optimizer, weights)
            validation_metrics, _, _, _ = stream(model, validation, config, device, weights=weights)
            elapsed += time.perf_counter()-start
            improved = validation_metrics['macro_f1'] > best
            if improved:
                best, best_epoch = validation_metrics['macro_f1'], epoch
            row = dict(epoch=epoch, train_loss=train_metrics['loss'], validation_loss=validation_metrics['loss'],
                validation_macro_f1=validation_metrics['macro_f1'], training_seconds=elapsed,
                gpu_peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0,
                gru_gradient_norm_mean=float(np.mean([x['gru_gradient_norm'] for x in chunks if x['gru_gradient_norm'] is not None])) if model.use_gru else None)
            row.update({'validation_'+c+'_f1':validation_metrics['per_class'][c]['f1'] for c in CLASSES})
            history.append(row)
            chunk_path=folder/f'tbptt_epoch_{epoch:04d}.csv'
            pd.DataFrame(chunks).to_csv(chunk_path,index=False)
            payload=dict(signature=signature, epoch=epoch, best=best, best_epoch=best_epoch, history=history, elapsed=elapsed,
                model=model.state_dict(), optimizer=optimizer.state_dict(), python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None)
            save_checkpoint(folder,payload,improved)
            temp=folder/'training_history.csv.tmp'; pd.DataFrame(history).to_csv(temp,index=False); temp.replace(folder/'training_history.csv')
            save_json(folder/'status.json',dict(status='RUNNING',epoch=epoch,best_epoch=best_epoch))
            log(f'{name}_{key} epoch {epoch}/{config["max_epochs"]}: train={row["train_loss"]:.5f} val-F1={best if improved else validation_metrics["macro_f1"]:.5f} GRU-grad={row["gru_gradient_norm_mean"]}')
    complete=dict(status='PASS',signature=signature,epochs=history[-1]['epoch'],best_epoch=best_epoch,
                  validation_macro_f1=best,training_seconds=elapsed,parameter_count=model.specification()['parameter_count'],
                  stop_reason='early_stopping' if history[-1]['epoch']-best_epoch>=config['early_stopping_patience'] else 'max_epochs')
    save_json(folder/'TRAINING_COMPLETE.json',complete)
    save_json(folder/'status.json',dict(complete,status='COMPLETED'))
    return complete


def evaluate(root, name, key, config, device, split='test'):
    folder=Path(root)/'experiments'/f'{name}_{key}'
    if not (folder/'TRAINING_COMPLETE.json').exists():
        raise ValueError('Training must be finalized before evaluation')
    saved=read_json(folder/'config.json')
    if saved['config']!=config or saved['model']!=name or saved['dataset']!=key:
        raise ValueError('Evaluation configuration differs from training')
    for s,expected in saved['inputs'].items():
        if sha(Path(root)/'inputs'/key/s/'COMPLETE.json')!=expected:
            raise ValueError('Evaluation inputs differ from training identity')
    output=folder/split
    if (output/'COMPLETE.json').exists():
        return verify_evaluation(output)
    if output.exists() and any(output.iterdir()):
        for i in range(1,10000):
            preserved=output.with_name(output.name+f'_interrupted_{i:03d}')
            if not preserved.exists():
                output.rename(preserved); break
    model=AdaptiveECG(name,config).to(device)
    state=load_checkpoint(folder,'best')
    expected=read_json(folder/'TRAINING_COMPLETE.json')['signature']
    if state['signature']!=expected:
        raise ValueError('Best model identity mismatch')
    model.load_state_dict(state['model'])
    with SplitData(Path(root)/'inputs'/key/split) as data:
        result,prob,indices,_=stream(model,data,config,device)
        result.update(best_epoch=state['epoch'],parameter_count=model.specification()['parameter_count'],
            training_seconds=read_json(folder/'TRAINING_COMPLETE.json')['training_seconds'],
            coverage=read_json(data.folder/'coverage.json'),input_policy=config['input_policy'],
            training_signature=expected,checkpoint_sha256=read_json(folder/'best_checkpoint.json')['sha256'])
        export_predictions(output,data,result,prob,indices)
    return result
