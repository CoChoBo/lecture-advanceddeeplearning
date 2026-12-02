"""Existing versioned weight storage and integrity checks, unchanged."""
from pathlib import Path
import tempfile
import torch
from .core import sha,read_json,save_json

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
            path.unlink()

def load_checkpoint(folder, kind, device='cpu'):
    folder = Path(folder).resolve()
    descriptor = read_json(folder/(kind+'_checkpoint.json'))
    path = (folder/descriptor['file']).resolve()
    if folder not in path.parents or sha(path) != descriptor['sha256']:
        raise ValueError('Checkpoint path/hash mismatch')
    return torch.load(path, map_location=device, weights_only=False)

def verify_evaluation(folder):
    complete = read_json(Path(folder)/'COMPLETE.json')
    if complete['status'] != 'PASS':
        raise ValueError('Evaluation incomplete')
    for name, value in complete['hashes'].items():
        if sha(Path(folder)/name) != value:
            raise ValueError('Evaluation artifact changed: '+str(Path(folder)/name))
    return read_json(Path(folder)/'metrics.json')
