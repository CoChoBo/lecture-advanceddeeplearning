import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
from pathlib import Path
import numpy as np

CLASSES = ['N', 'S', 'V']
DATASETS = {'A': 'A_intra_patient', 'B': 'B_inter_patient'}
EXPERIMENTS = {'A': 'XIA2023_INTRA_BASELINE', 'B': 'XIA2023_INTER_BASELINE'}
DS1 = set('101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230'.split())
DS2 = set('100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234'.split())


def validate_config(config):
    fixed={'sequence_length':15,'training_stride':3,'evaluation_stride':15,'head_dim':37}
    for name,value in fixed.items():
        if config[name]!=value:
            raise ValueError(f'This baseline fixes {name}={value}; configuration was not silently ignored')
    prep=config['preprocessing']
    for name,value in {'version':'tangent_tend_v1','beat_length':280,'rr_unit':'seconds',
                       'amplitude_normalization':'none_raw_mV','interpolation':'linear_endpoint_inclusive'}.items():
        if prep[name]!=value: raise ValueError(f'Unsupported preprocessing setting {name}')
    if config['epochs']<1 or config['batch_size']<1 or not 0<=config['dropout']<1:
        raise ValueError('Invalid epochs/batch/dropout')
    if config['cpu_threads'] not in {1,2}:
        raise ValueError('Use one or two CPU threads for the shared server')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def source_code_hashes():
    root = Path(__file__).resolve().parent
    return {p.name: sha(p) for p in sorted(root.glob('*.py')) if p.name not in {'test_baseline.py'}}


def seed_all(seed, threads=2):
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def resources():
    import torch
    versions={name:importlib.metadata.version(name) for name in ['torch','numpy','pandas','scipy','wfdb','matplotlib']}
    state = {'python': sys.version, 'package_versions':versions, 'torch': torch.__version__, 'cpu_count': os.cpu_count(),
             'cuda_available': torch.cuda.is_available(), 'gpus': []}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                free, total = torch.cuda.mem_get_info()
            state['gpus'].append({'index': i, 'name': torch.cuda.get_device_name(i),
                                  'free_MiB': free/2**20, 'total_MiB': total/2**20})
    try:
        state['nvidia_smi'] = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        state['nvidia_smi'] = 'Unavailable'
    return state


def get_device(name='cuda', min_free_mib=1024):
    import torch
    device = torch.device(name)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Install the server-compatible CUDA PyTorch build; GPU training was not started.')
        with torch.cuda.device(device):
            free, _ = torch.cuda.mem_get_info()
        if free/2**20 < min_free_mib:
            raise RuntimeError(f'GPU free memory below {min_free_mib} MiB; existing processes will not be stopped.')
    return device


def metrics(y, pred):
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    if len(y) == 0:
        raise ValueError('No evaluated beats')
    cm = np.bincount(y*3+pred, minlength=9).reshape(3, 3)
    per_class = {}
    for i, label in enumerate(CLASSES):
        tp = int(cm[i, i]); fn = int(cm[i].sum()-tp); fp = int(cm[:, i].sum()-tp)
        tn = int(cm.sum()-tp-fn-fp)
        precision = tp/(tp+fp) if tp+fp else 0.
        recall = tp/(tp+fn) if tp+fn else 0.
        f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
        per_class[label] = dict(precision=precision, recall=recall, f1=f1, support=tp+fn,
            specificity=tn/(tn+fp) if tn+fp else None, one_vs_rest_accuracy=(tp+tn)/len(y))
    macro = lambda key: float(np.mean([per_class[c][key] for c in CLASSES]))
    return dict(accuracy=float(np.trace(cm)/cm.sum()), macro_precision=macro('precision'),
        macro_recall=macro('recall'), macro_f1=macro('f1'),
        weighted_f1=float(sum(per_class[c]['f1']*per_class[c]['support'] for c in CLASSES)/len(y)),
        mean_one_vs_rest_accuracy=macro('one_vs_rest_accuracy'), per_class=per_class,
        confusion_matrix=cm.tolist(), total=len(y))
