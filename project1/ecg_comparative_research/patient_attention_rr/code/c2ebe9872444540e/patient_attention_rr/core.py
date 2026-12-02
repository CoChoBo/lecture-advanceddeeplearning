import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
from contextlib import contextmanager
import numpy as np
import torch

CLASSES=['N','S','V']
_LOG_PATH=None


def set_log_path(path):
    global _LOG_PATH
    _LOG_PATH=Path(path)
    _LOG_PATH.parent.mkdir(parents=True,exist_ok=True)
    with _LOG_PATH.open('a',encoding='utf-8') as stream:
        stream.write('--- new command invocation ---\n')


def log(message):
    from datetime import datetime
    line=datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S')+' | '+str(message)
    print(line,flush=True)
    if _LOG_PATH is not None:
        with _LOG_PATH.open('a',encoding='utf-8') as stream:
            stream.write(line+'\n')


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def seed_all(seed,threads=2):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.set_num_threads(threads)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)


def versions():
    return {p:importlib.metadata.version(p) for p in ['torch','numpy','pandas','scipy','wfdb','matplotlib']}


def resolve_device(config):
    choice=config['device']
    if choice=='auto': choice='cuda' if torch.cuda.is_available() else 'cpu'
    device=torch.device(choice)
    state=dict(device=str(device),cuda_available=torch.cuda.is_available(),packages=versions(),python=sys.version)
    if device.type=='cuda':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable')
        try:
            result=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],
                                  capture_output=True,text=True,timeout=10)
            state['other_gpu_processes']=result.stdout.strip()
            if result.returncode!=0 and not config['allow_busy_gpu']: raise RuntimeError('GPU process inventory unavailable; refusing unverified concurrent GPU use')
            pids=[int(line.split(',')[0].strip()) for line in result.stdout.splitlines() if line.split(',')[0].strip().isdigit()]
            if not config['allow_busy_gpu'] and any(pid!=os.getpid() for pid in pids):
                raise RuntimeError('Another GPU job is active. Wait for it to finish, or explicitly set allow_busy_gpu=true. No process was stopped.')
        except (OSError,subprocess.TimeoutExpired) as error:
            if not config['allow_busy_gpu']: raise RuntimeError('Cannot inspect GPU jobs; existing W1 will not be disturbed') from error
            state['other_gpu_processes']='nvidia-smi unavailable'
        # Only create/query our CUDA context after the nonintrusive external process gate passes.
        with torch.cuda.device(device): free,total=torch.cuda.mem_get_info()
        state.update(gpu=torch.cuda.get_device_name(device),free_MiB=free/2**20,total_MiB=total/2**20)
        if free/2**20<config['minimum_free_gpu_MiB']: raise RuntimeError('Insufficient free GPU memory; other jobs will not be stopped')
    else:
        log('CPU selected. Timing here is not a GPU epoch benchmark.')
    return device,state


def process_alive(pid):
    """Windows signal 0 is CTRL_C_EVENT, so NEVER use os.kill(pid,0) there."""
    pid=int(pid)
    if pid==os.getpid(): return True
    if pid<=0: raise ValueError('Invalid PID in workflow lock')
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype=wintypes.BOOL
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:
            if ctypes.get_last_error()==87: return False
            return True  # Access denied/unknown: do not remove another process's lock.
        try:
            code=wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)):
                raise ctypes.WinError(ctypes.get_last_error())
            return code.value==259
        finally: kernel.CloseHandle(handle)
    try: os.kill(pid,0)
    except ProcessLookupError: return False
    except PermissionError: return True
    return True


@contextmanager
def run_lock(folder):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'RUNNING.lock'
    identity=dict(pid=os.getpid(),hostname=socket.gethostname())
    for attempt in range(2):
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            with os.fdopen(fd,'w') as stream: json.dump(identity,stream)
            break
        except FileExistsError:
            old=read_json(lock)
            if old['hostname']!=identity['hostname']: raise RuntimeError('Run is locked by another host; inspect it before removing a stale lock')
            if not process_alive(old['pid']):
                log('Removing stale lock for exited process '+str(old['pid'])); lock.unlink()
            else: raise RuntimeError('This workflow is already running; no duplicate worker was started')
    else: raise RuntimeError('Could not acquire run lock')
    try: yield
    finally:
        if lock.exists() and read_json(lock)==identity: lock.unlink()


def atomic_checkpoint(path,payload):
    path=Path(path); temp=path.with_name(path.name+'.tmp')
    torch.save(payload,temp); temp.replace(path)
    save_json(path.with_suffix(path.suffix+'.sha256.json'),dict(sha256=sha(path)))


def load_checkpoint(path):
    path=Path(path)
    if sha(path)!=read_json(path.with_suffix(path.suffix+'.sha256.json'))['sha256']:
        raise ValueError('Checkpoint integrity mismatch: '+str(path))
    return torch.load(path,map_location='cpu',weights_only=False)
