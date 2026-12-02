"""Common retained-beat population for EVERY sequence length and RR variant."""
import ast
import contextvars
from functools import wraps
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from .core import CLASSES,log,sha,digest,save_json,read_json
from .xia_compat import preprocessing as legacy

_DATASET_SCOPE=contextvars.ContextVar('ecg_dataset_scope',default=None)


def managed_inputs(function):
    """Close memory maps on return/error, including Windows and interrupted epochs."""
    @wraps(function)
    def wrapped(*args,**kwargs):
        opened=[]; token=_DATASET_SCOPE.set(opened)
        try: return function(*args,**kwargs)
        finally:
            _DATASET_SCOPE.reset(token)
            for dataset in opened: dataset.close()
    return wrapped


def locate_phase1(project,explicit=None):
    return legacy.locate_phase1(project,explicit)


def audited_phase1(phase1,raw):
    original_sha=legacy.sha
    def progress(path):
        log('Verify source/artifact: '+str(path))
        return original_sha(path)
    legacy.sha=progress
    try: return legacy.preflight(phase1,raw)
    finally: legacy.sha=original_sha


def verify_complete(folder):
    folder=Path(folder)
    state=read_json(folder/'COMPLETE.json')
    if state['status']!='PASS': raise ValueError('Incomplete inputs: '+str(folder))
    for name,expected in state['hashes'].items():
        if sha(folder/name)!=expected: raise ValueError('Changed input artifact: '+str(folder/name))
    return state


def _loss_ast(path):
    tree=ast.parse(Path(path).read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='focal_loss')
    if isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
        node.body=node.body[1:]
    return ast.dump(node,include_attributes=False)


def verify_existing_focal(baseline_roots):
    snapshot=Path(__file__).parent/'xia_compat'/'model.py'
    expected=_loss_ast(snapshot)
    for root in baseline_roots:
        source=Path(root)/'model.py'
        if source.is_file():
            if _loss_ast(source)!=expected:
                raise ValueError('Existing Xia focal loss differs from the supplied snapshot; refusing silent substitution: '+str(source))
            return dict(existing_file=str(source),existing_sha256=sha(source),
                        snapshot_sha256=sha(snapshot),semantic_AST_match=True)
    raise FileNotFoundError('Existing Xia model.py was not found. Set --baseline-cache to the existing baseline root; no generic focal CE is substituted.')


def baseline_candidates(project,explicit=None):
    if explicit:
        roots=[Path(explicit).expanduser().resolve()]
    else:
        parent=Path(project)/'ecg_comparative_research'/'baselines'
        roots=sorted(p for p in parent.glob('xia2023_cnn_transformer*') if p.is_dir())
    return roots


def source_cache(roots,own_root,key,split,frame,raw,audit,config):
    expected=digest(dict(manifest_signature=audit['manifest_signature'],preprocessing=config['preprocessing'],
        version=legacy.PREPROCESS_VERSION,split=split,records=sorted(frame.record_id.unique())))
    for root in roots:
        cache=root/'cache'/key/split
        if not (cache/'COMPLETE.json').is_file(): continue
        state=read_json(cache/'COMPLETE.json')
        if state.get('signature')!=expected:
            log('Preserve/skip incompatible Xia waveform cache: '+str(cache)); continue
        verify_complete(cache)
        log('Reuse existing verified waveform cache: '+str(cache))
        return cache
    base=own_root/'source_cache'/key/split
    for attempt in range(10000):
        cache=base if attempt==0 else base.with_name(base.name+f'_attempt{attempt:03d}')
        if (cache/'COMPLETE.json').is_file():
            if read_json(cache/'COMPLETE.json').get('signature')!=expected: continue
            verify_complete(cache); return cache
        if cache.exists() and any(cache.iterdir()): continue
        log('No matching waveform cache. Reuse EXACT Xia T-end preprocessing in new folder: '+str(cache))
        legacy.prepare_split(frame,raw,cache,config['preprocessing'],audit['manifest_signature'])
        return cache
    raise RuntimeError('No free preprocessing cache directory')


def build_common_inputs(frame,cache,out,signature):
    out=Path(out)
    if (out/'COMPLETE.json').exists():
        state=verify_complete(out)
        if state['signature']!=signature: raise ValueError('Different common input identity; select a new workflow directory')
        verify_complete(Path(read_json(out/'source_reference.json')['cache']))
        return read_json(out/'summary.json')
    if out.exists() and any(out.iterdir()): raise FileExistsError('Partial common inputs: select a new workflow directory; existing files preserved')
    out.mkdir(parents=True,exist_ok=True)
    source=legacy.read_frame(cache/'input_manifest.csv').reset_index(drop=True)
    if source.beat_id.duplicated().any(): raise ValueError('Duplicate preprocessed beat IDs')
    original=frame.set_index('beat_id')
    for column in ['record_id','patient_group_id','rpeak_sample','aami_class','original_annotation_order','original_beat_order']:
        if source[column].tolist()!=original.loc[source.beat_id,column].tolist(): raise ValueError('Waveform cache differs from unchanged split: '+column)
    if not (source.crop_start_sample.ge(source.interval_start_sample)&source.crop_end_sample_exclusive.le(source.interval_end_sample_exclusive)).all():
        raise ValueError('Waveform crosses split boundary')
    rr_lookup={}; excluded=[]
    for (record,segment),group in frame.groupby(['record_id','continuity_segment_id'],sort=False):
        group=group.sort_values('original_annotation_order').reset_index(drop=True)
        peaks=group.rpeak_sample.to_numpy(dtype=np.int64)
        fs=float(group.sampling_rate.iloc[0])
        for i,row in group.iterrows():
            if i<10:
                rr_lookup[row.beat_id]=(None,'insufficient_10_previous_RR_in_same_original_segment')
            elif i+1>=len(group):
                rr_lookup[row.beat_id]=(None,'no_next_Rpeak_in_same_original_segment')
            else:
                values=np.array([(peaks[i]-peaks[i-1])/fs,(peaks[i+1]-peaks[i])/fs,
                                 (peaks[i]-peaks[i-10])/(10*fs)],dtype='float32')
                if not np.isfinite(values).all() or not (values>0).all():
                    rr_lookup[row.beat_id]=(None,'invalid_RR')
                else: rr_lookup[row.beat_id]=(values,'')
    kept=[]; rr=[]; source_indices=[]
    for index,row in source.iterrows():
        values,reason=rr_lookup[row.beat_id]
        if reason:
            excluded.append(dict(beat_id=row.beat_id,record_id=row.record_id,aami_class=row.aami_class,reason=reason))
        else:
            if not np.isclose(values[0],float(row.rr_previous_seconds),rtol=1e-5,atol=1e-6): raise ValueError('RR_prev differs from original Xia cache')
            kept.append(row.to_dict()); rr.append(values); source_indices.append(index)
    source_ids=set(source.beat_id)
    for row in frame[~frame.beat_id.isin(source_ids)].itertuples():
        excluded.append(dict(beat_id=row.beat_id,record_id=row.record_id,aami_class=row.aami_class,reason='existing_Xia_waveform_preprocessing_exclusion'))
    if not kept: raise ValueError('No common beats after strict RR history constraints')
    meta=pd.DataFrame(kept).reset_index(drop=True)
    segments=[]; previous=None; counter=0
    for row in meta.itertuples():
        if previous is None or row.record_id!=previous.record_id or row.continuity_segment_id!=previous.continuity_segment_id or row.original_annotation_order!=previous.original_annotation_order+1 or row.original_beat_order!=previous.original_beat_order+1:
            counter+=1
        segments.append(f'grid_segment_{counter:07d}'); previous=row
    meta['grid_segment_id']=segments
    meta.to_csv(out/'beats.csv',index=False)
    pd.DataFrame(excluded).to_csv(out/'excluded_beats.csv',index=False)
    np.save(out/'source_indices.npy',np.array(source_indices,dtype=np.int64))
    np.save(out/'rr.npy',np.stack(rr))
    np.save(out/'labels.npy',meta.aami_class.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64))
    mode='train' if frame.split.iloc[0]=='train' else 'eval'
    for length in [5,10,15]:
        np.save(out/f'windows_seq{length}_{mode}.npy',windows(meta,length,mode=='train'))
    ids=meta[['beat_id','record_id','patient_group_id','rpeak_sample','aami_class']]
    ids.to_csv(out/'common_evaluation_ids.csv',index=False)
    if set(ids.beat_id)&{r['beat_id'] for r in excluded} or len(ids)+len(excluded)!=len(frame):
        raise ValueError('Every original target must be retained or excluded exactly once')
    reference=dict(cache=str(cache.resolve()),cache_complete_sha256=sha(cache/'COMPLETE.json'),
                   waves_sha256=read_json(cache/'COMPLETE.json')['hashes']['waves.npy'])
    save_json(out/'source_reference.json',reference)
    summary=dict(original_targets=len(frame),waveform_valid_beats=len(source),common_valid_beats=len(meta),
        excluded_beats=len(excluded),coverage=len(meta)/len(frame),common_ids_sha256=sha(out/'common_evaluation_ids.csv'),
        classes={c:int(meta.aami_class.eq(c).sum()) for c in CLASSES},
        exclusion_reasons=pd.Series([r['reason'] for r in excluded],dtype=str).value_counts().astype(int).to_dict())
    save_json(out/'summary.json',summary)
    save_json(out/'COMPLETE.json',dict(status='PASS',signature=signature,
        hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()}))
    return summary


def windows(meta,length,training,stride=3):
    result=[]
    for _,group in meta.groupby('grid_segment_id',sort=False):
        indices=group.index.to_numpy(dtype=np.int64); n=len(indices)
        if training:
            starts=list(range(0,max(n-length+1,1),stride))
            if starts[-1]+length<n: starts.append(starts[-1]+stride)
        else: starts=range(0,n,length)
        for start in starts:
            part=indices[start:start+length]
            row=np.full(length,-1,dtype=np.int64); row[:len(part)]=part
            if len(part): result.append(row)
    array=np.stack(result)
    seen=np.bincount(array[array>=0],minlength=len(meta))
    if not np.all(seen>0) or (not training and not np.all(seen==1)):
        raise ValueError('Common evaluation population was changed by sequence length')
    for row in array:
        part=meta.iloc[row[row>=0]]
        if part.grid_segment_id.nunique()!=1 or not np.all(np.diff(part.original_annotation_order)==1):
            raise ValueError('Window bridges excluded original beat/event')
    return array


class GridDataset(Dataset):
    def __init__(self,folder,length,rr_dim,training=False,stride=3):
        folder=Path(folder)
        self.folder=folder
        self.meta=legacy.read_frame(folder/'beats.csv')
        reference=read_json(folder/'source_reference.json')
        self.waveforms=np.load(Path(reference['cache'])/'waves.npy',mmap_mode='r')
        self.source_indices=np.load(folder/'source_indices.npy',mmap_mode='r')
        self.rr=np.load(folder/'rr.npy',mmap_mode='r')
        self.labels=np.load(folder/'labels.npy',mmap_mode='r')
        self.length,self.rr_dim=length,rr_dim
        mode='train' if training else 'eval'
        path=folder/f'windows_seq{length}_{mode}.npy'
        self.windows=np.load(path,mmap_mode='r') if path.exists() else windows(self.meta,length,training,stride)
        scope=_DATASET_SCOPE.get()
        if scope is not None: scope.append(self)

    def close(self):
        for name in ['waveforms','source_indices','rr','labels','windows']:
            array=getattr(self,name,None)
            mapping=getattr(array,'_mmap',None)
            if mapping is not None and not mapping.closed: mapping.close()

    def __del__(self):
        self.close()

    def __len__(self): return len(self.windows)

    def __getitem__(self,index):
        indices=self.windows[index].copy(); valid=indices>=0
        waves=np.zeros((self.length,280),dtype='float32')
        rr=np.zeros((self.length,self.rr_dim),dtype='float32'); labels=np.full(self.length,-100,dtype='int64')
        waves[valid]=self.waveforms[self.source_indices[indices[valid]]]
        rr[valid]=self.rr[indices[valid],:self.rr_dim]
        labels[valid]=self.labels[indices[valid]]
        return {key:torch.from_numpy(value) for key,value in dict(waves=waves,rr=rr,labels=labels,valid=valid,indices=indices).items()}


def loader(data,batch_size=16,shuffle=False,generator=None):
    return DataLoader(data,batch_size=batch_size,shuffle=shuffle,generator=generator,num_workers=0,drop_last=False)


@managed_inputs
def prepare_inputs(project,phase1,raw,root,config,baseline_cache=None):
    audit,frames=audited_phase1(phase1,raw)
    roots=baseline_candidates(project,baseline_cache)
    loss_provenance=verify_existing_focal(roots)
    save_json(root/'reports'/'focal_loss_provenance.json',loss_provenance)
    summaries={}
    for key in ['A','B']:
        summaries[key]={}
        for split in ['train','validation','test']:
            frame=frames[key][split]
            cache=source_cache(roots,root,key,split,frame,raw,audit,config)
            identity=digest(dict(source_sha256=sha(cache/'COMPLETE.json'),phase1=audit['manifest_signature'],RR_policy='strict_all3_history10_next_v1'))
            summaries[key][split]=build_common_inputs(frame,cache,root/'inputs'/key/split,identity)
            if split in {'train','validation'} and any(summaries[key][split]['classes'][c]==0 for c in CLASSES):
                raise ValueError(f'{key}/{split}: a class is absent in the common evaluation/learning population')
            for length in [5,10,15]:
                dataset=GridDataset(root/'inputs'/key/split,length,3,training=split=='train')
                summaries[key][split][f'windows_seq{length}']=len(dataset)
                summaries[key][split][f'padding_slots_seq{length}']=int((dataset.windows<0).sum())
                summaries[key][split][f'token_exposures_seq{length}']=int((dataset.windows>=0).sum())
    save_json(root/'reports'/'phase1_audit.json',audit)
    save_json(root/'reports'/'input_summary.json',summaries)
    return audit,summaries


def verify_inputs(root):
    for key in ['A','B']:
        for split in ['train','validation','test']:
            folder=Path(root)/'inputs'/key/split
            verify_complete(folder)
            ref=read_json(folder/'source_reference.json')
            if sha(Path(ref['cache'])/'COMPLETE.json')!=ref['cache_complete_sha256']:
                raise ValueError('Referenced Xia cache identity changed')
            verify_complete(ref['cache'])
