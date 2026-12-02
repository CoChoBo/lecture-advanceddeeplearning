"""Read-only B manifests/caches -> oracle sessions -> independent batched targets."""
from pathlib import Path
import time
import hashlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from .core import CLASSES,sha,digest,read_json,save_json,log
from .legacy import preprocessing as legacy


def read_meta(path):
    return pd.read_csv(path,dtype={'record_id':str,'patient_group_id':str,'beat_id':str},keep_default_na=False,float_precision='round_trip')


def validate_config(c):
    fixed=dict(dataset='B',input_policy='offline_legacy_tend',sample_length=280,normal_init_beats=5,
               embedding_dim=128,cnn_channels=[32,64,128],cnn_kernel=5,cnn_pool_after=[0,1],
               optimizer='AdamW',loss='cross_entropy')
    for key,value in fixed.items():
        if c[key]!=value: raise ValueError('Controlled policy mismatch: '+key)
    for key in ['batch_size','evaluation_batch_size','normal_cache_batch_size','pilot_epochs','max_epochs','early_stopping_patience','mlp_hidden']:
        if not isinstance(c[key],int) or c[key]<1: raise ValueError('Invalid positive integer: '+key)
    if c['pilot_epochs']>c['max_epochs']: raise ValueError('Pilot exceeds total main budget')
    if c['class_weights'] not in ['none','inverse_frequency']: raise ValueError('Invalid class weight policy')
    if c['amp']: raise ValueError('This release is FP32 only')
    if c['rr_epsilon']<=0 or c['rr_normal_statistic']!='median_between_initial_five': raise ValueError('Relative RR policy mismatch')
    if not 0<=c['rr_clip_lower_quantile']<c['rr_clip_upper_quantile']<=1: raise ValueError('Invalid Train-only clipping quantiles')
    if c['cpu_threads'] not in [1,2]: raise ValueError('Use one or two CPU threads')
    if c['learning_rate']<=0 or c['gradient_clip_norm']<=0:
        raise ValueError('Invalid optimizer/dropout policy')


def verify_complete(folder):
    folder=Path(folder); state=read_json(folder/'COMPLETE.json')
    if state['status']!='PASS': raise ValueError('Incomplete artifact: '+str(folder))
    for name,expected in state['hashes'].items():
        if sha(folder/name)!=expected: raise ValueError('Changed artifact: '+str(folder/name))
    return state


def contiguous_ids(meta):
    # Same hard boundaries as existing adaptive code, without any window construction.
    ids=[]; previous=None; number=0
    for row in meta.itertuples():
        if previous is None or any(getattr(row,k)!=getattr(previous,k) for k in
                ['record_id','patient_group_id','split','continuity_segment_id']) or \
                row.original_annotation_order!=previous.original_annotation_order+1 or row.original_beat_order!=previous.original_beat_order+1:
            number+=1
        ids.append(f'{row.split}:{row.record_id}:normal_session{number:07d}'); previous=row
    return ids


def oracle_plan(meta,eps=1e-6):
    """First consecutive five N only; every subsequent valid beat is independently eligible."""
    m=meta.copy().reset_index(drop=True)
    m['session_id']=contiguous_ids(m)
    m['rr_previous_seconds']=0.; m['rr_reference_beat_id']=''
    m['evaluation_eligible']=False; m['exclusion_reason']=''
    m['reference_group']=-1
    for col in ['rr_ratio_prev_raw','rr_ratio_normal_raw','rr_ratio_prev','rr_ratio_normal']: m[col]=0.
    sessions=[]; refs=[]; last=time.monotonic()
    for sid,g in m.groupby('session_id',sort=False):
        if time.monotonic()-last>15:
            log(f'Oracle session planning: {len(sessions)} sessions completed'); last=time.monotonic()
        indices=g.index.to_numpy(); peaks=g.rpeak_sample.to_numpy(dtype=np.int64)
        if len(peaks)>1 and not np.all(np.diff(peaks)>0): raise ValueError('Rpeak order')
        rr=np.r_[0.,np.diff(peaks)/float(g.sampling_rate.iloc[0])]
        m.loc[indices,'rr_previous_seconds']=rr
        if len(indices)>1: m.loc[indices[1:],'rr_reference_beat_id']=g.beat_id.iloc[:-1].tolist()
        labels=g.aami_class.tolist()
        start=next((i for i in range(len(labels)-4) if labels[i:i+5]==['N']*5),None)
        reason=''; normal_rr=None; init=[]; targets=[]; group=-1
        if start is None: reason='no_consecutive_five_N'
        else:
            normal_intervals=rr[start+1:start+5]
            if len(normal_intervals)!=4 or not np.isfinite(normal_intervals).all() or (normal_intervals<=0).any():
                reason='invalid_initial_normal_RR'
            elif start+5>=len(g): reason='no_post_initialization_target'
            else:
                normal_rr=float(np.median(normal_intervals))
                init=indices[start:start+5].astype(int).tolist(); targets=indices[start+5:].astype(int).tolist()
                group=len(refs); refs.append(init)
                m.loc[indices[:start],'exclusion_reason']='before_oracle_initialization'
                m.loc[indices[start:start+5],'exclusion_reason']='oracle_initial_five_N'
                m.loc[targets,'evaluation_eligible']=True
                m.loc[targets,'reference_group']=group
                m.loc[targets,'rr_ratio_prev_raw']=rr[start+5:]/(rr[start+4:-1]+eps)
                m.loc[targets,'rr_ratio_normal_raw']=rr[start+5:]/(normal_rr+eps)
                m.loc[targets,'rr_ratio_prev']=m.loc[targets,'rr_ratio_prev_raw']
                m.loc[targets,'rr_ratio_normal']=m.loc[targets,'rr_ratio_normal_raw']
        if reason: m.loc[indices,'exclusion_reason']=reason
        sessions.append(dict(session_id=sid,record_id=str(g.record_id.iloc[0]),patient_group_id=str(g.patient_group_id.iloc[0]),
            split=g.split.iloc[0],initialized=not bool(reason),exclusion_reason=reason,normal_rr_median=normal_rr,
            init_indices=init,target_indices=targets,reference_group=group,source_beats=len(g)))
    eligible=m[m.evaluation_eligible]
    if len(eligible) and (not np.isfinite(eligible[['rr_ratio_prev','rr_ratio_normal']]).all().all() or
                          (eligible[['rr_ratio_prev','rr_ratio_normal']]<=0).any().any()):
        raise ValueError('Invalid target RR')
    return m,sessions,np.array(refs,dtype=np.int64).reshape(-1,5)


def prepare_split(frame,cache,out,identity,eps=1e-6):
    out=Path(out)
    if (out/'COMPLETE.json').exists():
        state=verify_complete(out)
        if state['identity']!=identity: raise ValueError('Prepared split identity differs')
        source=read_json(out/'source_reference.json')
        if sha(Path(source['cache'])/'COMPLETE.json')!=source['cache_complete_sha256']: raise ValueError('Source cache changed')
        verify_complete(source['cache']); return read_json(out/'coverage.json')
    if out.exists() and any(out.iterdir()): raise FileExistsError('Partial inputs preserved; choose a new run: '+str(out))
    out.mkdir(parents=True,exist_ok=True); cache=Path(cache); verify_complete(cache)
    m=legacy.read_frame(cache/'input_manifest.csv').reset_index(drop=True)
    original=frame.set_index('beat_id')
    if m.beat_id.duplicated().any(): raise ValueError('Duplicate source beat')
    for key in ['record_id','patient_group_id','rpeak_sample','aami_class','original_annotation_order','original_beat_order','split']:
        if m[key].tolist()!=original.loc[m.beat_id,key].tolist(): raise ValueError('Cache/split mismatch: '+key)
    if not (m.crop_start_sample.ge(m.interval_start_sample)&m.crop_end_sample_exclusive.le(m.interval_end_sample_exclusive)).all():
        raise ValueError('Waveform crosses owned split interval')
    next_r={}
    for _,g in frame.groupby(['record_id','continuity_segment_id'],sort=False):
        g=g.sort_values('original_annotation_order'); next_r.update(zip(g.beat_id.iloc[:-1],g.rpeak_sample.iloc[1:]))
    for row in m.itertuples():
        if row.beat_id not in next_r or row.crop_end_sample_exclusive>=next_r[row.beat_id]:
            raise ValueError('Current observation reaches next Rpeak')
    m['wave_index']=np.arange(len(m)); m['observation_end_sample_exclusive']=m.crop_end_sample_exclusive
    m,sessions,refs=oracle_plan(m,eps)
    target=m[m.evaluation_eligible]
    if target.empty: raise ValueError('No independent post-oracle targets')
    failures=frame[~frame.beat_id.isin(m.beat_id)][['beat_id','record_id','patient_group_id','aami_class']].copy()
    failures['exclusion_reason']='legacy_waveform_failure'
    excluded=pd.concat([m[~m.evaluation_eligible][['beat_id','record_id','patient_group_id','aami_class','exclusion_reason']],failures],ignore_index=True)
    if len(target)+len(excluded)!=len(frame) or set(target.beat_id)&set(excluded.beat_id): raise ValueError('Target accounting failed')
    m.to_csv(out/'beats.csv',index=False); target[['beat_id','record_id','patient_group_id','aami_class']].to_csv(out/'evaluation_ids.csv',index=False)
    excluded.to_csv(out/'excluded_beats.csv',index=False); np.save(out/'normal_indices.npy',refs)
    save_json(out/'sessions.json',sessions)
    save_json(out/'source_reference.json',dict(cache=str(cache.resolve()),cache_complete_sha256=sha(cache/'COMPLETE.json'),
        waves_path=str((cache/'waves.npy').resolve()),waves_sha256=sha(cache/'waves.npy')))
    summary=dict(original_targets=len(frame),cached_beats=len(m),evaluation_beats=len(target),coverage=len(target)/len(frame),
        classes={c:int(target.aami_class.eq(c).sum()) for c in CLASSES},total_sessions=len(sessions),
        initialized_sessions=sum(s['initialized'] for s in sessions),original_patients=frame.patient_group_id.nunique(),
        initialized_patients=target.patient_group_id.nunique(),excluded_reasons=excluded.exclusion_reason.value_counts().astype(int).to_dict(),
        oracle_initialization=True,classification_time='after current beat observation',strict_online_causality=False,
        no_temporal_window=True,reference_policy='fixed first five consecutive normal waveforms per continuous session')
    save_json(out/'coverage.json',summary)
    rows=[]
    for patient,g in frame.groupby('patient_group_id'):
        own=target[target.patient_group_id.eq(patient)]
        ss=[s for s in sessions if s['patient_group_id']==patient]
        rows.append(dict(patient_group_id=patient,original_targets=len(g),evaluated_beats=len(own),coverage=len(own)/len(g),
            sessions=len(ss),initialized_sessions=sum(s['initialized'] for s in ss),**{c+'_support':int(own.aami_class.eq(c).sum()) for c in CLASSES}))
    pd.DataFrame(rows).to_csv(out/'patient_coverage.csv',index=False)
    save_json(out/'COMPLETE.json',dict(status='PASS',identity=identity,hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()}))
    return summary


def fit_apply_rr_clipping(root,config):
    """Fit on eligible TRAIN only. Validation/Test never set clipping bounds."""
    root=Path(root); folder=root/'inputs'/'B'
    train=read_meta(folder/'train'/'beats.csv')
    eligible=train.evaluation_eligible.astype(str).str.lower().eq('true')
    raw=train.loc[eligible,['rr_ratio_prev_raw','rr_ratio_normal_raw']].to_numpy(dtype='float64')
    if not len(raw) or not np.isfinite(raw).all() or (raw<=0).any(): raise ValueError('Invalid Train relative RR')
    bounds=np.quantile(raw,[config['rr_clip_lower_quantile'],config['rr_clip_upper_quantile']],axis=0)
    policy=dict(fitted_split='train',fitted_beats=int(eligible.sum()),epsilon_seconds=config['rr_epsilon'],
        quantiles=[config['rr_clip_lower_quantile'],config['rr_clip_upper_quantile']],
        normal_RR='median of four intervals strictly between the initial five N beats',
        features=['RR_ratio_prev','RR_ratio_normal'],lower=bounds[0].tolist(),upper=bounds[1].tolist(),
        train_raw_ratios_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
        train_ids_sha256=digest(train.loc[eligible,'beat_id'].tolist()))
    path=root/'rr_clipping.json'
    if path.exists() and read_json(path)!=policy: raise ValueError('Existing Train clipping differs; preserve run and create new')
    save_json(path,policy)
    for split in ['train','validation','test']:
        out=folder/split; complete=verify_complete(out); m=read_meta(out/'beats.csv')
        target=m.evaluation_eligible.astype(str).str.lower().eq('true')
        values=m.loc[target,['rr_ratio_prev_raw','rr_ratio_normal_raw']].to_numpy(dtype='float64')
        clipped=np.clip(values,bounds[0],bounds[1])
        m.loc[target,'rr_ratio_prev']=clipped[:,0]; m.loc[target,'rr_ratio_normal']=clipped[:,1]
        m.to_csv(out/'beats.csv',index=False)
        rows=[]; labels=m.loc[target,'aami_class'].to_numpy()
        for j,feature in enumerate(policy['features']):
            for label in CLASSES:
                mask=labels==label
                rows.append(dict(aami_class=label,feature=feature,total=int(mask.sum()),
                    clipped_below=int((values[mask,j]<bounds[0,j]).sum()),clipped_above=int((values[mask,j]>bounds[1,j]).sum())))
        pd.DataFrame(rows).to_csv(out/'rr_clipping_counts.csv',index=False)
        coverage=read_json(out/'coverage.json'); coverage['RR_policy']='two relative ratios, Train-only quantile clipping'
        save_json(out/'coverage.json',coverage)
        complete['hashes']={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='COMPLETE.json'}
        save_json(out/'COMPLETE.json',complete)
    return policy


def prepare(project,phase1,raw,root,config,baseline=None):
    audit,frames=legacy.preflight(phase1,raw,Path(root)/'reports'/'split_audit.json')
    roots=[Path(baseline).resolve()] if baseline else sorted((Path(project)/'ecg_comparative_research'/'baselines').glob('xia2023_cnn_transformer*'))
    summaries={}
    for split in ['train','validation','test']:
        frame=frames['B'][split]; candidates=[]
        for candidate in roots:
            cache=candidate/'cache'/'B'/split
            if not (cache/'COMPLETE.json').exists(): continue
            expected=digest(dict(manifest_signature=audit['manifest_signature'],preprocessing=read_json(candidate/'config.json')['preprocessing'],
                                 version=legacy.PREPROCESS_VERSION,split=split,records=sorted(frame.record_id.unique())))
            if read_json(cache/'COMPLETE.json').get('signature')==expected: candidates.append(cache)
        if not candidates: raise FileNotFoundError('No compatible verified existing 280-point cache for B/'+split)
        log('Prepare B '+split+' from '+str(candidates[0]))
        identity=digest(dict(manifest=audit['manifest_signature'],cache_complete=sha(candidates[0]/'COMPLETE.json'),normal_init_beats=5,
            epsilon=config['rr_epsilon'],normal_statistic=config['rr_normal_statistic'],policy='relative_RR_oracle_v1'))
        summaries[split]=prepare_split(frame,candidates[0],Path(root)/'inputs'/'B'/split,identity,config['rr_epsilon'])
    fit_apply_rr_clipping(root,config)
    from .rr import prepare_rr_features
    prepare_rr_features(root,config)
    summaries={s:read_json(Path(root)/'inputs'/'B'/s/'coverage.json') for s in ['train','validation','test']}
    after,_=legacy.preflight(phase1,raw)
    if after['manifest_signature']!=audit['manifest_signature']: raise ValueError('Original split/source changed')
    save_json(Path(root)/'split_manifest_reference.json',dict(phase1=str(Path(phase1).resolve()),manifest_signature=audit['manifest_signature'],
        hashes={s:sha(Path(phase1)/'datasets'/'B_inter_patient'/f'{s}.csv') for s in ['train','validation','test']},read_only=True,Dataset_A_not_trained=True))
    save_json(Path(root)/'reports'/'input_coverage.json',summaries)
    return summaries


class ReferenceDataset(Dataset):
    def __init__(self,folder):
        self.folder=Path(folder); verify_complete(folder)
        self.meta=read_meta(self.folder/'beats.csv')
        self.meta['evaluation_eligible']=self.meta.evaluation_eligible.astype(str).str.lower().eq('true')
        self.targets=self.meta.index[self.meta.evaluation_eligible].to_numpy(dtype=np.int64)
        self.references=np.load(self.folder/'normal_indices.npy')
        self.waves=np.load(read_json(self.folder/'source_reference.json')['waves_path'],mmap_mode='r')
        self.labels=self.meta.aami_class.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
        if self.waves.shape[1:]!=(280,) or self.meta.beat_id.duplicated().any(): raise ValueError('Wave/ID mismatch')
        for group,indices in enumerate(self.references):
            normal=self.meta.iloc[indices]
            if not normal.aami_class.eq('N').all() or normal.session_id.nunique()!=1: raise ValueError('Invalid oracle normal set')
            assigned=self.meta[self.meta.reference_group.eq(group)&self.meta.evaluation_eligible]
            if not assigned.session_id.eq(normal.session_id.iloc[0]).all() or (assigned.index<=indices[-1]).any():
                raise ValueError('Reference session/future leakage')

    rr_variant='R0'

    def rr_columns(self):
        from .rr import FEATURES
        return FEATURES[self.rr_variant]

    def __len__(self): return len(self.targets)

    def __getitem__(self,index): return int(self.targets[index])

    def get_waves(self,indices):
        return np.array(self.waves[self.meta.iloc[np.asarray(indices)].wave_index.to_numpy(dtype=np.int64)],copy=True)

    def normal_waves(self,groups):
        indices=self.references[np.asarray(groups)].reshape(-1)
        return self.get_waves(indices).reshape(len(groups),5,1,280)

    def collate(self,indices,include_reference=True):
        indices=np.asarray(indices,dtype=np.int64)
        groups=self.meta.iloc[indices].reference_group.to_numpy(dtype=np.int64).copy()
        unique,inverse=np.unique(groups,return_inverse=True)
        batch=dict(current=torch.from_numpy(self.get_waves(indices))[:,None],reference_map=torch.from_numpy(inverse),
            rr=torch.from_numpy(self.meta.iloc[indices][self.rr_columns()].to_numpy(dtype='float32').copy()),
            labels=torch.from_numpy(self.labels[indices].copy()),indices=torch.from_numpy(indices),groups=torch.from_numpy(groups))
        if include_reference: batch['reference']=torch.from_numpy(self.normal_waves(unique))
        return batch

    def loader(self,batch_size,shuffle=False,generator=None,include_reference=True):
        from functools import partial
        return DataLoader(self,batch_size=batch_size,shuffle=shuffle,generator=generator,num_workers=0,
                          collate_fn=partial(self.collate,include_reference=include_reference),drop_last=False)

    def close(self):
        if self.waves is not None: self.waves._mmap.close(); self.waves=None

    def __enter__(self): return self
    def __exit__(self,*args): self.close()

    def __del__(self):
        if getattr(self,'waves',None) is not None: self.close()
