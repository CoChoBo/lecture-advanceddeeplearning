"""Past-only RR construction within original contiguous oracle sessions."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from .core import read_json,save_json,sha,digest,log

FEATURES={
 'R0':['rr_ratio_prev','rr_ratio_normal'],
 'R1':['rr_absolute_clipped','rr_ratio_prev','rr_ratio_normal'],
 'R2':[f'rr_history_{i}_normalized_clipped' for i in range(5)]+['rr_ratio_prev','rr_ratio_normal']}

def add_history(meta,sessions,eps):
    m=meta.copy()
    m['rr_absolute_raw']=m.rr_previous_seconds
    for i in range(5):
        m[f'rr_history_{i}_normalized_raw']=0.
        m[f'rr_history_{i}_beat_id']=''
    groups={key:group for key,group in m.groupby('session_id',sort=False)}
    for session in sessions:
        if not session['initialized']: continue
        group=groups[session['session_id']]
        idx=group.index.to_numpy(); rr=group.rr_previous_seconds.to_numpy(float)
        denominator=session['normal_rr_median']+eps
        positions=np.flatnonzero(group.evaluation_eligible.to_numpy(bool))
        if not len(positions): continue
        if positions.min()<5: raise ValueError('Post-five-normal target lacks five past RR')
        history_positions=positions[:,None]+np.arange(-4,1)[None,:]
        history=rr[history_positions]
        if not np.isfinite(history).all() or (history<=0).any(): raise ValueError('Invalid past RR sequence')
        m.loc[idx[positions],[f'rr_history_{j}_normalized_raw' for j in range(5)]]=history/denominator
        ids=group.beat_id.to_numpy(str)[history_positions]
        for j in range(5): m.loc[idx[positions],f'rr_history_{j}_beat_id']=ids[:,j]
    return m

def prepare_rr_features(root,config):
    from .data import read_meta,verify_complete
    root=Path(root); base=root/'inputs'/'B'; frames={}; states={}
    for split in ['train','validation','test']:
        log('Build past-only RR features: '+split)
        out=base/split; states[split]=verify_complete(out)
        m=read_meta(out/'beats.csv'); m['evaluation_eligible']=m.evaluation_eligible.astype(str).str.lower().eq('true')
        frames[split]=add_history(m,read_json(out/'sessions.json'),config['rr_epsilon'])
    raw_columns=['rr_absolute_raw']+[f'rr_history_{j}_normalized_raw' for j in range(5)]
    train=frames['train']; target=train.evaluation_eligible
    raw=train.loc[target,raw_columns].to_numpy(float)
    if not len(raw) or not np.isfinite(raw).all() or (raw<=0).any(): raise ValueError('Invalid Train RR history')
    bounds=np.quantile(raw,[config['rr_clip_lower_quantile'],config['rr_clip_upper_quantile']],axis=0)
    # Identical normal-ratio values use the existing R0 Train-only normal-ratio bounds.
    # Pool all five history positions on TRAIN to use a single transform for every lag.
    pooled=np.quantile(raw[:,1:].reshape(-1),[config['rr_clip_lower_quantile'],config['rr_clip_upper_quantile']])
    bounds[:,1:]=pooled[:,None]
    old=read_json(root/'rr_clipping.json'); bounds[:,-1]=[old['lower'][1],old['upper'][1]]
    policy=dict(fitted_split='train',features=raw_columns,lower=bounds[0].tolist(),upper=bounds[1].tolist(),
        train_ids_sha256=digest(train.loc[target,'beat_id'].tolist()),train_raw_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
        absolute_unit='seconds; quantile clipping only, no standardization',common_relative_policy=old,
        history_policy='lags 4..1 pooled Train quantiles; current lag uses exact existing normal-ratio clipping',
        exploratory_followup=True,Test_used_for_tuning=False)
    save_json(root/'rr_feature_policy.json',policy)
    for split,m in frames.items():
        out=base/split; selected=m.evaluation_eligible
        clipped=np.clip(m.loc[selected,raw_columns].to_numpy(float),bounds[0],bounds[1])
        out_columns=['rr_absolute_clipped']+[f'rr_history_{j}_normalized_clipped' for j in range(5)]
        for j,key in enumerate(out_columns): m[key]=0.; m.loc[selected,key]=clipped[:,j]
        np.testing.assert_allclose(m.loc[selected,out_columns[-1]],m.loc[selected,'rr_ratio_normal'],rtol=0,atol=1e-12)
        m.to_csv(out/'beats.csv',index=False)
        m.loc[selected,['beat_id','record_id','patient_group_id','aami_class']].to_csv(out/'common_evaluation_ids.csv',index=False)
        coverage=read_json(out/'coverage.json'); coverage.update(RR_variants=list(FEATURES),same_targets_for_all_variants=True)
        save_json(out/'coverage.json',coverage)
        state=states[split]; state['hashes']={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='COMPLETE.json'}
        save_json(out/'COMPLETE.json',state)
    save_json(root/'reports'/'RR_FEATURES_VERIFIED.json',dict(status='PASS',same_ids_all_variants=True,past_only=True,
        shapes={k:len(v) for k,v in FEATURES.items()},policy_sha256=sha(root/'rr_feature_policy.json')))
