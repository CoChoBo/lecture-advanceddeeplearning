"""Clearly marked synthetic fixtures; never experimental MIT-BIH results."""
from pathlib import Path
import numpy as np
import pandas as pd
from .core import sha, save_json, digest
from .data import session_plan


def synthetic_split(folder, config, split='train', records=('100',), beats=24):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(314)
    rows=[]; waves=[]
    for record in records:
        for i in range(beats):
            label='N' if i<7 else ['N','S','V'][i%3]
            rows.append(dict(record_id=record,patient_group_id='p'+record,beat_id=f'{record}:{split}:{i}',
                rpeak_sample=1000+360*i,original_annotation=label,aami_class=label,
                original_annotation_order=i,original_beat_order=i,continuity_segment_id=record+':'+split,
                sampling_rate=360,signal_lead='MLII',signal_channel_index=0,split=split,
                interval_start_sample=0,interval_end_sample_exclusive=100000,
                crop_start_sample=721+360*i,crop_end_sample_exclusive=1001+360*i,wave_index=len(waves)))
            waves.append(rng.normal(size=280).astype('float32')*.05+np.sin(np.linspace(0,6,280)).astype('float32'))
    meta,sessions=session_plan(pd.DataFrame(rows),config)
    np.save(folder/'waves.npy',np.stack(waves))
    meta.to_csv(folder/'beats.csv',index=False)
    meta[meta.evaluation_eligible][['beat_id']].to_csv(folder/'evaluation_ids.csv',index=False)
    save_json(folder/'sessions.json',sessions)
    save_json(folder/'source_reference.json',dict(waves_path=str((folder/'waves.npy').resolve()),cache=None,synthetic=True))
    save_json(folder/'coverage.json',dict(original_targets=len(meta),evaluation_beats=int(meta.evaluation_eligible.sum()),
        coverage=float(meta.evaluation_eligible.mean()),synthetic=True,total_sessions=len(sessions),initialized_sessions=len(sessions)))
    save_json(folder/'COMPLETE.json',dict(status='PASS',signature=digest(meta.beat_id.tolist()),
        hashes={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    return meta
