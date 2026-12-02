"""Synthetic fixtures only; no research performance is produced from these."""
from pathlib import Path
import numpy as np
import pandas as pd
from .core import sha,save_json
from .data import oracle_plan


def synthetic_split(folder,split='train',beats=24,records=('101','108')):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(19); rows=[]; waves=[]
    for record in records:
        for i in range(beats):
            label='N' if i<7 else ['N','S','V'][i%3]
            rows.append(dict(record_id=record,patient_group_id='p'+record,beat_id=f'{record}:{split}:{i}',
                aami_class=label,original_annotation=label,original_annotation_order=i,original_beat_order=i,
                continuity_segment_id=record+':'+split,split=split,rpeak_sample=1000+i*360,sampling_rate=360,
                interval_start_sample=0,interval_end_sample_exclusive=100000,signal_lead='MLII',signal_channel_index=0,
                crop_start_sample=721+i*360,crop_end_sample_exclusive=1001+i*360,wave_index=len(waves)))
            waves.append((rng.normal(0,.05,280)+np.sin(np.linspace(0,6,280))*.2+['N','S','V'].index(label)*.04).astype('float32'))
    meta,sessions,refs=oracle_plan(pd.DataFrame(rows))
    np.save(folder/'waves.npy',np.stack(waves)); np.save(folder/'normal_indices.npy',refs)
    meta.to_csv(folder/'beats.csv',index=False); meta[meta.evaluation_eligible][['beat_id']].to_csv(folder/'evaluation_ids.csv',index=False)
    save_json(folder/'sessions.json',sessions)
    save_json(folder/'source_reference.json',dict(waves_path=str((folder/'waves.npy').resolve()),cache=None,synthetic=True))
    save_json(folder/'coverage.json',dict(original_targets=len(meta),evaluation_beats=int(meta.evaluation_eligible.sum()),coverage=float(meta.evaluation_eligible.mean()),synthetic=True))
    save_json(folder/'COMPLETE.json',dict(status='PASS',identity='synthetic-only',hashes={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    return meta
