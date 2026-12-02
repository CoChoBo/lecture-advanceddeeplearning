"""Immutable splits -> contiguous sessions -> oracle warm-up -> last-beat windows."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from .core import CLASSES, sha, digest, read_json, save_json, log
from .legacy import preprocessing as legacy

POLICIES = ('causal_rpeak_280', 'offline_legacy_tend')


def audit_split_frames(frames, common):
    """Extra independently testable split gate, in addition to original full hash/raw preflight."""
    coupled=common[common.record_id.isin(['201','202'])]
    if set(coupled.record_id)!={'201','202'} or coupled.patient_group_id.nunique()!=1:
        raise ValueError('201/202 must share one verified patient group')
    for key,splits in frames.items():
        for a,b in [('train','validation'),('train','test'),('validation','test')]:
            if set(splits[a].beat_id)&set(splits[b].beat_id):
                raise ValueError('Original beat overlap between splits')
            if key=='B' and set(splits[a].patient_group_id)&set(splits[b].patient_group_id):
                raise ValueError('Inter-patient group overlap')
        if key=='B':
            records={s:set(f.record_id) for s,f in splits.items()}
            if records['test']!=legacy.DS2 or records['train']|records['validation']!=legacy.DS1-{'201'}:
                raise ValueError('DS1/DS2/201 record policy differs')
            if records['train']&legacy.DS2 or records['validation']&legacy.DS2 or any('201' in r for r in records.values()):
                raise ValueError('DS2 training leakage or 201 inclusion')
        else:
            owners=pd.concat(splits.values()).drop_duplicates(['record_id','split','interval_start_sample','interval_end_sample_exclusive'])
            for _,group in owners.groupby('record_id'):
                group=group.sort_values('interval_start_sample')
                if len(group)!=3 or np.any(group.interval_start_sample.to_numpy()[1:] < group.interval_end_sample_exclusive.to_numpy()[:-1]):
                    raise ValueError('A ownership intervals overlap or are incomplete')
    return dict(status='PASS',patient_201_202_shared=True,DS1_DS2_separated=True,A_signal_intervals_disjoint=True)


def validate_config(config):
    if config['input_policy'] not in (None,) + POLICIES:
        raise ValueError('Unsupported input policy')
    for key in ['normal_init_beats', 'window_size', 'tbptt_steps', 'max_epochs', 'early_stopping_patience']:
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError('Expected positive integer: ' + key)
    if config['stride'] != 1 or config['sample_length'] != 280:
        raise ValueError('Controlled experiments require stride1 and 280 samples')
    if config['loss'] != 'cross_entropy' or config['optimizer'] != 'AdamW':
        raise ValueError('This family uses CE and AdamW explicitly; never silently reuse focal/RMSprop')
    if config['class_weights'] not in ('none', 'inverse_frequency'):
        raise ValueError('Invalid class weight policy')
    if config['amp']:
        raise ValueError('This release uses FP32 TBPTT; AMP is not implemented')
    if config['embedding_dim'] != 128 or config['attention_heads'] != 8:
        raise ValueError('Controlled Transformer dim128/heads8')
    if len(config['cnn_channels']) < 1 or config['cnn_kernel'] < 1 or config['cnn_kernel'] % 2 != 1:
        raise ValueError('CNN requires positive channels and an odd kernel')


def contiguous_ids(meta):
    ids, previous, count = [], None, 0
    for row in meta.itertuples():
        if previous is None or any(getattr(row, key) != getattr(previous, key) for key in
                ['record_id', 'patient_group_id', 'split', 'continuity_segment_id']) or \
                row.original_annotation_order != previous.original_annotation_order + 1 or \
                row.original_beat_order != previous.original_beat_order + 1:
            count += 1
        ids.append(f'{row.split}:{row.record_id}:session{count:07d}')
        previous = row
    return ids


def session_plan(meta, config):
    """Labels are consulted ONLY here to find first K normal beats, for every model."""
    meta = meta.copy().reset_index(drop=True)
    meta['session_id'] = contiguous_ids(meta)
    if 'rr_previous_seconds' in meta and 'legacy_rr_previous_seconds' not in meta:
        meta['legacy_rr_previous_seconds']=meta.rr_previous_seconds
    meta['rr_previous_seconds'] = 0.0  # missing predecessor sentinel, never an evaluated current beat
    meta['rr_reference_beat_id']=''
    meta['rr_previous_missing']=True
    meta['evaluation_eligible'] = False
    meta['exclusion_reason'] = ''
    sessions = []
    last_progress=time.monotonic()
    k, length = config['normal_init_beats'], config['window_size']
    for sid, group in meta.groupby('session_id', sort=False):
        if time.monotonic()-last_progress>=15:
            log(f'Session planning: {len(sessions)} completed / {len(meta)} cached beats; current={sid}')
            last_progress=time.monotonic()
        indices = group.index.to_numpy()
        peaks = group.rpeak_sample.to_numpy(dtype=np.int64)
        fs = float(group.sampling_rate.iloc[0])
        if len(peaks) > 1 and not np.all(np.diff(peaks) > 0):
            raise ValueError('Non-increasing original R peaks')
        rr = np.r_[0., np.diff(peaks) / fs]
        meta.loc[indices, 'rr_previous_seconds'] = rr
        if len(indices)>1:
            meta.loc[indices[1:],'rr_reference_beat_id']=group.beat_id.iloc[:-1].tolist()
            meta.loc[indices[1:],'rr_previous_missing']=False
        labels = group.aami_class.tolist()
        start = next((i for i in range(len(labels)-k+1) if labels[i:i+k] == ['N'] * k), None)
        reason = ''
        normal_rr = None
        if start is None:
            reason = 'no_consecutive_normal_initialization'
        else:
            normal_intervals = rr[start+1:start+k]  # only RR between the K normal beats
            if not len(normal_intervals) or not np.isfinite(normal_intervals).all() or (normal_intervals <= 0).any():
                reason = 'normal_RR_not_estimable'
            else:
                normal_rr = float(normal_intervals.mean())
        first = max(start+k, start+length-1) if start is not None else len(group)
        if not reason and first >= len(group):
            reason = 'no_post_initialization_full_window'
        info = dict(session_id=sid, record_id=str(group.record_id.iloc[0]), patient_group_id=str(group.patient_group_id.iloc[0]),
                    split=group.split.iloc[0], start_index=int(indices[0]), stop_index=int(indices[-1]+1),
                    source_beats=len(group), initialized=not bool(reason), exclusion_reason=reason,
                    normal_rr_mean=normal_rr, init_indices=[], prediction_indices=[])
        if reason:
            meta.loc[indices, 'exclusion_reason'] = reason
        else:
            info['init_indices'] = indices[start:start+k].astype(int).tolist()
            info['prediction_indices'] = indices[first:].astype(int).tolist()
            meta.loc[indices[:start], 'exclusion_reason'] = 'before_oracle_initialization'
            meta.loc[indices[start:start+k], 'exclusion_reason'] = 'oracle_initialization'
            meta.loc[indices[start+k:first], 'exclusion_reason'] = 'window_warmup'
            meta.loc[indices[first:], 'evaluation_eligible'] = True
            for index in info['prediction_indices']:
                window = meta.iloc[index-length+1:index+1]
                if window.session_id.nunique() != 1 or index-length+1 < indices[start]:
                    raise ValueError('Window crosses session or precedes oracle initialization')
        sessions.append(info)
    return meta, sessions


def verify_cache(cache):
    cache = Path(cache)
    complete = read_json(cache/'COMPLETE.json')
    if complete.get('status') != 'PASS':
        raise ValueError('Wave cache incomplete')
    for name, expected in complete['hashes'].items():
        if sha(cache/name) != expected:
            raise ValueError('Changed source cache: ' + str(cache/name))
    return complete


def causal_crop(signal, rpeak, segment_start, interval_start, interval_end):
    start, end = int(rpeak)-279, int(rpeak)+1
    if start < max(int(segment_start), int(interval_start)) or end > int(interval_end):
        return None
    wave = np.asarray(signal[start-interval_start:end-interval_start], dtype='float32')
    if wave.shape != (280,) or not np.isfinite(wave).all():
        raise ValueError('Invalid causal crop')
    return wave


def prepare_split(frame, raw, source_cache, output, config):
    output = Path(output)
    signature = digest(dict(config=config, original_rows=frame.to_dict('records')))
    if (output/'COMPLETE.json').exists():
        complete = verify_cache(output)
        if complete['signature'] != signature:
            raise ValueError('Prepared inputs differ; create a new run')
        reference = read_json(output/'source_reference.json')
        if reference.get('cache'):
            if sha(Path(reference['cache'])/'COMPLETE.json') != reference['cache_complete_sha256']:
                raise ValueError('External waveform cache changed')
            verify_cache(reference['cache'])
        return read_json(output/'coverage.json')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Partial prepared inputs preserved. Use a new run or restore from a verified complete copy: '+str(output))
    output.mkdir(parents=True, exist_ok=True)
    policy = config['input_policy']
    failures = []
    if policy == 'offline_legacy_tend':
        cache = Path(source_cache)
        verify_cache(cache)
        meta = legacy.read_frame(cache/'input_manifest.csv').reset_index(drop=True)
        original = frame.set_index('beat_id')
        for col in ['record_id', 'patient_group_id', 'rpeak_sample', 'aami_class', 'original_annotation_order', 'original_beat_order', 'split']:
            if meta[col].tolist() != original.loc[meta.beat_id, col].tolist():
                raise ValueError('Existing waveform cache differs from original split: '+col)
        meta['wave_index'] = np.arange(len(meta))
        wave_path = cache/'waves.npy'
        reference = dict(cache=str(cache.resolve()), cache_complete_sha256=sha(cache/'COMPLETE.json'),
                         waves_path=str(wave_path.resolve()), waves_sha256=sha(wave_path), input_policy=policy,
                         strict_causal=False, warning='Next-Rpeak T-end search and bidirectional smoothing use lookahead')
        for row in frame[~frame.beat_id.isin(meta.beat_id)].itertuples():
            failures.append(dict(beat_id=row.beat_id, record_id=row.record_id, patient_group_id=row.patient_group_id,
                                 aami_class=row.aami_class, exclusion_reason='legacy_waveform_failure'))
    elif policy == 'causal_rpeak_280':
        import wfdb
        kept, waves = [], []
        for (record, segment), group in frame.groupby(['record_id', 'continuity_segment_id'], sort=False):
            group = group.sort_values('original_annotation_order')
            log(f'Causal crop {record} segment={segment}')
            lo, hi = int(group.interval_start_sample.iloc[0]), int(group.interval_end_sample_exclusive.iloc[0])
            channel = int(group.signal_channel_index.iloc[0])
            header = wfdb.rdheader(str(Path(raw)/record))
            if header.sig_name[channel] != 'MLII' or header.fs != 360:
                raise ValueError('Source lead/sample rate mismatch')
            signal = wfdb.rdrecord(str(Path(raw)/record), sampfrom=lo, sampto=hi, channels=[channel]).p_signal[:, 0]
            for row in group.itertuples():
                wave = causal_crop(signal, row.rpeak_sample, group.rpeak_sample.iloc[0], lo, hi)
                if wave is None:
                    failures.append(dict(beat_id=row.beat_id, record_id=row.record_id, patient_group_id=row.patient_group_id,
                                         aami_class=row.aami_class, exclusion_reason='past_crop_crosses_session_or_split'))
                    continue
                item = row._asdict(); item.pop('Index', None)
                item.update(wave_index=len(waves), crop_start_sample=int(row.rpeak_sample)-279,
                            crop_end_sample_exclusive=int(row.rpeak_sample)+1)
                waves.append(wave); kept.append(item)
            del signal
        if not kept:
            raise ValueError('No causal crops available')
        meta = pd.DataFrame(kept)
        np.save(output/'waves.npy', np.stack(waves))
        reference = dict(cache=None, waves_path=str((output/'waves.npy').resolve()),
                         waves_sha256=sha(output/'waves.npy'), input_policy=policy, strict_causal=True)
    else:
        raise ValueError('Input-policy decision required; no silent change to existing preprocessing')
    if meta.beat_id.duplicated().any() or not meta.aami_class.isin(CLASSES).all():
        raise ValueError('Duplicate or invalid target')
    if not (meta.crop_start_sample.ge(meta.interval_start_sample) & meta.crop_end_sample_exclusive.le(meta.interval_end_sample_exclusive)).all():
        raise ValueError('ECG crosses split ownership interval')
    # Observation completes at the end of the CURRENT cached beat. No later beat is a model token.
    next_peak={}
    for _,group in frame.groupby(['record_id','continuity_segment_id'],sort=False):
        ordered=group.sort_values('original_annotation_order')
        next_peak.update(zip(ordered.beat_id.iloc[:-1],ordered.rpeak_sample.iloc[1:].astype(int)))
    if policy=='offline_legacy_tend':
        for row in meta.itertuples():
            if row.beat_id not in next_peak or row.crop_end_sample_exclusive>=next_peak[row.beat_id]:
                raise ValueError('Current beat crop reaches next Rpeak or lacks original next-boundary audit')
    meta['observation_end_sample_exclusive']=meta.crop_end_sample_exclusive
    meta['classification_time_seconds']=meta.crop_end_sample_exclusive/meta.sampling_rate
    meta, sessions = session_plan(meta, config)
    meta.to_csv(output/'beats.csv', index=False)
    excluded = meta[~meta.evaluation_eligible][['beat_id', 'record_id', 'patient_group_id', 'aami_class', 'exclusion_reason']]
    excluded = pd.concat([excluded, pd.DataFrame(failures)], ignore_index=True)
    excluded.to_csv(output/'excluded_beats.csv', index=False)
    targets = meta[meta.evaluation_eligible]
    if len(targets)+len(excluded) != len(frame) or set(targets.beat_id) & set(excluded.beat_id):
        raise ValueError('Every original target must be evaluated or excluded exactly once')
    if not len(targets):
        raise ValueError('No evaluable sessions after oracle initialization')
    save_json(output/'sessions.json', sessions)
    save_json(output/'source_reference.json', reference)
    summary = dict(original_targets=len(frame), waveform_valid=len(meta), evaluation_beats=len(targets),
        coverage=len(targets)/len(frame), classes={c:int(targets.aami_class.eq(c).sum()) for c in CLASSES},
        total_sessions=len(sessions), initialized_sessions=sum(s['initialized'] for s in sessions),
        patients=int(meta.patient_group_id.nunique()), initialized_patients=targets.patient_group_id.nunique(),
        excluded_reasons=excluded.exclusion_reason.value_counts().astype(int).to_dict(),
        session_boundaries='record/patient/split/FQ/nonbeat/original-order gap/waveform failure',
        fq_removed_target_count=None, fq_note='F/Q are outside original N/S/V denominator; adjacent targets are never joined.',
        oracle_initialization=True, input_policy=policy, strict_causal=reference['strict_causal'])
    save_json(output/'coverage.json', summary)
    patient_rows=[]
    for patient,group in frame.groupby('patient_group_id'):
        own=meta[meta.patient_group_id.eq(patient)]
        eligible=own[own.evaluation_eligible]
        patient_sessions=[s for s in sessions if s['patient_group_id']==patient]
        patient_rows.append(dict(patient_group_id=patient,original_targets=len(group),waveform_valid=len(own),
            evaluated_beats=len(eligible),coverage=len(eligible)/len(group),sessions=len(patient_sessions),
            initialized_sessions=sum(s['initialized'] for s in patient_sessions),
            **{c+'_support':int(eligible.aami_class.eq(c).sum()) for c in CLASSES}))
    pd.DataFrame(patient_rows).to_csv(output/'patient_coverage.csv',index=False)
    targets[['beat_id', 'record_id', 'patient_group_id', 'rpeak_sample', 'aami_class']].to_csv(output/'evaluation_ids.csv', index=False)
    save_json(output/'COMPLETE.json', dict(status='PASS', signature=signature,
              hashes={p.name:sha(p) for p in output.iterdir() if p.is_file()}))
    return summary


class SplitData:
    def __init__(self, folder, verify=True):
        self.folder = Path(folder)
        if verify:
            verify_cache(folder)
        self.meta = legacy.read_frame(self.folder/'beats.csv')
        self.meta['evaluation_eligible'] = self.meta.evaluation_eligible.astype(str).str.lower().eq('true')
        self.sessions = read_json(self.folder/'sessions.json')
        self.reference = read_json(self.folder/'source_reference.json')
        self.waves = np.load(self.reference['waves_path'], mmap_mode='r')
        if tuple(self.waves.shape[1:]) != (280,) or len(self.waves) <= int(self.meta.wave_index.max()):
            raise ValueError('Waveform shape/index mismatch')
        self.labels = self.meta.aami_class.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)

    def wave(self, indices):
        return np.array(self.waves[self.meta.iloc[list(indices)].wave_index.to_numpy(dtype=int)], copy=True)

    def close(self):
        if getattr(self, 'waves', None) is not None:
            self.waves._mmap.close()
            self.waves = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def prepare_project(project, phase1, raw, root, config, baseline=None):
    validate_config(config)
    if config['input_policy'] is None:
        raise ValueError('Choose --input-policy causal_rpeak_280 or offline_legacy_tend before preparing actual datasets')
    audit, frames = legacy.preflight(phase1, raw, Path(root)/'reports'/'split_audit.json')
    common=legacy.read_frame(Path(phase1)/'common'/'beat_manifest.csv')
    save_json(Path(root)/'reports'/'adaptive_split_checks.json',audit_split_frames(frames,common))
    roots = [Path(baseline)] if baseline else sorted((Path(project)/'ecg_comparative_research'/'baselines').glob('xia2023_cnn_transformer*'))
    summary = {}
    for key in ['A', 'B']:
        summary[key] = {}
        for split in ['train', 'validation', 'test']:
            log(f'Prepare sessions: Dataset {key} {split}')
            frame = frames[key][split]
            cache = None
            if config['input_policy'] == 'offline_legacy_tend':
                matches = []
                for candidate in roots:
                    path = candidate/'cache'/key/split
                    if not (path/'COMPLETE.json').exists():
                        continue
                    expected = digest(dict(manifest_signature=audit['manifest_signature'],
                        preprocessing=read_json(candidate/'config.json')['preprocessing'],
                        version=legacy.PREPROCESS_VERSION, split=split, records=sorted(frame.record_id.unique())))
                    if read_json(path/'COMPLETE.json').get('signature') == expected:
                        matches.append(path)
                if not matches:
                    raise FileNotFoundError(f'No matching existing verified T-end cache for {key}/{split}; explicit causal policy or correct --baseline required')
                cache = matches[0]
            summary[key][split] = prepare_split(frame, raw, cache, Path(root)/'inputs'/key/split, config)
    # Full original audit again: source/split edits while preparing are detected.
    after, _ = legacy.preflight(phase1, raw)
    if audit['manifest_signature'] != after['manifest_signature']:
        raise ValueError('Original manifests changed during preparation')
    save_json(Path(root)/'reports'/'input_coverage.json', summary)
    return summary
