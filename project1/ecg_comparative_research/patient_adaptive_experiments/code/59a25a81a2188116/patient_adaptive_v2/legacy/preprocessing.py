"""Read-only Phase 1 gate and split-local T-end preprocessing."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import wfdb
from scipy.ndimage import gaussian_filter1d
from .utils import CLASSES, DATASETS, DS1, DS2, sha, digest, save_json, read_json, validate_config

REQUIRED = ['record_id','patient_group_id','beat_id','rpeak_sample','original_annotation',
            'aami_class','original_annotation_order','original_beat_order','continuity_segment_id',
            'signal_lead','signal_channel_index','sampling_rate','interval_start_sample',
            'interval_end_sample_exclusive','split']
MAP = {s: c for c, symbols in {'N':'NLRej','S':'AaJS','V':'VE'}.items() for s in symbols}
PREPROCESS_VERSION = 'tangent_tend_v1'


def read_frame(path):
    return pd.read_csv(path, dtype={'record_id':str,'patient_group_id':str,'beat_id':str}, keep_default_na=False)


def locate_phase1(project, explicit=None):
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root/'COMPLETE.json').is_file():
            raise FileNotFoundError(f'Phase 1 COMPLETE.json missing: {root}')
        return root
    project = Path(project).resolve()
    candidates = [project/'ecg_comparative_research']
    candidates += sorted((project/'results').glob('ecg_datasets*')) if (project/'results').is_dir() else []
    found = [p for p in candidates if (p/'COMPLETE.json').is_file() and (p/'datasets'/'A_intra_patient'/'train.csv').is_file()]
    if len(found) != 1:
        raise RuntimeError(f'Set PHASE1_DIR explicitly. Completed dataset candidates: {found}')
    return found[0]


def preflight(phase1, raw, report=None):
    phase1, raw = Path(phase1).resolve(), Path(raw).resolve()
    complete = read_json(phase1/'COMPLETE.json')
    validation = read_json(phase1/'reports'/'validation.json')
    if complete.get('status') != 'PASS' or validation.get('status') != 'PASS':
        raise ValueError('Phase 1 completion/validation did not PASS')
    if not validation.get('checks') or not all(c.get('passed') is True for c in validation['checks']):
        raise ValueError('Phase 1 individual validation checks did not PASS')
    artifacts = read_json(phase1/'artifact_hashes.json')
    if sha(phase1/'artifact_hashes.json') != complete['artifact_hashes_sha256']:
        raise ValueError('Phase 1 artifact inventory changed')
    for relative, expected in artifacts.items():
        path = (phase1/relative).resolve()
        if phase1 not in path.parents or sha(path) != expected:
            raise ValueError(f'Phase 1 artifact changed/unsafe: {relative}')
    source_file = phase1/'common'/'source_hashes.json'
    if not source_file.exists():
        source_file = phase1/'common'/'source_file_hashes.json'
    sources = read_json(source_file)
    if len(sources) != 144:
        raise ValueError('Expected hashes for 48 x 3 source files')
    for row in sources:
        name = row.get('file', row.get('relative_path'))
        if Path(name).name != name or sha(raw/name) != row['sha256']:
            raise ValueError(f'Original raw source changed/missing: {name}')
    common = read_frame(phase1/'common'/'beat_manifest.csv')
    if common.beat_id.duplicated().any() or common.duplicated(['record_id','rpeak_sample']).any():
        raise ValueError('Common manifest duplicate beat')
    common_lookup = common.set_index('beat_id')
    sets, statistics = {}, []
    for key, name in DATASETS.items():
        frames = {}
        for split in ['train','validation','test']:
            path = phase1/'datasets'/name/f'{split}.csv'
            f = read_frame(path)
            missing = set(REQUIRED)-set(f.columns)
            if missing or f.empty:
                raise ValueError(f'{name}/{split}: missing columns {missing} or empty manifest')
            if not f.split.eq(split).all() or not f.aami_class.isin(CLASSES).all():
                raise ValueError('Invalid split/class field')
            if not f.signal_lead.eq('MLII').all() or not f.sampling_rate.eq(360).all():
                raise ValueError('Expected fixed Phase 1 MLII/360Hz policy')
            if f.beat_id.duplicated().any() or f.duplicated(['record_id','rpeak_sample']).any():
                raise ValueError('Duplicate target IDs/positions')
            if not f.original_annotation.map(MAP).eq(f.aami_class).all():
                raise ValueError('Annotation/class mismatch or non-beat target')
            original = common_lookup.loc[f.beat_id]
            for column in ['record_id','patient_group_id','rpeak_sample','original_annotation','aami_class',
                           'original_annotation_order','original_beat_order','signal_channel_index']:
                if f[column].tolist() != original[column].tolist():
                    raise ValueError(f'Split/common original row mismatch: {column}')
            if not (f.rpeak_sample.ge(f.interval_start_sample) & f.rpeak_sample.lt(f.interval_end_sample_exclusive)).all():
                raise ValueError('Target outside owned raw interval')
            for _, group in f.groupby(['record_id','continuity_segment_id'], sort=False):
                group = group.sort_values('original_annotation_order')
                if (group.continuity_segment_id.eq('').any() or
                    not np.all(np.diff(group.original_annotation_order) == 1) or
                    not np.all(np.diff(group.original_beat_order) == 1)):
                    raise ValueError('Source continuity bridges an omitted beat/event')
            frames[split] = f
            statistics.append(dict(dataset=key,split=split,patients=f.patient_group_id.nunique(),
                records=f.record_id.nunique(),total=len(f),**{c:int(f.aami_class.eq(c).sum()) for c in CLASSES}))
        for s1, s2 in [('train','validation'),('train','test'),('validation','test')]:
            if set(frames[s1].beat_id) & set(frames[s2].beat_id):
                raise ValueError('Beat overlap across splits')
            if key == 'B' and set(frames[s1].patient_group_id) & set(frames[s2].patient_group_id):
                raise ValueError('B patient overlap')
        if key == 'B':
            if set(frames['test'].record_id) != DS2:
                raise ValueError('B Test must equal fixed DS2 records')
            candidates = set(frames['train'].record_id) | set(frames['validation'].record_id)
            if candidates != DS1-{'201'} or '201' in set(pd.concat(frames.values()).record_id):
                raise ValueError('B DS1/201 exclusion mismatch')
            if set(frames['validation'].aami_class) != set(CLASSES):
                raise ValueError('B validation lacks one or more classes')
        else:
            owners = pd.concat(frames.values()).drop_duplicates(['record_id','split','interval_start_sample','interval_end_sample_exclusive'])
            for _, g in owners.groupby('record_id'):
                if len(g) != 3:
                    raise ValueError('A requires one owned interval per split per record')
                g = g.sort_values('interval_start_sample')
                if not np.all(g.interval_start_sample.to_numpy()[1:] >= g.interval_end_sample_exclusive.to_numpy()[:-1]):
                    raise ValueError('A raw signal ownership overlap')
        sets[key] = frames
    coupled = common[common.record_id.isin(['201','202'])]
    if coupled.patient_group_id.nunique() != 1:
        raise ValueError('201/202 same-patient mapping lost')
    signature = digest({'artifacts':artifacts,'source_hashes':sources})
    result = dict(status='PASS',phase1_dir=str(phase1),raw_dir=str(raw),manifest_signature=signature,
                  split_statistics=statistics,source_files_verified=len(sources),read_only=True)
    if report:
        save_json(report,result)
    return result, sets


def t_end(signal, r, next_r, fs, config):
    """Prespecified tangent T-end heuristic, NOT an algorithm attributed to Xia."""
    start = r + int(config['t_search_start_seconds']*fs)
    stop = min(r+int(config['t_search_max_seconds']*fs),
               r+int(config['t_search_rr_fraction']*(next_r-r)), next_r-int(.04*fs))
    if start < 0 or stop > len(signal) or stop-start < 8:
        return None, 't_search_too_short'
    search = signal[start:stop]
    baseline = float(np.median(search[-max(3,int(.03*fs)):]))
    centered = search-baseline
    peak = int(np.argmax(np.abs(centered)))
    amplitude = float(abs(centered[peak]))
    if amplitude < config['t_min_amplitude_mV']:
        return None, 't_amplitude_below_threshold'
    polarity = 1. if centered[peak] >= 0 else -1.
    oriented = centered*polarity
    gradient = np.gradient(oriented)
    lo = peak+max(1,int(.01*fs))
    hi = len(search)-1
    if lo >= hi:
        return None, 't_peak_near_search_end'
    slope_index = lo + int(np.argmin(gradient[lo:hi]))
    slope = float(gradient[slope_index])
    if slope >= -1e-8:
        return None, 't_no_descending_tangent'
    end = start+int(round(slope_index-oriented[slope_index]/slope))
    if not start+peak < end < stop or not r < end < next_r:
        return None, 't_tangent_intersection_out_of_range'
    return end, ''


def make_windows(meta, length=15, stride=3, evaluation=False):
    windows = []
    for _, group in meta.groupby('processed_segment_id', sort=False):
        indices = group.index.to_numpy(dtype=np.int64)
        n = len(indices)
        if evaluation:
            starts = range(0,n,length)
        else:
            starts = list(range(0,max(n-length+1,1),stride))
            if starts[-1]+length < n:
                starts.append(starts[-1]+stride)
        for start in starts:
            window = np.full(length,-1,dtype=np.int64)
            part = indices[start:start+length]
            window[:len(part)] = part
            if len(part):
                windows.append(window)
    if not windows:
        raise ValueError('No windows after preprocessing')
    array = np.stack(windows)
    if evaluation:
        counts = np.bincount(array[array>=0],minlength=len(meta))
        if not np.all(counts==1):
            raise ValueError('Evaluation does not cover each valid original beat exactly once')
    return array


def prepare_split(frame, raw, cache, preprocess_config, manifest_signature):
    cache = Path(cache)
    signature = digest(dict(manifest_signature=manifest_signature,preprocessing=preprocess_config,
                            version=PREPROCESS_VERSION,split=frame.split.iloc[0],records=sorted(frame.record_id.unique())))
    if (cache/'COMPLETE.json').exists():
        state = read_json(cache/'COMPLETE.json')
        if state['signature'] != signature:
            raise ValueError('Preprocessing cache differs; use a new baseline folder')
        for relative, expected in state['hashes'].items():
            if sha(cache/relative) != expected:
                raise ValueError(f'Changed cached input: {relative}')
        return read_json(cache/'summary.json')
    if cache.exists() and any(cache.iterdir()):
        raise FileExistsError(f'Partial cache preserved: {cache}. Use a new baseline folder.')
    cache.mkdir(parents=True,exist_ok=True)
    waveforms, intervals, valid_rows, failures = [], [], [], []
    for (record, split), owned in frame.groupby(['record_id','split'],sort=True):
        print(f'[preprocess {cache.parent.name}/{split}] {record}',flush=True)
        lo, hi = int(owned.interval_start_sample.iloc[0]), int(owned.interval_end_sample_exclusive.iloc[0])
        if owned.interval_start_sample.nunique()!=1 or owned.interval_end_sample_exclusive.nunique()!=1:
            raise ValueError('Multiple ownership intervals per record/split')
        channel = int(owned.signal_channel_index.iloc[0])
        head = wfdb.rdheader(str(Path(raw)/record))
        if head.sig_name[channel] != 'MLII' or head.fs != 360 or not 0 <= lo < hi <= head.sig_len:
            raise ValueError('Raw lead/rate/ownership differs from manifest')
        # Never read/delineate beyond this split's owned signal interval.
        waveform = wfdb.rdrecord(str(Path(raw)/record),sampfrom=lo,sampto=hi,channels=[channel]).p_signal[:,0]
        if not np.isfinite(waveform).all():
            raise ValueError(f'Nonfinite source signal {record}/{split}')
        detection = gaussian_filter1d(waveform, sigma=preprocess_config['detection_smoothing_seconds']*head.fs, mode='nearest')
        for segment, group in owned.groupby('continuity_segment_id',sort=False):
            group = group.sort_values('original_annotation_order').reset_index(drop=True)
            ends = []
            for j, row in group.iterrows():
                if j == len(group)-1:
                    ends.append((None,'no_next_beat_in_same_source_segment'))
                else:
                    ends.append(t_end(detection,int(row.rpeak_sample)-lo,
                                      int(group.iloc[j+1].rpeak_sample)-lo,head.fs,preprocess_config))
            for j, row in group.iterrows():
                reason = ''
                if j == 0:
                    reason = 'no_previous_beat_in_same_source_segment'
                elif ends[j-1][0] is None:
                    reason = 'previous_'+ends[j-1][1]
                elif ends[j][0] is None:
                    reason = ends[j][1]
                if not reason:
                    start,end = ends[j-1][0],ends[j][0]
                    peak = int(row.rpeak_sample)-lo
                    rr = (int(row.rpeak_sample)-int(group.iloc[j-1].rpeak_sample))/head.fs
                    if not 0<=start<peak<end<=len(waveform) or end-start<4 or rr<=0:
                        reason = 'invalid_Tend_crop_or_RR'
                if reason:
                    failures.append(dict(beat_id=row.beat_id,record_id=record,split=split,aami_class=row.aami_class,
                                         original_annotation_order=int(row.original_annotation_order),reason=reason))
                    continue
                crop = waveform[start:end]
                wave = np.interp(np.linspace(0,len(crop)-1,280),np.arange(len(crop)),crop).astype('float32')
                info = row.to_dict()
                info.update(crop_start_sample=int(start+lo),crop_end_sample_exclusive=int(end+lo),
                            rr_previous_seconds=float(rr),rr_reference_beat_id=group.iloc[j-1].beat_id)
                valid_rows.append(info); waveforms.append(wave); intervals.append([rr])
    if not valid_rows:
        pd.DataFrame(failures).to_csv(cache/'excluded_preprocessing.csv',index=False)
        raise ValueError('All beats failed T-end extraction; inspect exclusions, do not claim training complete')
    meta = pd.DataFrame(valid_rows).reset_index(drop=True)
    # Missing delineations create new breaks; NEVER join across removed valid targets.
    segments=[]; previous=None; number=0
    for row in meta.itertuples():
        if previous is None or row.record_id!=previous.record_id or row.continuity_segment_id!=previous.continuity_segment_id or row.original_annotation_order!=previous.original_annotation_order+1 or row.original_beat_order!=previous.original_beat_order+1:
            number+=1
        segments.append(f'processed:{number:06d}')
        previous=row
    meta['processed_segment_id']=segments
    labels=meta.aami_class.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
    windows=make_windows(meta,length=15,stride=3,evaluation=frame.split.iloc[0]!='train')
    np.save(cache/'waves.npy',np.stack(waveforms))
    np.save(cache/'rr.npy',np.asarray(intervals,dtype='float32'))
    np.save(cache/'labels.npy',labels)
    np.save(cache/'windows.npy',windows)
    meta.to_csv(cache/'input_manifest.csv',index=False,lineterminator='\n')
    excluded=pd.DataFrame(failures,columns=['beat_id','record_id','split','aami_class','original_annotation_order','reason'])
    excluded.to_csv(cache/'excluded_preprocessing.csv',index=False)
    # Account for every unchanged Phase 1 target exactly once.
    if set(meta.beat_id)&set(excluded.beat_id) or set(meta.beat_id)|set(excluded.beat_id)!=set(frame.beat_id) or len(meta)+len(excluded)!=len(frame):
        raise ValueError('Preprocessing original target accounting failed')
    for window in windows:
        sub=meta.iloc[window[window>=0]]
        if sub.processed_segment_id.nunique()!=1 or sub.record_id.nunique()!=1 or sub.split.nunique()!=1 or not np.all(np.diff(sub.original_annotation_order)==1):
            raise ValueError('Window crosses split/record/excluded original beat')
    if not (meta.crop_start_sample.ge(meta.interval_start_sample)&meta.crop_end_sample_exclusive.le(meta.interval_end_sample_exclusive)).all():
        raise ValueError('Preprocessed crop crosses signal ownership')
    summary=dict(phase1_target_beats=len(frame),valid_unique_beats=len(meta),excluded_beats=len(excluded),
        coverage=len(meta)/len(frame),sequence_windows=len(windows),token_exposures=int((windows>=0).sum()),
        padding_slots=int((windows<0).sum()),class_counts={c:int(meta.aami_class.eq(c).sum()) for c in CLASSES},
        exclusion_reasons={str(k):int(v) for k,v in excluded.reason.value_counts().items()},
        evaluation_once_per_original_beat=frame.split.iloc[0]!='train',status='PASS')
    save_json(cache/'summary.json',summary)
    hashes={p.name:sha(p) for p in sorted(cache.iterdir()) if p.is_file()}
    save_json(cache/'COMPLETE.json',dict(signature=signature,hashes=hashes,status='PASS'))
    return summary


def prepare_all(phase1,raw,baseline,config):
    validate_config(config)
    baseline=Path(baseline)
    # Revalidate original source/manifests even when cached inputs already exist.
    audit,sets=preflight(phase1,raw,baseline/'reports'/'preflight.json')
    summary={}
    for key in ['A','B']:
        summary[key]={}
        for split in ['train','validation','test']:
            cache=baseline/'cache'/key/split
            summary[key][split]=prepare_split(sets[key][split],raw,cache,config['preprocessing'],audit['manifest_signature'])
            if split in {'train','validation'} and any(summary[key][split]['class_counts'][c]==0 for c in CLASSES):
                raise ValueError(f'{key}/{split}: a class is absent after T-end preprocessing. Inspect exclusions; do not train.')
    # Detect any concurrent edits while raw signals were being read.
    after,_=preflight(phase1,raw)
    if after['manifest_signature']!=audit['manifest_signature']:
        raise ValueError('Phase 1 changed during preprocessing')
    save_json(baseline/'reports'/'preprocessing_summary.json',summary)
    return audit,summary
