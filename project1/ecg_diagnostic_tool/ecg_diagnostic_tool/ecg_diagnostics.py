"""Read-only DS2 inference and preprocessing diagnostics. No training entry point."""
from __future__ import annotations
import argparse,contextlib,csv,hashlib,json,math,os,shutil,time,zipfile
from collections import OrderedDict
from dataclasses import asdict,dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import wfdb
from PIL import Image
from sklearn.metrics import accuracy_score,confusion_matrix,precision_recall_fscore_support,f1_score
from ecg_frozen_runtime import prepare_runtime,SOURCE_MANIFEST

CLASSES=['N','S','V']
TYPES=[a+'_correct' if a==b else a+'_to_'+b for a in CLASSES for b in CLASSES]
SCHEMA_VERSION='ecg-diagnostics-v1'

@dataclass
class DiagnosticOptions:
    dpi:int=130
    preview_limit:int=12
    progress_every:int=100
    wide_before_sec:float=1.0
    wide_after_sec:float=1.0
    edge_window_sec:float=0.035
    outside_extension_sec:float=0.20
    neighbor_near_sec:float=0.06
    boundary_derivative_ratio:float=2.0
    boundary_range_ratio:float=0.25
    outside_range_ratio:float=0.25
    distortion_nrmse:float=0.03
    distortion_correlation:float=0.98
    rr_relative_low:float=0.65
    rr_relative_high:float=1.50
    low_confidence:float=0.60
    high_confidence:float=0.90
    raw_record_cache:int=2
    strict_reference:bool=True

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def jsonable(value):
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(np.floating,float)):return float(value) if np.isfinite(value) else None
    if isinstance(value,np.ndarray):return jsonable(value.tolist())
    if isinstance(value,Path):return str(value)
    return value

def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(jsonable(data),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)

def write_csv(path,frame):
    path=Path(path);temp=path.with_name(path.name+'.tmp');frame.to_csv(temp,index=False);temp.replace(path)

def metric_tables(frame):
    y=frame.true_class.to_numpy();p=frame.predicted_class.to_numpy()
    cm=confusion_matrix(y,p,labels=CLASSES)
    precision,recall,f1,support=precision_recall_fscore_support(y,p,labels=CLASSES,zero_division=0)
    metrics=dict(accuracy=float(accuracy_score(y,p)),macro_precision=float(precision.mean()),
                 macro_recall=float(recall.mean()),macro_f1=float(f1.mean()),
                 weighted_f1=float(f1_score(y,p,labels=CLASSES,average='weighted',zero_division=0)),
                 test_samples=len(frame),test_support=dict(zip(CLASSES,support.astype(int).tolist())))
    table=pd.DataFrame({'Class':CLASSES,'Support':support,'Precision':precision,'Recall':recall,'F1':f1})
    table.loc[table.Support.eq(0),['Precision','Recall','F1']]=np.nan
    table.loc[cm.sum(axis=0)==0,'Precision']=np.nan
    return metrics,table,cm

def list_checkpoints(project):
    rows=[]
    for path in sorted((Path(project)/'results').rglob('experiment_configuration.json')):
        if 'ecg_diagnostic_results' in path.parts:continue
        try:
            cfg=json.loads(path.read_text(encoding='utf-8'))
            saved_metrics=json.loads((path.parent/'final_metrics.json').read_text(encoding='utf-8')) if (path.parent/'final_metrics.json').is_file() else {}
            for checkpoint in sorted(path.parent.glob('*.pth')):
                details={}
                try:
                    data=torch.load(checkpoint,map_location='cpu',weights_only=True)
                    details=dict(checkpoint_epoch=data.get('epoch'),validation_macro_f1=data.get('validation_macro_f1'),
                                 checkpoint_config_signature=data.get('config_signature'))
                except Exception as exc:details={'checkpoint_read_error':str(exc)}
                rows.append(dict(run_dir=str(path.parent),checkpoint=str(checkpoint),
                    architecture=cfg.get('architecture'),rr_dim=cfg.get('settings',{}).get('rr_dim'),
                    experiment=cfg.get('experiment_name'),
                    saved_metrics=(path.parent/'final_metrics.json').is_file(),
                    saved_best_epoch=saved_metrics.get('best_epoch'),seed=cfg.get('settings',{}).get('seed'),
                    validation_records=','.join(cfg.get('split',{}).get('records',{}).get('validation',[])),
                    config_signature=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),**details))
        except (OSError,ValueError):continue
    return pd.DataFrame(rows,columns=['run_dir','checkpoint','architecture','rr_dim','experiment','saved_metrics',
                                     'saved_best_epoch','checkpoint_epoch','validation_macro_f1','seed',
                                     'validation_records','config_signature','checkpoint_config_signature','checkpoint_read_error'])

def choose_checkpoint(project,run_dir=None,checkpoint=None):
    if checkpoint:
        ckpt=Path(checkpoint).expanduser().resolve()
        run=Path(run_dir).expanduser().resolve() if run_dir else ckpt.parent
    elif run_dir:
        run=Path(run_dir).expanduser().resolve()
        found=sorted(run.glob('*.pth'))
        if len(found)!=1:
            print(pd.DataFrame({'checkpoint':[str(p) for p in found]}).to_string(index=False))
            raise ValueError('체크포인트가 여러 개이거나 없습니다. checkpoint 경로를 지정하세요.')
        ckpt=found[0]
    else:
        listing=list_checkpoints(project)
        eligible=listing[(listing.architecture=='sixvector_concat_relative_rr') & (listing.rr_dim==4)]
        if len(eligible)!=1:
            print(listing.to_string(index=False))
            raise ValueError('상대 RR 체크포인트를 유일하게 확정할 수 없습니다. run_dir/checkpoint를 지정하세요.')
        ckpt=Path(eligible.iloc[0].checkpoint);run=Path(eligible.iloc[0].run_dir)
    for p in [ckpt,run/'experiment_configuration.json',run/'normalization.json',run/'class_distribution.csv']:
        if not p.is_file():raise FileNotFoundError(p)
    return run,ckpt

def png_valid(path,sample_id=None,fingerprint=None):
    try:
        with Image.open(path) as im:
            if im.format!='PNG':return False
            if sample_id is not None and im.info.get('SampleID')!=sample_id:return False
            if fingerprint is not None and im.info.get('DiagnosticFingerprint')!=fingerprint:return False
            im.verify()
        return True
    except (OSError,ValueError,SyntaxError):return False

def state_digest(model):
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class DiagnosticSession:
    def __init__(self,project_root,run_dir=None,checkpoint=None,output_dir=None,device=None,options=None):
        self.project=Path(project_root).expanduser().resolve()
        self.requested_run=run_dir;self.requested_checkpoint=checkpoint;self.requested_output=output_dir
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.options=options or DiagnosticOptions();self.raw_cache=OrderedDict()
        self.ns=None;self.predictions=None;self.diagnostics=None;self.audit_rows=[]
        if min(self.options.dpi,self.options.progress_every,self.options.preview_limit,self.options.raw_record_cache)<=0:
            raise ValueError('DPI/progress/preview/cache must be positive.')

    def prepare(self):
        if self.ns is not None:return self
        self.run,self.checkpoint=choose_checkpoint(self.project,self.requested_run,self.requested_checkpoint)
        self.config=json.loads((self.run/'experiment_configuration.json').read_text(encoding='utf-8'))
        self.signature=hashlib.sha256(json.dumps(self.config,sort_keys=True).encode()).hexdigest()
        self.output=Path(self.requested_output).expanduser().resolve() if self.requested_output else (
            self.project/'ecg_diagnostic_results'/self.run.name)
        if self.output==self.run or self.run in self.output.parents:
            raise ValueError('기존 실험 폴더 밖의 별도 output_dir을 지정하세요.')
        self.output.mkdir(parents=True,exist_ok=True)
        for typ in TYPES:(self.output/'individual_png'/typ).mkdir(parents=True,exist_ok=True)
        for name in ['waveform_comparisons','rr_analysis','confidence_analysis','preprocessing_analysis','confusion_matrix']:
            (self.output/'comparison_png'/name).mkdir(parents=True,exist_ok=True)
        (self.output/'report').mkdir(exist_ok=True)
        paths=[self.checkpoint,self.run/'experiment_configuration.json',self.run/'normalization.json',self.run/'class_distribution.csv']
        self.signal_lengths={}
        processed=self.project/'data/processed'
        paths += [processed/Path(self.config[k]).name for k in ['processed_npz','metadata_csv']]
        raw=self.project/'data/mitdb'
        paths += sorted(raw.glob('*.hea'))+sorted(raw.glob('*.atr'))
        for rec in self.config['split']['records']['test']:
            header=wfdb.rdheader(str(raw/rec))
            self.signal_lengths[str(rec)]=int(header.sig_len)
            paths.extend(raw/name for name in set(header.file_name))
        paths += [self.run/n for n in ['final_metrics.json','classification_report.csv','test_predictions.csv'] if (self.run/n).is_file()]
        self.source_hashes={str(p):sha256(p) for p in sorted(set(paths))}
        provenance=dict(schema=SCHEMA_VERSION,checkpoint=str(self.checkpoint),config_signature=self.signature,
                        source_hashes=self.source_hashes,source_manifest=SOURCE_MANIFEST,options=asdict(self.options),
                        tool_code_sha256={n:sha256(Path(__file__).parent/n) for n in ['ecg_diagnostics.py','ecg_diagnostic_plots.py','ecg_frozen_runtime.py']},
                        device=str(self.device),torch=str(torch.__version__),
                        cuda_version=torch.version.cuda,cudnn_version=torch.backends.cudnn.version(),
                        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
        self.fingerprint=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
        manifest=self.output/'report/analysis_metadata.json'
        if manifest.is_file():
            old=json.loads(manifest.read_text(encoding='utf-8'))
            if old['fingerprint']!=self.fingerprint:
                raise ValueError('출력 폴더의 체크포인트/입력/DPI/태그 설정이 다릅니다. 새 output_dir을 사용하세요.')
        self.metadata=dict(provenance,fingerprint=self.fingerprint,training_performed=False,
                           inference_population='DS2 test centers only',tags_are_exploratory=True)
        write_json(manifest,self.metadata)
        self.ns=prepare_runtime(self.project,self.run,self.output/'runtime_cache',self.device)
        self.ns['diagnostic_fingerprint']=self.fingerprint
        checkpoint=torch.load(self.checkpoint,map_location=self.device,weights_only=True)
        if checkpoint['config_signature']!=self.signature or checkpoint['active_classes']!=CLASSES:
            raise ValueError('Checkpoint/config signature or class order mismatch.')
        self.model=self.ns['model'];self.model.load_state_dict(checkpoint['state_dict'],strict=True)
        self.model.eval();self.model.requires_grad_(False)
        self.model_digest=state_digest(self.model)
        self.dataset=self.ns['test_loader'].dataset
        self.metadata.update(best_epoch=int(checkpoint['epoch']),model_state_sha256=self.model_digest,
                             test_samples=len(self.dataset),source_code_reused=True)
        write_json(manifest,self.metadata)
        print(f'체크포인트: {self.checkpoint}\nDS2: {len(self.dataset):,} beats | device={self.device}\n출력: {self.output}')
        return self

    def progress(self,stage,done,total,start):
        elapsed=time.perf_counter()-start
        rate=done/max(elapsed,1e-6);remaining=(total-done)/max(rate,1e-9)
        print(f'{stage}: {done:,}/{total:,} ({100*done/max(total,1):.1f}%) | {rate:.2f}/s | ETA {remaining/60:.1f} min',flush=True)

    def infer(self):
        self.prepare()
        cached=self.output/'all_predictions.csv';cache_info=self.output/'report/prediction_cache.json'
        if cached.is_file() and cache_info.is_file():
            info=json.loads(cache_info.read_text())
            if info['fingerprint']==self.fingerprint and info['sha256']==sha256(cached):
                self.predictions=pd.read_csv(cached,dtype={'record_id':str,'patient_group':str,'annotation_symbol':str})
                self._check_prediction_mapping();self.validate_reference();return self.predictions
        rows=[];offset=0;start=time.perf_counter();ns=self.ns
        self.model.eval()
        with torch.no_grad():
            for xb,rr,y in ns['test_loader']:
                xb=xb.to(self.device);rr_device=rr.to(self.device)
                if not torch.isfinite(xb).all() or not torch.isfinite(rr_device).all():raise ValueError('Non-finite model input.')
                logits=self.model(xb,rr_device)
                if not torch.isfinite(logits).all():raise ValueError('Non-finite logits.')
                probabilities=torch.softmax(logits,dim=-1).cpu().numpy()
                labels=logits.argmax(dim=-1).cpu().numpy();rrz=rr.numpy()
                for b in range(len(y)):
                    ordinal=offset+b;target_index=ns['test_ids'][ordinal];window=ns['test_windows'][ordinal]
                    center=int(window[2]);m=ns['meta'].iloc[center];context=ns['meta'].iloc[window]
                    assert int(y[b])==int(ns['targets'].iloc[target_index].label)
                    assert int(ns['centers'][target_index])==center
                    prob=probabilities[b];pred=CLASSES[int(labels[b])];true=m.class5
                    pre=int(m.pre_samples);post=int(m.post_samples);peak=int(m['sample']);fs=float(m.fs)
                    assert pre==90 and post==162 and fs==360
                    context_json=[dict(record_id=str(z.record_id),rpeak_sample=int(z['sample']),
                                       annotation_symbol=z.original_symbol,true_class=z.class5)
                                  for _,z in context.iterrows()]
                    identifier=f'{m.record_id}_{peak}_True{true}_Pred{pred}'
                    typ=true+'_correct' if true==pred else true+'_to_'+pred
                    row=dict(sample_id=identifier,test_index=ordinal,record_id=str(m.record_id),patient_group=m.patient,
                             rpeak_sample=peak,rpeak_time_sec=peak/fs,annotation_symbol=m.original_symbol,
                             true_class=true,predicted_class=pred,prediction_confidence=float(prob.max()),
                             correct=true==pred,incorrect=true!=pred,error_type=typ,
                             crop_start_sample=peak-pre,crop_end_sample_exclusive=peak+post,
                             fs=fs,selected_lead_index=int(m.selected_lead_index),selected_lead_name=m.selected_lead_name,
                             local_RR_reference=float(ns['rr_baseline_all'][center]),
                             local_reference_interval_count=int(ns['rr_baseline_counts'][center]),
                             context_annotations_json=json.dumps(context_json),
                             model_rr_context_zscore_json=json.dumps(rrz[b].tolist()),
                             model_ecg_context_source_rows_json=json.dumps(context.source_row.astype(int).tolist()),
                             png_relative_path=f'individual_png/{typ}/{identifier}.png')
                    length=self.signal_lengths[str(m.record_id)]
                    row.update(crop_touches_record_boundary=(peak-pre<=0 or peak+post>=length),
                               wide_window_clipped=(peak-int(self.options.wide_before_sec*fs)<0 or
                                                    peak+int(self.options.wide_after_sec*fs)>length))
                    for k,c in enumerate(CLASSES):row['probability_'+c]=float(prob[k])
                    for k,name in enumerate(ns['RR_FEATURE_NAMES']):
                        row[name]=float(ns['rr_all'][center,k]);row['model_input_'+name+'_zscore']=float(rrz[b,2,k])
                    rows.append(row)
                offset+=len(y)
                if offset%max(self.options.progress_every,1024)<len(y) or offset==len(self.dataset):self.progress('DS2 inference',offset,len(self.dataset),start)
        if state_digest(self.model)!=self.model_digest:raise RuntimeError('Model state changed during inference.')
        self.predictions=pd.DataFrame(rows);self._check_prediction_mapping()
        write_csv(cached,self.predictions)
        write_json(cache_info,dict(fingerprint=self.fingerprint,sha256=sha256(cached)))
        self.validate_reference();return self.predictions

    def _check_prediction_mapping(self):
        f=self.predictions;ns=self.ns;t=ns['targets'].iloc[ns['test_ids']]
        assert len(f)==len(t) and not f.duplicated(['record_id','rpeak_sample']).any()
        assert np.array_equal(f.record_id.astype(str),t.record_id.astype(str))
        assert np.array_equal(f.rpeak_sample,t['sample'])
        assert np.array_equal(f.true_class,t.class5)
        probabilities=f[['probability_'+c for c in CLASSES]].to_numpy()
        assert np.isfinite(probabilities).all() and (probabilities>=0).all()
        np.testing.assert_allclose(probabilities.sum(axis=1),1,atol=2e-6)

    def validate_reference(self):
        metrics,table,cm=metric_tables(self.predictions)
        write_json(self.output/'metrics.json',metrics);write_csv(self.output/'class_metrics.csv',table)
        pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(self.output/'confusion_matrix.csv')
        status={'exact_test_mapping':True,'class_metrics':metrics,'failures':[],
                'S_approximate_reference':{'Precision':.1567,'Recall':.2200,'F1':.1830},
                'execution_context':{'current_device':str(self.device),'saved_device':self.config.get('device'),
                                     'current_torch':str(torch.__version__),'saved_torch':self.config.get('torch')},
                'original_training_source_hashes':'not recorded by original experiment; verify saved beat IDs/labels and scores instead'}
        p=self.run/'test_predictions.csv'
        if p.is_file():
            prior=pd.read_csv(p,dtype={'record_id':str})
            required={'record_id','sample','class5','predicted_class'}
            if not required<=set(prior):status['failures'].append('Unknown prior prediction schema.')
            else:
                assert not prior.duplicated(['record_id','sample']).any()
                current=self.predictions.rename(columns={'rpeak_sample':'sample'})
                combined=current.merge(prior,on=['record_id','sample'],how='outer',indicator=True,validate='one_to_one',suffixes=('_new','_saved'))
                good=combined['_merge'].eq('both') & combined.true_class.eq(combined.class5)
                good &= combined.predicted_class_new.eq(combined.predicted_class_saved)
                bad=combined[~good]
                status['saved_prediction_mismatches']=len(bad)
                if len(bad):write_csv(self.output/'reference_prediction_differences.csv',bad);status['failures'].append('Saved per-beat predictions differ.')
        else:status['saved_predictions']='not available; only saved aggregate metrics can be checked'
        p=self.run/'final_metrics.json'
        if p.is_file():
            saved=json.loads(p.read_text(encoding='utf-8'))
            if saved.get('config_signature',self.signature)!=self.signature:status['failures'].append('Saved metrics/config signature differs.')
            if 'best_epoch' in saved and saved['best_epoch']!=self.metadata['best_epoch']:status['failures'].append('Checkpoint epoch differs from saved best epoch.')
            for key in ['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']:
                if key in saved and not np.isclose(saved[key],metrics[key],atol=1e-8,rtol=1e-8):status['failures'].append('Saved '+key+' differs.')
            if saved.get('test_support',metrics['test_support'])!=metrics['test_support']:status['failures'].append('Saved test support differs.')
        else:status['saved_metrics']='not available'
        p=self.run/'classification_report.csv'
        if p.is_file():
            saved=pd.read_csv(p).set_index('Class');current=table.set_index('Class')
            for cls in CLASSES:
                for key in ['Support','Precision','Recall','F1']:
                    if not np.isclose(saved.loc[cls,key],current.loc[cls,key],atol=1e-7,rtol=1e-7,equal_nan=True):status['failures'].append(f'Saved {cls} {key} differs.')
        s=table.set_index('Class').loc['S']
        status['S_reference_differences']={key:float(s[key]-value) for key,value in status['S_approximate_reference'].items()}
        status['reproduction_confirmed']=('saved_prediction_mismatches' in status and status['saved_prediction_mismatches']==0 and not status['failures'])
        status['input_files_unchanged_so_far']=all(sha256(p)==h for p,h in self.source_hashes.items())
        self.reference_status=status;write_json(self.output/'report/reference_validation.json',status)
        if status['failures']:
            print('기존 결과와 차이:',status['failures'])
            if self.options.strict_reference:raise ValueError('기존 평가가 재현되지 않았습니다. reference_validation.json을 확인하세요. 수치를 강제로 맞추지 않습니다.')
        print(f"Accuracy={metrics['accuracy']:.6f}, Macro F1={metrics['macro_f1']:.6f}; S P/R/F1={s.Precision:.6f}/{s.Recall:.6f}/{s.F1:.6f}")
        return status

    def raw_record(self,record):
        record=str(record)
        if record not in self.raw_cache:
            obj=wfdb.rdrecord(str(self.ns['RAW']/record));ann=wfdb.rdann(str(self.ns['RAW']/record),'atr')
            if not np.isfinite(obj.p_signal).all():raise ValueError(f'Non-finite raw ECG: {record}')
            self.raw_cache[record]=(obj,ann)
            while len(self.raw_cache)>self.options.raw_record_cache:self.raw_cache.popitem(last=False)
        self.raw_cache.move_to_end(record);return self.raw_cache[record]

    def sample_payload(self,index):
        row=self.predictions.iloc[int(index)];obj,ann=self.raw_record(row.record_id)
        lead=int(row.selected_lead_index);assert obj.sig_name[lead]==row.selected_lead_name
        raw=obj.p_signal[:,lead]
        start=int(row.crop_start_sample);end=int(row.crop_end_sample_exclusive);peak=int(row.rpeak_sample)
        assert 0<=start<end<=len(raw) and end-start==252 and peak-start==90
        assert int(ann.sample[np.searchsorted(ann.sample,peak)])==peak
        ai=int(np.searchsorted(ann.sample,peak));assert ann.symbol[ai]==row.annotation_symbol
        xb,rr,y=self.dataset[int(index)]
        z=xb[2,0].numpy();raw_crop=raw[start:end]
        physical=z.astype(np.float64)*self.ns['wave_std']+self.ns['wave_mean']
        rr_saved=np.asarray(json.loads(row.model_rr_context_zscore_json),dtype=np.float32)
        np.testing.assert_array_equal(rr.numpy(),rr_saved)
        assert CLASSES[int(y)]==row.true_class
        return dict(row=row,raw=raw,raw_crop=raw_crop,model_z=z,restored=physical,rr_z=rr.numpy(),
                    unit=obj.units[lead],fs=float(obj.fs),annotation=ann,wave_std=self.ns['wave_std'],
                    window=self.ns['test_windows'][int(index)])

    def analyze_preprocessing(self):
        if self.predictions is None:self.infer()
        path=self.output/'preprocessing_diagnostics.csv';info_path=self.output/'report/diagnostic_cache.json'
        if path.is_file() and info_path.is_file():
            info=json.loads(info_path.read_text())
            if info['fingerprint']==self.fingerprint and info['sha256']==sha256(path):
                self.diagnostics=pd.read_csv(path,dtype={'record_id':str});return self.diagnostics
        from ecg_diagnostic_plots import preprocessing_features
        rows=[];start=time.perf_counter()
        for i in range(len(self.predictions)):
            rows.append(preprocessing_features(self.sample_payload(i),self.options,self.ns['BEAT_SYMBOLS']))
            if (i+1)%self.options.progress_every==0 or i+1==len(self.predictions):self.progress('Preprocessing diagnostics',i+1,len(self.predictions),start)
        self.diagnostics=pd.DataFrame(rows);write_csv(path,self.diagnostics)
        write_json(info_path,dict(fingerprint=self.fingerprint,sha256=sha256(path)))
        return self.diagnostics

    def select_representatives(self):
        if self.diagnostics is None:self.analyze_preprocessing()
        merged=self.predictions.merge(self.diagnostics,on=['sample_id','record_id'],validate='one_to_one')
        selections=[]
        for typ in TYPES:
            group=merged[merged.error_type==typ]
            choices={
                'highest_confidence':group.sort_values(['prediction_confidence','rpeak_sample'],ascending=[False,True]),
                'lowest_confidence':group.sort_values(['prediction_confidence','rpeak_sample']),
                'RR_outlier':group[group.RR_outlier].sort_values(['prediction_confidence','rpeak_sample'],ascending=[False,True]),
                'crop_boundary_candidate':group[group.crop_boundary_activity].sort_values(['boundary_derivative_ratio','rpeak_sample'],ascending=[False,True])}
            for criterion,candidate in choices.items():
                if len(candidate):
                    r=candidate.iloc[0];selections.append(dict(sample_id=r.sample_id,test_index=int(r.test_index),
                        record_id=r.record_id,rpeak_sample=int(r.rpeak_sample),error_type=typ,selection_criterion=criterion))
        selected=pd.DataFrame(selections,columns=['sample_id','test_index','record_id','rpeak_sample','error_type','selection_criterion'])
        write_csv(self.output/'representative_samples.csv',selected);return selected

    def render_preview(self,limit=None):
        from ecg_diagnostic_plots import render_individual
        selected=self.select_representatives()
        prioritized=['S_to_N','S_to_V','S_correct']+[t for t in TYPES if t not in ['S_to_N','S_to_V','S_correct']]
        order=[]
        for typ in prioritized:
            rows=selected[selected.error_type==typ]
            if len(rows):order.append(int(rows.iloc[0].test_index))
        order+=selected.test_index.astype(int).tolist();order=list(dict.fromkeys(order))
        order=order[:limit or self.options.preview_limit]
        folder=self.output/'preview_png';folder.mkdir(exist_ok=True)
        start=time.perf_counter();checked=[];render_seconds=0.;new_images=0
        diag=self.diagnostics.set_index('sample_id')
        for i in order:
            payload=self.sample_payload(i);row=payload['row'];path=folder/(row.sample_id+'.png')
            if not png_valid(path,row.sample_id,self.fingerprint):
                t=time.perf_counter();render_individual(payload,diag.loc[row.sample_id],self.options,path,self.ns)
                render_seconds+=time.perf_counter()-t;new_images+=1
            assert png_valid(path,row.sample_id,self.fingerprint)
            checked.append(dict(test_index=i,sample_id=row.sample_id,path=str(path),
                                annotation_matches=True,center_index=2,rpeak_crop_index=90,time_axis_aligned=True))
        elapsed=time.perf_counter()-start
        previous_path=self.output/'report/preview_validation.json'
        previous=json.loads(previous_path.read_text()) if previous_path.is_file() else {}
        estimate=render_seconds/new_images*len(self.predictions)/3600 if new_images else previous.get('estimated_full_render_hours')
        average_bytes=sum(Path(z['path']).stat().st_size for z in checked)/max(len(checked),1)
        self.preview_status=dict(samples=checked,validated=len(checked),full_png_generation_started=False,
                                 elapsed_seconds=elapsed,estimated_full_render_hours=estimate,
                                 estimated_individual_png_GiB=average_bytes*len(self.predictions)/2**30,
                                 free_disk_GiB=shutil.disk_usage(self.output).free/2**30,
                                 note='Machine correspondence checks passed; inspect preview images visually before full generation.')
        write_json(self.output/'report/preview_validation.json',self.preview_status)
        print(f'Preview: {len(checked)} PNG | 전체 생성 예상: {estimate} h | PNG 약 {self.preview_status["estimated_individual_png_GiB"]:.2f} GiB (ZIP 별도)')
        self.comparisons();self.write_reports();return checked

    def render_all(self):
        from ecg_diagnostic_plots import render_individual
        if not hasattr(self,'preview_status'):self.render_preview()
        diag=self.diagnostics.set_index('sample_id');start=time.perf_counter();generated=0;skipped=0
        for i,row in self.predictions.iterrows():
            path=self.output/row.png_relative_path
            if png_valid(path,row.sample_id,self.fingerprint):skipped+=1
            else:
                render_individual(self.sample_payload(i),diag.loc[row.sample_id],self.options,path,self.ns);generated+=1
            if (i+1)%self.options.progress_every==0 or i+1==len(self.predictions):
                self.progress('All individual PNG (including resume)',i+1,len(self.predictions),start)
        status=self.audit_pngs()
        status.update(generated_this_call=generated,reused=skipped)
        write_json(self.output/'report/png_validation.json',status)
        self.write_reports()
        if not status['one_to_one_complete']:raise ValueError('CSV/PNG 1:1 validation failed.')
        if state_digest(self.model)!=self.model_digest:raise ValueError('Model state changed.')
        if not all(sha256(p)==h for p,h in self.source_hashes.items()):raise ValueError('Source input changed during analysis.')
        return status

    def audit_pngs(self):
        rows=[]
        for _,r in self.predictions.iterrows():
            path=self.output/r.png_relative_path
            rows.append(dict(sample_id=r.sample_id,png_relative_path=r.png_relative_path,valid=png_valid(path,r.sample_id,self.fingerprint)))
        frame=pd.DataFrame(rows);write_csv(self.output/'png_manifest.csv',frame)
        expected=set(frame.png_relative_path)
        actual={p.relative_to(self.output).as_posix() for p in (self.output/'individual_png').rglob('*.png')}
        return dict(expected=len(frame),valid=int(frame.valid.sum()),extra_png=sorted(actual-expected),
                    one_to_one_complete=bool(frame.valid.all() and len(expected)==len(frame) and actual==expected))

    def comparisons(self):
        from ecg_diagnostic_plots import comparison_figures
        comparison_figures(self,self.select_representatives())

    def write_reports(self):
        from ecg_diagnostic_plots import write_reports
        write_reports(self)

    def make_zip(self):
        archive=self.output.with_suffix('.zip');temporary=archive.with_name(archive.name+'.part')
        files=[p for p in self.output.rglob('*') if p.is_file() and 'runtime_cache' not in p.relative_to(self.output).parts]
        with zipfile.ZipFile(temporary,'w',allowZip64=True) as z:
            for i,p in enumerate(sorted(files)):
                z.write(p,arcname=(Path(self.output.name)/p.relative_to(self.output)).as_posix(),
                        compress_type=zipfile.ZIP_STORED if p.suffix=='.png' else zipfile.ZIP_DEFLATED)
                if (i+1)%1000==0:print(f'ZIP {i+1:,}/{len(files):,}',flush=True)
        temporary.replace(archive);print('ZIP:',archive);return archive

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',required=True);parser.add_argument('--run-dir')
    parser.add_argument('--checkpoint');parser.add_argument('--output-dir');parser.add_argument('--device')
    parser.add_argument('--list-checkpoints',action='store_true')
    parser.add_argument('--stage',choices=['preview','full'],default='preview')
    parser.add_argument('--options-json');parser.add_argument('--dpi',type=int);parser.add_argument('--no-zip',action='store_true')
    args=parser.parse_args()
    if args.list_checkpoints:print(list_checkpoints(args.project_root).to_string(index=False));return
    options=DiagnosticOptions(**(json.loads(Path(args.options_json).read_text()) if args.options_json else {}))
    if args.dpi:options.dpi=args.dpi
    session=DiagnosticSession(args.project_root,args.run_dir,args.checkpoint,args.output_dir,args.device,options)
    session.infer();session.analyze_preprocessing();session.render_preview()
    if args.stage=='full':session.render_all()
    if not args.no_zip:session.make_zip()

if __name__=='__main__':main()
