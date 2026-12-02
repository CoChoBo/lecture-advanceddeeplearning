"""Synthetic WFDB/checkpoint smoke test. No real ECG or model training."""
import ast,copy,hashlib,json,shutil,sys,tempfile,zipfile
from pathlib import Path

# The developer's isolated local installs; not needed in the school's existing environment.
base=Path(__file__).resolve().parents[1]
for optional in [base/'.diagnostic-testdeps',base/'.venv-sixvector/Lib/site-packages']:
    if optional.is_dir():sys.path.append(str(optional))
import numpy as np
import pandas as pd
import torch
import wfdb
from ecg_frozen_runtime import RR_SOURCE,MODEL_SOURCE
from ecg_diagnostics import DiagnosticSession,DiagnosticOptions,metric_tables,write_json,list_checkpoints,choose_checkpoint,state_digest

def make_fixture(root):
    raw=root/'data/mitdb';processed=root/'data/processed';run=root/'results/CNN_Transformer_6Vector_RelativeRR_10past_3future_SYNTHETIC'
    for p in [raw,processed,run]:p.mkdir(parents=True)
    original=json.loads((Path(__file__).parent/'validation_fixture_config.json').read_text(encoding='utf-8'))
    cfg=copy.deepcopy(original['settings'])
    cfg.update(rr_dim=4,classifier='LayerNorm(768)-Linear(768,256)-GELU-Dropout(0.2)-Linear(256,3)',
        concat_order=['h3','z1','z2','z3','z4','z5'],classifier_dropout=.2,optimizer_betas=[.9,.999],optimizer_eps=1e-8,
        weighted_sampling=False,relative_rr_past=10,relative_rr_future=3,relative_rr_statistic='median',
        relative_rr_current_intervals_excluded=True,relative_rr_empty_policy='reject_window',relative_rr_partial_boundary=True,
        rr_feature_names=['RR_prev','RR_next','RR_prev_relative','RR_next_relative'])
    mapping=original['aami_mapping'];symbol_map={s:c for c,ss in mapping.items() for s in ss}
    ns=dict(np=np,torch=torch,nn=torch.nn,T=5,CFG=cfg,ACTIVE_CLASSES=['N','S','V'])
    exec(RR_SOURCE,ns);exec(MODEL_SOURCE,ns)
    split=original['split']['records'];rows=[];wave=[];rr=[]
    for record in sorted(sum(split.values(),[])):
        rng=np.random.default_rng(int(record))
        peaks=np.r_[500,500+np.cumsum(rng.integers(230,440,size=8))]
        symbols=['F','N','N','A','V','N','N','N','/']
        length=int(peaks[-1]+500);t=np.arange(length)
        signal=.025*np.sin(t*.012)
        for peak in peaks:signal+=.8*np.exp(-.5*((t-peak)/4)**2)-.15*np.exp(-.5*((t-peak-12)/6)**2)
        wfdb.wrsamp(record,360,units=['mV','mV'],sig_name=['MLII','V5'],
                     p_signal=np.c_[signal,signal*.8],fmt=['16','16'],write_dir=str(raw))
        wfdb.wrann(record,'atr',sample=peaks.astype(int),symbol=symbols,write_dir=str(raw))
        quantized=wfdb.rdrecord(str(raw/record)).p_signal[:,0]
        features,_,_=ns['relative_rr_from_peaks'](peaks,360)
        features[[0,-1]]=np.nan
        rr.extend(features)
        for peak,symbol in zip(peaks,symbols):
            crop=quantized[peak-90:peak+162].astype(np.float32)
            wave.append(crop)
            rows.append(dict(record_id=record,sample=int(peak),original_symbol=symbol,aami_class=symbol_map[symbol],fs=360.,
                             pre_samples=90,post_samples=162,selected_lead_index=0,selected_lead_name='MLII'))
    meta=pd.DataFrame(rows);X=np.stack(wave);rr=np.asarray(rr)
    name='mitdb_beats_aami_singlelead_0p25_0p45'
    meta.to_csv(processed/(name+'.metadata.csv'),index=False)
    np.savez_compressed(processed/(name+'.npz'),X=X,sample=meta['sample'].to_numpy(),
        y_id=meta.aami_class.map({c:i for i,c in enumerate(['N','S','V','F','Q'])}).to_numpy(),class_order=np.array(['N','S','V','F','Q']))
    train=meta.record_id.isin(split['train']).to_numpy()
    rr_fit=rr[train];rr_fit=rr_fit[np.isfinite(rr_fit).all(axis=1)]
    norm=dict(wave_mean=float(np.mean(X[train],dtype=np.float64)),wave_std=float(np.std(X[train],dtype=np.float64)),
              rr_mean=rr_fit.mean(axis=0,dtype=np.float64).astype(np.float32).tolist(),
              rr_std=rr_fit.std(axis=0,dtype=np.float64).astype(np.float32).tolist(),fit_records=split['train'])
    config=copy.deepcopy(original)
    config.update(architecture='sixvector_concat_relative_rr',experiment_name='SYNTHETIC',settings=cfg,normalization=norm,
                  class_weights=[1.,1.,1.],processed_npz=str(processed/(name+'.npz')),
                  metadata_csv=str(processed/(name+'.metadata.csv')),target_samples={s:len(ids)*3 for s,ids in split.items()},
                  torch=str(torch.__version__),device='cpu')
    write_json(run/'experiment_configuration.json',config);write_json(run/'normalization.json',norm)
    dist=pd.DataFrame([dict(split=s,**{'class':c},support=len(ids)) for s,ids in split.items() for c in ['N','S','V']])
    dist.to_csv(run/'class_distribution.csv',index=False)
    torch.manual_seed(42);model=ns['RelativeRRSixVectorCNNTransformer']()
    # A fixed all-N classifier is intentional for deterministic smoke-test expectations.
    with torch.no_grad():model.head[-1].weight.zero_();model.head[-1].bias.copy_(torch.tensor([4.,0.,0.]))
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    torch.save(dict(state_dict=model.state_dict(),config_signature=signature,active_classes=['N','S','V'],epoch=1,validation_macro_f1=0.),run/'best_model.pth')
    selected=meta[meta.record_id.isin(split['test'])].groupby('record_id',sort=True).nth([3,4,5]).copy()
    prior=selected[['record_id','sample']].copy();prior['class5']=selected.aami_class;prior['predicted_class']='N'
    prior.to_csv(run/'test_predictions.csv',index=False)
    metricframe=prior.rename(columns={'class5':'true_class'})
    metrics,report,cm=metric_tables(metricframe)
    metrics['config_signature']=signature;write_json(run/'final_metrics.json',metrics)
    report.to_csv(run/'classification_report.csv',index=False)
    return run

def main():
    root=Path(tempfile.mkdtemp(prefix='ecg_diagnostic_validation_'))
    print('SYNTHETIC fixture:',root,flush=True)
    run=make_fixture(root)
    session=DiagnosticSession(root,options=DiagnosticOptions(dpi=55,progress_every=20,preview_limit=4),device='cpu')
    frame=session.infer()
    assert len(frame)==66 and frame.predicted_class.eq('N').all()
    assert session.reference_status['reproduction_confirmed']
    assert not set(frame.record_id)&set(session.config['split']['records']['train'])
    assert set(frame.error_type)=={'N_correct','S_to_N','V_to_N'}
    original_model=state_digest(session.model)
    diagnostics=session.analyze_preprocessing()
    assert not diagnostics.preprocessing_distortion_candidate.any()
    assert diagnostics.inverse_normalized_NRMSE.max()<1e-5
    assert not diagnostics.P_wave_detection_performed.any()
    assert diagnostics.P_wave_detected.isna().all()
    preview=session.render_preview()
    assert len(preview)>0
    status=session.render_all();assert status['one_to_one_complete'] and status['valid']==66
    assert len(pd.read_csv(session.output/'error_type_counts.csv'))==9
    # Resume reuses good images and repairs a damaged PNG.
    target=session.output/frame.iloc[0].png_relative_path
    untouched=session.output/frame.iloc[-1].png_relative_path;mtime=untouched.stat().st_mtime_ns
    target.write_bytes(b'bad PNG')
    status=session.render_all();assert status['generated_this_call']==1 and status['reused']==65
    assert untouched.stat().st_mtime_ns==mtime
    assert state_digest(session.model)==original_model
    archive=session.make_zip()
    with zipfile.ZipFile(archive) as z:
        names=z.namelist();assert sum('/individual_png/' in name and name.endswith('.png') for name in names)==66
    # Per-beat mismatch must stop reproduction instead of forcing previous scores.
    prior_path=run/'test_predictions.csv';saved=prior_path.read_bytes()
    prior=pd.read_csv(prior_path,dtype={'record_id':str});prior.loc[0,'predicted_class']='S';prior.to_csv(prior_path,index=False)
    try:session.validate_reference()
    except ValueError:pass
    else:raise AssertionError('Reference mismatch was accepted.')
    prior_path.write_bytes(saved);session.validate_reference()
    # Multiple relative checkpoints must not be silently resolved by newest timestamp.
    shutil.copy2(run/'best_model.pth',run/'another_model.pth')
    try:choose_checkpoint(root)
    except ValueError:pass
    else:raise AssertionError('Ambiguous checkpoint was selected.')
    (run/'another_model.pth').unlink()
    example=next((session.output/'individual_png/S_to_N').glob('*.png'))
    artifacts=Path(__file__).parent/'validation_artifacts';artifacts.mkdir(exist_ok=True)
    shutil.copy2(example,artifacts/'SYNTHETIC_S_to_N_example.png')
    results=dict(synthetic_only=True,actual_server_checkpoint_available=False,test_samples=66,
        exact_saved_predictions_and_metrics=True,raw_annotation_crop_time_alignment=True,
        no_retraining=True,model_weights_unchanged=True,original_preprocessing_reused=True,
        all_9_types_including_empty_types=True,all_66_png_one_to_one=True,
        resume_reused_65_and_repaired_1=True,strict_reference_mismatch_detection=True,
        ambiguous_checkpoint_rejected=True,zip_contains_all_66_png=True,
        scale_corrected_no_false_distortion=True,fixture_location=str(root))
    write_json(artifacts/'validation_results.json',results)
    print('PASS:',results,flush=True)

if __name__=='__main__':main()
