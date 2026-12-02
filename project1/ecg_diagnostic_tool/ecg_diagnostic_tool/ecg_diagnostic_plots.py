"""Post-hoc exploratory features, figures and reports; not model inputs or diagnoses."""
import json,math,time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from ecg_diagnostics import CLASSES,TYPES,metric_tables,write_csv,write_json

TAGS=['crop_boundary_activity','possible_pre_R_information_loss','possible_post_R_information_loss',
      'possible_P_wave_truncation','preprocessing_distortion_candidate','RR_outlier',
      'low_prediction_confidence','high_confidence_misclassification']

def amplitude_range(a):return float(np.ptp(a)) if len(a) else np.nan
def derivative_rms(a,fs):return float(np.sqrt(np.mean((np.diff(a)*fs)**2))) if len(a)>1 else np.nan
def slope(a,fs):return float((a[-1]-a[0])*fs/(len(a)-1)) if len(a)>1 else np.nan
def ratio(a,b):return float(a/b) if np.isfinite(a) and b>1e-12 else np.nan
def safe_corr(a,b):
    if np.std(a)<1e-12 or np.std(b)<1e-12:return 1.0 if np.allclose(a,b,atol=1e-8) else np.nan
    return float(np.corrcoef(a,b)[0,1])

def band_powers(a,fs):
    power=np.abs(np.fft.rfft(a-np.mean(a)))**2
    freq=np.fft.rfftfreq(len(a),1/fs)
    return {name:float(power[(freq>=lo)&(freq<hi)].sum()) for name,lo,hi in [('low',.5,5),('high',20,80)]}

def preprocessing_features(payload,options,beat_symbols):
    r=payload['row'];raw=payload['raw'];crop=payload['raw_crop'];restored=payload['restored'];fs=payload['fs']
    start=int(r.crop_start_sample);end=int(r.crop_end_sample_exclusive);peak=int(r.rpeak_sample)
    edge=max(3,int(round(options.edge_window_sec*fs)));extension=max(2,int(round(options.outside_extension_sec*fs)))
    before=raw[max(0,start-extension):start];after=raw[end:min(len(raw),end+extension)]
    wide=raw[max(0,peak-int(fs)):min(len(raw),peak+int(fs))]
    scale=amplitude_range(crop)
    derivative=derivative_rms(crop,fs)
    edges=[crop[:edge],crop[-edge:]]
    edge_der=max(derivative_rms(a,fs) for a in edges)
    edge_range=max(amplitude_range(a) for a in edges)
    pre_ratio=ratio(amplitude_range(before),scale);post_ratio=ratio(amplitude_range(after),scale)
    difference=crop-restored;rmse=float(np.sqrt(np.mean(difference**2)))
    nrmse=ratio(rmse,scale);correlation=safe_corr(crop,restored)
    ann=payload['annotation'];peaks=np.asarray([p for p,s in zip(ann.sample,ann.symbol) if s in beat_symbols])
    others=peaks[peaks!=peak];near=int(round(options.neighbor_near_sec*fs))
    inside=others[(others>=start)&(others<end)]
    neighbors=others[(others>=start-near)&(others<end+near)]
    pre_neighbors=others[(others>=max(0,start-extension))&(others<start)]
    post_neighbors=others[(others>=end)&(others<end+extension)]
    edge_der_ratio=ratio(edge_der,derivative);edge_range_ratio=ratio(edge_range,scale)
    pre_R=crop[:peak-start]
    pre_derivative_index=int(np.argmax(np.abs(np.diff(pre_R)))) if len(pre_R)>1 else None
    pre_derivative_distance=(pre_derivative_index+.5)/fs if pre_derivative_index is not None else np.nan
    boundary=bool((np.isfinite(edge_der_ratio) and edge_der_ratio>options.boundary_derivative_ratio) or
                  (np.isfinite(edge_range_ratio) and edge_range_ratio>options.boundary_range_ratio))
    pre=bool(np.isfinite(pre_ratio) and pre_ratio>options.outside_range_ratio)
    post=bool(np.isfinite(post_ratio) and post_ratio>options.outside_range_ratio)
    distortion=bool((np.isfinite(nrmse) and nrmse>options.distortion_nrmse) or
                    (np.isfinite(correlation) and correlation<options.distortion_correlation))
    low=float(r.prediction_confidence)<options.low_confidence
    high_wrong=bool(r.incorrect and float(r.prediction_confidence)>=options.high_confidence)
    rr_values=[r.RR_prev_relative,r.RR_next_relative]
    rr_outlier=bool(any(v<options.rr_relative_low or v>options.rr_relative_high for v in rr_values))
    raw_bands=band_powers(crop,fs);processed_bands=band_powers(restored,fs)
    result=dict(sample_id=r.sample_id,record_id=str(r.record_id),feature_role='post_hoc_analysis_only',
                raw_amplitude_unit=payload['unit'],crop_start_sample=start,crop_end_sample_exclusive=end,
                start_amplitude=float(crop[0]),end_amplitude=float(crop[-1]),
                start_local_slope_per_sec=slope(crop[:edge],fs),end_local_slope_per_sec=slope(crop[-edge:],fs),
                pre_R_max_derivative_sample=start+pre_derivative_index if pre_derivative_index is not None else None,
                pre_R_max_derivative_distance_from_crop_start_sec=pre_derivative_distance,
                pre_R_activity_near_crop_start=bool(np.isfinite(pre_derivative_distance) and pre_derivative_distance<=options.edge_window_sec),
                boundary_derivative_ratio=edge_der_ratio,boundary_range_ratio=edge_range_ratio,
                pre_extension_start=max(0,start-extension),post_extension_end=min(len(raw),end+extension),
                pre_outside_range_ratio=pre_ratio,post_outside_range_ratio=post_ratio,
                pre_outside_derivative_rms=derivative_rms(before,fs),post_outside_derivative_rms=derivative_rms(after,fs),
                raw_crop_range=scale,raw_wide_range=amplitude_range(wide),
                neighboring_R_inside_crop=int(len(inside)),neighboring_R_near_crop=int(len(neighbors)),
                pre_extension_contains_other_R=bool(len(pre_neighbors)),post_extension_contains_other_R=bool(len(post_neighbors)),
                other_R_inside_crop_samples_json=json.dumps(inside.astype(int).tolist()),
                inverse_normalized_RMSE=rmse,inverse_normalized_NRMSE=nrmse,
                inverse_normalized_correlation=correlation,
                normalized_input_range=amplitude_range(payload['model_z']),
                normalization_gain=float(1/payload['wave_std']),
                spectral_resolution_Hz=fs/len(crop),
                crop_boundary_activity=boundary,possible_pre_R_information_loss=pre,possible_post_R_information_loss=post,
                possible_P_wave_truncation=bool(pre and not len(pre_neighbors)),
                preprocessing_distortion_candidate=distortion,RR_outlier=rr_outlier,
                low_prediction_confidence=low,high_confidence_misclassification=high_wrong,
                P_wave_detected=None,P_wave_detection_performed=False,
                pre_R_activity_may_include_previous_T_or_other_waves=True)
    for band in ['low','high']:
        result['raw_'+band+'_band_power']=raw_bands[band]
        result['inverse_normalized_'+band+'_band_power']=processed_bands[band]
        result[band+'_band_power_ratio']=ratio(processed_bands[band],raw_bands[band])
    return result

def save_figure(fig,path,dpi,metadata=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.stem+'.partial.png')
    fig.savefig(temp,dpi=dpi,facecolor='white',metadata=metadata);plt.close(fig);temp.replace(path)

def render_individual(payload,diagnostics,options,path,ns):
    row=payload['row'];raw=payload['raw'];fs=payload['fs'];peak=int(row.rpeak_sample)
    start=int(row.crop_start_sample);end=int(row.crop_end_sample_exclusive)
    wide_start=max(0,peak-int(round(options.wide_before_sec*fs)))
    wide_end=min(len(raw),peak+int(round(options.wide_after_sec*fs)))
    fig=plt.figure(figsize=(13,12),layout='constrained')
    gs=GridSpec(4,2,figure=fig,height_ratios=[1.25,1.15,1.15,1.0])
    a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[1,1])
    d=fig.add_subplot(gs[2,:]);e=fig.add_subplot(gs[3,0]);notes=fig.add_subplot(gs[3,1]);notes.axis('off')
    fig.suptitle(f'Record {row.record_id} | R-peak {peak} | True {row.true_class} -> Pred {row.predicted_class} | Confidence {row.prediction_confidence:.4f}',fontsize=12)
    a.plot(np.arange(wide_start,wide_end)/fs,raw[wide_start:wide_end],lw=.9,color='black')
    a.axvspan(start/fs,end/fs,color='orange',alpha=.25,label='252-sample model crop [start,end)')
    ann=payload['annotation']
    for p,s in zip(ann.sample,ann.symbol):
        if wide_start<=p<wide_end and s in ns['BEAT_SYMBOLS']:
            a.axvline(p/fs,color='red' if p==peak else 'gray',lw=1 if p==peak else .5,alpha=.8)
            a.text(p/fs,.97,str(s),transform=a.get_xaxis_transform(),ha='center',va='top',fontsize=8)
    a.set(title='A. Raw ECG (actual recording time; official annotations)',xlabel='Recording time [s]',ylabel=f'Amplitude [{payload["unit"]}]')
    a.legend(loc='lower right',fontsize=8)
    t=(np.arange(start,end)-peak)/fs
    b.plot(t,payload['model_z'],lw=1,color='#145da0');b.axvline(0,color='red',ls='--',lw=.8)
    b.axvspan(t[0],-.06,color='green',alpha=.08,label='Pre-R observation region')
    b.axvspan(.12,t[-1],color='purple',alpha=.06,label='Post-R observation region')
    b.set(title='B. Actual model input (no P/T delineation)',xlabel='Time relative to annotated R [s]',ylabel='Normalized amplitude [z-score]')
    b.legend(fontsize=7,loc='upper right')
    c.plot(t,payload['raw_crop'],label='Raw crop [physical units]',color='black',lw=1.2)
    c.plot(t,payload['restored'],label='Model input, inverse z-score [physical units]',color='orange',ls='--',lw=1)
    c.axvline(0,color='red',lw=.7)
    c2=c.twinx();c2.plot(t,payload['model_z'],label='Actual model z-score (right axis)',alpha=.25,color='blue',lw=.7)
    c2.set_ylabel('Actual model z-score [dimensionless]',fontsize=8)
    c.set(title='C. Same time axis; scale-corrected comparison',xlabel='Relative time [s]',ylabel=f'Physical amplitude [{payload["unit"]}]')
    lines=c.get_lines()[:2]+c2.get_lines();c.legend(lines,[z.get_label() for z in lines],fontsize=6,loc='upper right')
    context=json.loads(row.context_annotations_json);times=np.array([z['rpeak_sample'] for z in context])/fs-peak/fs
    d.scatter(times,np.ones(5),c=['gray','gray','red','gray','gray'],s=[35,35,75,35,35])
    for k,z in enumerate(context):
        d.axvline(times[k],color='red' if k==2 else 'gray',alpha=.3)
        d.text(times[k],1.08,f'{k+1}: {z["true_class"]}\nR={z["rpeak_sample"]}',ha='center',fontsize=8)
        rr=ns['rr_all'][payload['window'][k]];baseline=ns['rr_baseline_all'][payload['window'][k]]
        d.text(times[k],.72,f'prev {rr[0]:.3f}s\nnext {rr[1]:.3f}s\nrel {rr[2]:.3f}/{rr[3]:.3f}\nbase {baseline:.3f}s',ha='center',va='top',fontsize=7)
    for k in range(4):
        mid=(times[k]+times[k+1])/2;d.annotate('',xy=(times[k+1],.94),xytext=(times[k],.94),arrowprops=dict(arrowstyle='<->',lw=.7))
        d.text(mid,.96,f'{times[k+1]-times[k]:.3f}s',ha='center',fontsize=7)
    d.set(xlim=(times[0]-.2,times[-1]+.2),ylim=(.15,1.4),yticks=[],xlabel='Context time relative to center R [s]',title='D. Actual 5-beat context / raw RR (labels shown only for analysis)')
    probabilities=[row['probability_'+z] for z in CLASSES]
    e.bar(CLASSES,probabilities,color=['#4c78a8','#f58518','#e45756'])
    for k,p in enumerate(probabilities):e.text(k,p+.02,f'{p:.4f}',ha='center',fontsize=9)
    e.set(ylim=(0,1.12),ylabel='Softmax probability',title=f'E. {row.error_type} | correct={row.correct}')
    tags=[tag for tag in TAGS if bool(diagnostics[tag])]
    text=[f'Lead: {row.selected_lead_name}; fs={fs:g} Hz',f'Crop: [{start}, {end}) = 252 samples',
          f'Local RR reference: {row.local_RR_reference:.4f}s ({row.local_reference_interval_count} intervals)',
          f'Inverse-z RMSE: {diagnostics.inverse_normalized_RMSE:.3g}',
          f'Inverse-z correlation: {diagnostics.inverse_normalized_correlation:.5f}',
          'Exploratory candidates: '+(', '.join(tags) if tags else 'none'),
          'No P/T detector. Candidate tags are NOT diagnoses.',
          'Pre-R outside activity may be prior T or another beat.',
          f'Wide view clipped at record boundary: {row.wide_window_clipped}']
    import textwrap
    notes.text(0,1,'\n'.join(textwrap.fill(z,66) for z in text),va='top',fontsize=8)
    save_figure(fig,path,options.dpi,metadata={'SampleID':row.sample_id,'RecordID':str(row.record_id),
        'RPeakSample':str(peak),'TrueClass':row.true_class,'PredictedClass':row.predicted_class,
        'DiagnosticFingerprint':ns['diagnostic_fingerprint']})

def comparison_figures(session,representatives):
    f=session.predictions;diag=session.diagnostics
    joined=f.merge(diag,on=['sample_id','record_id'],validate='one_to_one')
    root=session.output/'comparison_png';dpi=session.options.dpi
    counts=f.error_type.value_counts().reindex(TYPES,fill_value=0)
    rows=[]
    for typ,count in counts.items():
        true=typ[0];support=int(f.true_class.eq(true).sum())
        rows.append(dict(error_type=typ,count=int(count),fraction_all=count/len(f),fraction_true_class=count/support if support else np.nan))
    write_csv(session.output/'error_type_counts.csv',pd.DataFrame(rows))
    record_rows=[]
    for rec,g in f.groupby('record_id',sort=True):
        metrics,table,cm=metric_tables(g);entry=dict(record_id=str(rec),samples=len(g),accuracy=metrics['accuracy'])
        for _,r in table.iterrows():
            for key in ['Support','Precision','Recall','F1']:entry[r.Class+'_'+key.lower()]=r[key]
        entry.update(S_to_N=int(cm[1,0]),S_to_V=int(cm[1,2]),S_misclassification_rate=float(1-cm[1,1]/cm[1].sum()) if cm[1].sum() else np.nan)
        record_rows.append(entry)
    records=pd.DataFrame(record_rows);write_csv(session.output/'record_metrics.csv',records)
    for left,right in [('S_correct','S_to_N'),('S_correct','S_to_V'),('N_correct','S_to_N')]:
        fig,axes=plt.subplots(2,4,figsize=(14,6),layout='constrained')
        for rowidx,typ in enumerate([left,right]):
            rep=representatives[representatives.error_type==typ]
            for col,criterion in enumerate(['highest_confidence','lowest_confidence','RR_outlier','crop_boundary_candidate']):
                ax=axes[rowidx,col];selected=rep[rep.selection_criterion==criterion]
                if selected.empty:ax.text(.5,.5,'No eligible sample',ha='center',va='center',transform=ax.transAxes);ax.set_title(typ+' / '+criterion,fontsize=8);continue
                payload=session.sample_payload(int(selected.iloc[0].test_index));r=payload['row'];peak=int(r.rpeak_sample);fs=payload['fs']
                lo=max(0,peak-360);hi=min(len(payload['raw']),peak+360)
                ax.plot((np.arange(lo,hi)-peak)/fs,payload['raw'][lo:hi],lw=.8)
                ax.axvspan((r.crop_start_sample-peak)/fs,(r.crop_end_sample_exclusive-peak)/fs,color='orange',alpha=.2)
                ax.axvline(0,color='red',ls='--',lw=.6)
                ax.set(title=f'{typ} / {criterion}\n{r.record_id}:{peak}, conf={r.prediction_confidence:.3f}',xlabel='Relative time [s]',ylabel=payload['unit'])
                ax.title.set_fontsize(8)
        save_figure(fig,root/'waveform_comparisons'/f'{left}_vs_{right}.png',dpi)
    def grouped_hist(column,folder,filename,title):
        fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
        for typ in ['S_correct','S_to_N','S_to_V']:
            values=joined.loc[joined.error_type.eq(typ),column].dropna()
            if len(values):ax.hist(values,bins=35,density=True,alpha=.4,label=f'{typ} (n={len(values)})')
        ax.set(title=title,xlabel=column,ylabel='Density')
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
        else:ax.text(.5,.5,'No eligible samples',ha='center',transform=ax.transAxes)
        save_figure(fig,root/folder/filename,dpi)
    for column in ['RR_prev','RR_next','RR_prev_relative','RR_next_relative']:
        grouped_hist(column,'rr_analysis',column+'_by_S_outcome.png','S outcome: '+column)
    grouped_hist('prediction_confidence','confidence_analysis','S_confidence.png','S prediction confidence')
    fig,ax=plt.subplots(figsize=(7,5),layout='constrained')
    for typ in ['S_correct','S_to_N','S_to_V']:
        group=f[f.error_type==typ]
        ax.scatter(group.RR_prev,group.RR_next,s=7,alpha=.4,label=f'{typ} (n={len(group)})')
    ax.set(xlabel='Raw RR_prev [s]',ylabel='Raw RR_next [s]',title='All true S beats; no random subsampling');ax.legend()
    save_figure(fig,root/'rr_analysis/S_RR_scatter.png',dpi)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    _,_,cm=metric_tables(f)
    for ax,values,title in zip(axes,[cm,cm/np.maximum(cm.sum(axis=1,keepdims=True),1)],['Count','Fraction of true class']):
        ax.imshow(values,cmap='Blues');ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='True',title=title)
        for i in range(3):
            for j in range(3):ax.text(j,i,str(cm[i,j]) if title=='Count' else f'{values[i,j]:.3f}',ha='center',va='center')
    save_figure(fig,root/'confusion_matrix/confusion_matrix.png',dpi)
    fig,ax=plt.subplots(figsize=(12,4),layout='constrained')
    x=np.arange(len(records));ax.bar(x-.18,records.S_recall,.36,label='S Recall');ax.bar(x+.18,records.S_f1,.36,label='S F1')
    ax.set(xticks=x,xticklabels=records.record_id,ylim=(0,1.05),ylabel='Score',xlabel='Record ID',title='Records with S support=0 have undefined scores');ax.legend()
    save_figure(fig,root/'confusion_matrix/record_S_recall_F1.png',dpi)
    relation=[]
    for tag in TAGS:
        for label,group in joined.groupby(tag):
            relation.append(dict(tag=tag,flag=bool(label),samples=len(group),incorrect_fraction=float(group.incorrect.mean()),
                                 true_S_samples=int(group.true_class.eq('S').sum())))
    relation=pd.DataFrame(relation);write_csv(session.output/'tag_error_relationship.csv',relation)
    rates=[]
    for typ,g in joined.groupby('error_type'):
        entry={'error_type':typ,'samples':len(g)};entry.update({tag:float(g[tag].mean()) for tag in TAGS});rates.append(entry)
    write_csv(session.output/'tag_rates_by_error_type.csv',pd.DataFrame(rates))
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for flag,label in [(False,'No boundary candidate'),(True,'Boundary candidate')]:
        g=joined[joined.crop_boundary_activity.eq(flag)]
        axes[0].bar(label,float(g.incorrect.mean()) if len(g) else np.nan)
    axes[0].set(ylabel='Misclassification fraction',ylim=(0,1),title='Association only; not causal evidence')
    for typ in ['S_correct','S_to_N','S_to_V']:
        g=joined[joined.error_type==typ]
        axes[1].scatter(g.boundary_derivative_ratio,g.prediction_confidence,s=7,alpha=.35,label=typ)
    axes[1].set(xlabel='Boundary derivative ratio',ylabel='Prediction confidence');axes[1].legend(fontsize=8)
    save_figure(fig,root/'preprocessing_analysis/boundary_vs_error.png',dpi)
    grouped_hist('inverse_normalized_NRMSE','preprocessing_analysis','scale_corrected_distortion.png','Distortion after inverse amplitude normalization')
    top=joined.sort_values(['pre_outside_range_ratio','inverse_normalized_NRMSE'],ascending=False).head(30)
    write_csv(session.output/'preprocessing_review_candidates.csv',top[['sample_id','record_id','rpeak_sample','error_type','pre_outside_range_ratio','post_outside_range_ratio','inverse_normalized_NRMSE','inverse_normalized_correlation']])

def markdown_table(frame):
    # Avoid an optional tabulate dependency.
    def fmt(v):
        if pd.isna(v):return 'undefined'
        if isinstance(v,(float,np.floating)):return f'{v:.6f}'
        return str(v).replace('|','/').replace('\n',' ')
    columns=[str(c) for c in frame.columns]
    return '| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))

def write_reports(session):
    f=session.predictions;diag=session.diagnostics
    joined=f.merge(diag,on=['sample_id','record_id'],validate='one_to_one')
    metrics,classes,cm=metric_tables(f)
    s=joined[joined.true_class=='S'];sn=s[s.error_type=='S_to_N'];sc=s[s.error_type=='S_correct'];sv=s[s.error_type=='S_to_V']
    def fraction(g,col):return float(g[col].mean()) if len(g) else np.nan
    rows=[]
    for typ,g in [('S_correct',sc),('S_to_N',sn),('S_to_V',sv)]:
        entry=dict(outcome=typ,samples=len(g),confidence_mean=fraction(g,'prediction_confidence'))
        for col in ['RR_prev','RR_next','RR_prev_relative','RR_next_relative','local_RR_reference']:
            entry[col+'_median']=float(g[col].median()) if len(g) else np.nan
        for tag in TAGS:entry[tag+'_fraction']=fraction(g,tag)
        rows.append(entry)
    s_table=pd.DataFrame(rows);write_csv(session.output/'report/s_outcome_summary.csv',s_table)
    type_counts=pd.read_csv(session.output/'error_type_counts.csv')
    records=pd.read_csv(session.output/'record_metrics.csv',dtype={'record_id':str})
    png_status=json.loads((session.output/'report/png_validation.json').read_text()) if (session.output/'report/png_validation.json').exists() else {'one_to_one_complete':False,'note':'Preview stage; full individual PNG generation pending.'}
    input_definitions={
        'model_input':'252-sample normalized waveform for each of five real consecutive beats; four z-scored RR features per beat',
        'raw_feature_columns':'RR_prev/RR_next in seconds; relative values are ratios before z-score',
        'actual_model_columns':'model_input_*_zscore and model_rr_context_zscore_json',
        'local_RR_reference':'Original label-free median, used to generate relative ratios, not an additional direct model input',
        'analysis_only':'All preprocessing_diagnostics.csv columns/tags/PSD/crop activity features; never fed to model',
        'annotation_context':'Ground truth displayed for review only, never used for median selection or model inference',
        'P_wave_detection':'Not performed. possible_P_wave_truncation is an exploratory outside-crop activity flag.',
        'physical_comparison':'Raw crop versus model waveform after inverse saved global z-score; normalized amplitudes alone are not compared as distortion.',
        'PSD':'Descriptive FFT band powers of 252-sample segments; coarse resolution, not evidence of a filter.'}
    write_json(session.output/'report/column_definitions.json',input_definitions)
    sn_high=float((sn.prediction_confidence>=session.options.high_confidence).mean()) if len(sn) else np.nan
    summary=f'''# DS2 ECG 오분류 및 전처리 진단

## 분석 상태
체크포인트: `{session.checkpoint}`

전체 대상: {len(f):,}박동. 새 학습/최적화 없음. 체크포인트 가중치와 저장된 정규화로 DS2만 추론했습니다.
기존 결과 재현 확인: **{session.reference_status.get('reproduction_confirmed')}**. 자세한 차이는 report/reference_validation.json을 확인하세요.
PNG 전체 1:1 완성: **{png_status.get('one_to_one_complete')}**. 미완료이면 pilot/중간 결과이며 전체 완료로 해석하면 안 됩니다.

## 전체 성능
Accuracy: {metrics['accuracy']:.6f}; Macro Precision: {metrics['macro_precision']:.6f}; Macro Recall: {metrics['macro_recall']:.6f}; Macro F1: {metrics['macro_f1']:.6f}.

{markdown_table(classes)}

행=실제, 열=예측:

{markdown_table(pd.DataFrame(cm,index=CLASSES,columns=CLASSES).rename_axis('True').reset_index())}

## S 클래스
S 전체 {len(s):,}, S_correct {len(sc):,}, S_to_N {len(sn):,}, S_to_V {len(sv):,}.
S_to_N 중 confidence >= {session.options.high_confidence:g} 비율: {sn_high:.6f} (분모=S_to_N; 없으면 undefined).

{markdown_table(s_table[['outcome','samples','confidence_mean','RR_prev_median','RR_next_median','RR_prev_relative_median','RR_next_relative_median','crop_boundary_activity_fraction','preprocessing_distortion_candidate_fraction']])}

## 전처리 및 crop 검토
경계 후보 비율: S_correct={fraction(sc,'crop_boundary_activity'):.6f}, S_to_N={fraction(sn,'crop_boundary_activity'):.6f}.
스케일 보정 후 왜곡 후보 비율: S_correct={fraction(sc,'preprocessing_distortion_candidate'):.6f}, S_to_N={fraction(sn,'preprocessing_distortion_candidate'):.6f}.
이 차이는 기술 통계와 연관성입니다. S→N의 원인이나 crop 길이의 충분성을 자동으로 입증하지 않습니다. **추가 검토 필요**.
crop 외부 활동이 큰 사례와 차이가 큰 사례는 preprocessing_review_candidates.csv 및 비교 PNG를 확인하세요.
진폭 z-score를 역변환해 원래 단위로 맞춘 뒤 파형 차이를 계산했습니다. 실제 코드에 없는 필터는 적용하지 않았습니다.
짧은 crop FFT의 저/고주파 차이는 보조 수치이며, 필터 존재나 정보 손실을 단정하는 근거가 아닙니다.

P파 검출/분할 알고리즘은 사용하지 않았습니다. pre-R 외부 활동은 이전 T파·다른 박동·잡음일 수 있습니다.
possible_P_wave_truncation을 포함한 모든 태그는 **의학적 자동 진단이 아닌 추가 검토 후보**입니다.

## 9가지 예측 유형
{markdown_table(type_counts)}

## 레코드별 S 성능
{markdown_table(records[['record_id','S_support','S_recall','S_f1','S_to_N','S_to_V','S_misclassification_rate']])}

## 사용한 기준과 제한
임계값은 report/analysis_metadata.json의 options에 기록했습니다. 테스트 결과에 맞춰 임계값을 최적화하지 않았습니다.
대표 사례는 각 유형의 최고/최저 confidence, RR 이상 후보, 경계 후보를 결정적 규칙으로 선정했고 representative_samples.csv에 ID를 남겼습니다.
모든 평가 대상 박동의 PNG 경로는 all_predictions.csv에 있습니다. 전체 생성 후 png_manifest.csv에서 누락/손상을 검사합니다.
원본 시간축은 sample/fs, crop은 [start,end), R 위치는 index 90입니다. 넓은 구간은 원본 경계에서 잘라 표시합니다.
동일 체크포인트라도 실행 장치/라이브러리의 수치 차이가 발생할 수 있습니다. 원래 예측과 차이가 있으면 재현 실패로 보고하며 강제로 맞추지 않습니다.
현재 입력 파일의 SHA256을 저장하고 분석 전후 불변을 검사합니다. 원래 학습 시점의 원본 파일 SHA256은 미저장되어 과거와의 바이트 단위 동일성은 미확인입니다. 저장된 박동 ID·라벨·분포·예측과의 일치로 재현을 검증합니다.
'''
    (session.output/'diagnostic_summary.md').write_text(summary,encoding='utf-8')
    (session.output/'report/s_class_analysis.md').write_text(
        '# S 클래스 상세 분석\n\n'+summary[summary.index('## S 클래스'):summary.index('## 9가지 예측 유형')]+\
        '\n\n'+markdown_table(records[['record_id','S_support','S_recall','S_f1','S_to_N','S_to_V','S_misclassification_rate']]),encoding='utf-8')
    metadata=json.loads((session.output/'report/analysis_metadata.json').read_text())
    metadata.update(metrics=metrics,png_status=png_status,reference_validation=session.reference_status,
                    output_column_definitions='report/column_definitions.json',tags_are_exploratory=True)
    write_json(session.output/'report/analysis_metadata.json',metadata)
