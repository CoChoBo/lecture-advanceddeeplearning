"""Tables, common-beat comparisons, figures, and standalone HTML in Korean."""
from pathlib import Path
import html
import numpy as np
import pandas as pd
from .model import MODELS
from .core import CLASSES, read_json, save_json, log
from .engine import verify_evaluation
from .statistics import extended_metrics


def prediction_metrics(frame):
    lookup={c:i for i,c in enumerate(CLASSES)}
    truth=frame.true_label.map(lookup).to_numpy(dtype=int)
    probability=frame[['probability_'+c for c in CLASSES]].to_numpy(dtype=float)
    return extended_metrics(truth,probability)[0]


def flatten(name,key,metrics):
    row=dict(model=name,dataset=key,status='COMPLETED')
    row.update({k:v for k,v in metrics.items() if v is None or isinstance(v,(int,float))})
    for c in CLASSES:
        row.update({c+'_'+k:v for k,v in metrics['per_class'][c].items()})
    return row


def generate(root,baseline=None):
    root=Path(root); reports=root/'reports'; reports.mkdir(exist_ok=True)
    metrics_dir=root/'metrics'; metrics_dir.mkdir(exist_ok=True)
    figures=root/'figures'; figures.mkdir(exist_ok=True)
    rows=[]; predictions={}; patients=[]; class_rows=[]; coverage=[]; session_rows=[]
    for name in MODELS:
        for key in ['A','B']:
            folder=root/'experiments'/f'{name}_{key}'
            path=folder/'test'
            row=dict(model=name,dataset=key,status='NOT_RUN')
            if (folder/'status.json').exists():
                row['status']=read_json(folder/'status.json').get('status','UNKNOWN')
            if (path/'COMPLETE.json').exists():
                result=verify_evaluation(path)
                row=flatten(name,key,result)
                predictions[name,key]=pd.read_csv(path/'beat_predictions.csv',dtype={'beat_id':str,'record_id':str,'patient_group_id':str})
                part=pd.read_csv(path/'per_patient_extended_metrics.csv'); part['model']=name; part['dataset']=key; patients.append(part)
                for c in CLASSES:
                    class_rows.append(dict(model=name,dataset=key,aami_class=c,**result['per_class'][c]))
            if (folder/'TRAINING_COMPLETE.json').exists():
                complete=read_json(folder/'TRAINING_COMPLETE.json')
                row.update(best_epoch=complete['best_epoch'],training_seconds=complete['training_seconds'],parameter_count=complete['parameter_count'])
            rows.append(row)
    for key in ['A','B']:
        for split in ['train','validation','test']:
            path=root/'inputs'/key/split
            if (path/'coverage.json').exists():
                c=read_json(path/'coverage.json')
                coverage.append(dict(dataset=key,split=split,**{k:v for k,v in c.items() if isinstance(v,(str,int,float,bool)) or v is None}))
                for item in read_json(path/'sessions.json'):
                    session_rows.append(dict(dataset=key,**{k:v for k,v in item.items() if not isinstance(v,list)}))
    baseline_status=[]
    if baseline:
        base=Path(baseline)
        for key,directory in [('A','intra_patient'),('B','inter_patient')]:
            path=base/'experiments'/directory/'evaluation'
            if (path/'COMPLETE.json').exists():
                result=verify_evaluation(path)
                rows.append(flatten('Baseline',key,result))
                predictions['Baseline',key]=pd.read_csv(path/'beat_predictions.csv',dtype={'beat_id':str,'record_id':str,'patient_group_id':str})
                baseline_status.append(dict(dataset=key,status='IMPORTED',path=str(path.resolve())))
            else:
                baseline_status.append(dict(dataset=key,status='NOT_FOUND',path=str(path.resolve())))
    table=pd.DataFrame(rows)
    table.to_csv(metrics_dir/'experiment_summary.csv',index=False)
    pd.DataFrame(class_rows).to_csv(metrics_dir/'per_class_metrics.csv',index=False)
    pd.DataFrame(coverage).to_csv(metrics_dir/'coverage.csv',index=False)
    pd.DataFrame(session_rows).to_csv(metrics_dir/'session_initialization.csv',index=False)
    patient_table=pd.concat(patients,ignore_index=True) if patients else pd.DataFrame()
    patient_table.to_csv(metrics_dir/'per_patient_metrics.csv',index=False)
    summary=[]; s_summary=[]
    for name in ('Baseline',)+MODELS:
        row={'Model':name}; sr={'Model':name}
        for key in ['A','B']:
            part=table[(table.model==name)&(table.dataset==key)]
            record=part.iloc[0].to_dict() if len(part) else {}
            for field in ['accuracy','macro_f1']:
                row[key+' '+field]=record.get(field,np.nan)
            for field in ['precision','recall','f1']:
                sr[key+' S '+field]=record.get('S_'+field,np.nan)
        row['A/B Gap (pp)']=(row['A macro_f1']-row['B macro_f1'])*100
        summary.append(row); s_summary.append(sr)
    overall=pd.DataFrame(summary); stable=pd.DataFrame(s_summary)
    overall.to_csv(metrics_dir/'ab_comparison.csv',index=False)
    stable.to_csv(metrics_dir/'s_class_comparison.csv',index=False)
    common_rows=[]; pair_rows=[]
    for key in ['A','B']:
        available={name:frame for (name,k),frame in predictions.items() if k==key}
        if available:
            ids=set.intersection(*(set(f.beat_id) for f in available.values()))
            reference_truth=None
            for name,frame in available.items():
                subset=frame[frame.beat_id.isin(ids)].sort_values('beat_id')
                if len(subset):
                    truth=subset.true_label.tolist()
                    if reference_truth is None: reference_truth=truth
                    elif reference_truth!=truth: raise ValueError('Common original beat IDs have inconsistent truth labels')
                    common_rows.append(dict(flatten(name,key,prediction_metrics(subset)),comparison_scope='intersection_of_currently_completed_models_and_baseline',
                        compared_models=';'.join(available),common_beat_count=len(subset),
                        all10_adaptive_models_completed=all(name in available for name in MODELS)))
        for family in [('W5','W5-T','W5-D'),('W6','W6-T','W6-D')]:
            if not all(name in available for name in family):
                continue
            first=available[family[0]].sort_values('beat_id')
            for name in family[1:]:
                other=available[name].sort_values('beat_id')
                if first.beat_id.tolist()!=other.beat_id.tolist() or first.true_label.tolist()!=other.true_label.tolist():
                    raise ValueError('Adaptive models must use identical original evaluation beats')
                a,b=prediction_metrics(first),prediction_metrics(other)
                pair_rows.append(dict(dataset=key,reference=family[0],model=name,beats=len(first),
                    macro_f1_delta_pp=(b['macro_f1']-a['macro_f1'])*100,
                    S_precision_delta_pp=(b['per_class']['S']['precision']-a['per_class']['S']['precision'])*100,
                    S_recall_delta_pp=(b['per_class']['S']['recall']-a['per_class']['S']['recall'])*100))
    pd.DataFrame(common_rows).to_csv(metrics_dir/'common_beat_metrics.csv',index=False)
    pd.DataFrame(pair_rows).to_csv(metrics_dir/'state_fusion_comparison.csv',index=False)
    make_figures(root,table,overall,patient_table)
    config=read_json(root/'config.json') if (root/'config.json').exists() else {}
    text=[
        '# 환자 적응형 ECG 실험 보고서',
        '## 1. 실험 개요',
        '공유 CNN + Oracle 정상 초기화 + 고정 기준 + 선택적 GRU/피드백 + Transformer. 미완료 결과는 N/A로 표시한다.',
        'Oracle Initialization: 각 세션 최초 연속 N K개의 정답만 초기화에 사용한다. 이후 라벨은 Loss/지표에만 사용한다.',
        '정상 초기 K박동을 GRU에 재입력하지 않는다. 첫 평가 박동부터 한 번씩 갱신한다. K<L이면 Window 완성까지 예측을 지연한다.',
        '설정: '+str(config),
        '## 2. 전체 결과',overall.to_string(index=False,na_rep='N/A'),
        '## 3. S 클래스',stable.to_string(index=False,na_rep='N/A'),
        '## 4. GRU 상태 결합 방식',
        'Late Fusion과 State Token은 이전 상태로 분류 후 한 번 갱신한다. State-Delta는 현재 ECG로 먼저 한 번 갱신하고 이전 상태와 차이 토큰을 사용한다.',
        pd.DataFrame(pair_rows).to_string(index=False) if pair_rows else '직접 비교할 완성된 모델 조합이 아직 없다.',
        '## 5. 환자별 분석', 'metrics/per_patient_metrics.csv와 figures/patient_s_recall.png 참조. S support=0인 환자는 S Recall 분포에서 제외한다.',
        '## 6. Coverage와 공통 박동',pd.DataFrame(coverage).to_string(index=False,na_rep='N/A') if coverage else '아직 데이터 준비 전이다.',
        '정상 초기화 이전/초기 K박동/Window 준비/초기화 불가/파형 실패를 기록한다. F/Q는 원래 N/S/V 분모 밖이며 단절의 원인이 된다.',
        '기존 Baseline과의 common_beat_metrics.csv는 원본 beat_id 교집합으로 다시 계산한다. 미완료 모델이 추가되면 교집합이 달라질 수 있다.',
        '## 7. 연구 해석',
        '단일 Seed 탐색적 결과다. A/B는 다른 환자와 클래스 분포이며 Gap 감소만으로 환자 적응 효과를 증명할 수 없다.',
        'Baseline은 기존 Focal/RMSprop/Seq2Seq, 본 실험은 CE/AdamW/last-beat/Oracle 초기화로 학습 정책도 다르다. 개선을 State-Delta 하나의 효과로 단정하지 않는다.',
        'Test 결과로 추가 모델/하이퍼파라미터를 선택하지 않는다. 신뢰구간이나 유의성 검정 없는 차이는 기술 통계로만 설명한다.',
        '고정 정상 기준은 정상 박동 집합이 고정이라는 뜻이다. 학습 시 CNN 가중치가 바뀌므로 TBPTT마다 기준 임베딩을 재계산하고 상태 값만 유지한다.',
        '입력 정책: '+str(config.get('input_policy'))+'. offline_legacy_tend는 다음 R-peak 및 양방향 평활화를 사용하므로 엄격한 인과성을 주장하지 않는다.',
    ]
    completed=table[(table.dataset=='B') & table.status.eq('COMPLETED') & table.model.ne('Baseline')]
    if 'macro_f1' in completed and completed.macro_f1.notna().any():
        best=completed.sort_values('macro_f1',ascending=False).iloc[0]
        text.append(f'현재 완료된 B 결과 중 Test Macro-F1 최고: {best["model"]} ({best["macro_f1"]:.4f}). 사후 기술 요약이며 모델 선택 기준이 아니다.')
    else:
        text.append('실제 새 모델의 Test 결과가 없어 구조의 우열을 판단하지 않는다.')
    markdown='\n\n'.join(text)+'\n'
    if len(patient_table):
        valid=patient_table[patient_table.dataset.eq('B')].sort_values('macro_f1',ascending=False)
        columns=[c for c in ['model','patient_group_id','total','macro_f1','S_support','S_recall'] if c in valid]
        markdown+='\n## 환자별 상위/하위 사례 (B, 기술 요약)\n\n'+valid[columns].head(5).to_string(index=False)+'\n\n'+valid[columns].tail(5).to_string(index=False)+'\n'
    if class_rows:
        s_false=pd.DataFrame(class_rows)
        columns=[c for c in ['model','dataset','support','tp','fp','fn','precision','recall','f1'] if c in s_false]
        markdown+='\n## S 클래스 TP/FP/FN\n\n'+s_false[s_false.aami_class.eq('S')][columns].to_string(index=False)+'\n'
    (reports/'experiment_report.md').write_text(markdown,encoding='utf-8')
    import base64
    image_tags=''.join(f'<figure><img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"><figcaption>{html.escape(p.relative_to(figures).as_posix())}</figcaption></figure>' for p in sorted(figures.rglob('*.png')))
    document='<!doctype html><html lang="ko"><meta charset="utf-8"><title>환자 적응형 ECG 실험</title><style>body{font-family:sans-serif;margin:32px;line-height:1.6}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:6px}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>환자 적응형 ECG 실험</h1>'+overall.to_html(index=False,na_rep='N/A')+stable.to_html(index=False,na_rep='N/A')+'<pre>'+html.escape(markdown)+'</pre>'+image_tags+'</html>'
    (reports/'experiment_report.html').write_text(document,encoding='utf-8')
    synthetic=read_json(root/'RUN.json').get('synthetic',False) if (root/'RUN.json').exists() else None
    save_json(reports/'report_state.json',dict(status='PASS',completed_adaptive_tests=sum(1 for n,k in predictions if n!='Baseline'),
               total_adaptive_tests=20,baseline_import=baseline_status,synthetic=synthetic))
    log('Report: '+str((reports/'experiment_report.html').resolve()))
    return table


def make_figures(root,table,overall,patients):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=Path(root)/'figures'
    names=list(MODELS)
    def bar(filename,title,metric,keys=('A','B'),subset=None):
        labels=list(subset or names)
        fig,ax=plt.subplots(figsize=(max(9,len(labels)*.8),4))
        for j,key in enumerate(keys):
            values=[]; counts=[]
            for name in labels:
                part=table[(table.model==name)&(table.dataset==key)]
                value=part.iloc[0].get(metric,np.nan) if len(part) else np.nan
                values.append(value); counts.append(int(part.iloc[0].get('total',0)) if len(part) and pd.notna(part.iloc[0].get('total')) else 0)
            x=np.arange(len(labels))+(j-(len(keys)-1)/2)*.35
            ax.bar(x,np.asarray(values,dtype=float)*100,width=.32,label=key)
            for xx,value,count in zip(x,values,counts):
                if pd.isna(value): ax.text(xx,1,'N/A',ha='center',rotation=90,fontsize=7)
                else: ax.text(xx,value*100+1,f'n={count}',ha='center',rotation=90,fontsize=6)
        ax.set_xticks(range(len(labels)),labels,rotation=35); ax.set_ylabel(metric+' (%)'); ax.set_title(title); ax.legend(); ax.set_ylim(0,112)
        fig.tight_layout(); fig.savefig(figures/filename,dpi=130); plt.close(fig)
    bar('macro_f1_comparison.png','A/B Macro-F1', 'macro_f1')
    bar('s_recall_comparison.png','Dataset B: S Recall','S_recall',('B',))
    bar('s_f1_comparison.png','Dataset B: S F1','S_f1',('B',))
    bar('w5_fusion_comparison.png','W5 fusion comparison','macro_f1',subset=['W5','W5-T','W5-D'])
    bar('w6_fusion_comparison.png','W6 fusion comparison','macro_f1',subset=['W6','W6-T','W6-D'])
    fig,ax=plt.subplots(figsize=(10,4)); gaps=overall.set_index('Model').reindex(names)['A/B Gap (pp)']
    ax.bar(names,gaps.to_numpy(dtype=float)); ax.set_ylabel('A minus B Macro-F1 (percentage points)'); ax.tick_params(axis='x',rotation=35)
    for i,v in enumerate(gaps):
        if pd.isna(v): ax.text(i,0,'N/A',ha='center')
    ax.set_xlim(-.6,len(names)-.4)
    if not gaps.notna().any(): ax.set_ylim(-1,1)
    ax.set_title('Different A/B test populations: descriptive gap'); fig.tight_layout(); fig.savefig(figures/'ab_gap_comparison.png',dpi=130); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4)); plotted=False
    if len(patients):
        for name in names:
            part=patients[(patients.model==name)&(patients.dataset=='B')&(patients.S_support>0)]
            if len(part): ax.scatter([name]*len(part),part.S_recall*100,label=f'{name} ({len(part)} patients)'); plotted=True
    if not plotted: ax.text(.5,.5,'N/A: no completed patient results',ha='center',transform=ax.transAxes)
    ax.set_ylabel('S Recall (%)'); ax.set_title('Dataset B patients with S support > 0'); ax.tick_params(axis='x',rotation=35)
    fig.tight_layout(); fig.savefig(figures/'patient_s_recall.png',dpi=130); plt.close(fig)
    for row in table.itertuples():
        folder=Path(root)/'experiments'/f'{row.model}_{row.dataset}'
        if (folder/'training_history.csv').exists():
            h=pd.read_csv(folder/'training_history.csv')
            fig,axes=plt.subplots(1,2,figsize=(10,3))
            axes[0].plot(h.epoch,h.train_loss,label='Train'); axes[0].plot(h.epoch,h.validation_loss,label='Validation'); axes[0].legend(); axes[0].set_title('Cross entropy loss')
            axes[1].plot(h.epoch,h.validation_macro_f1*100); axes[1].set_title('Validation Macro-F1 (%)')
            fig.suptitle(f'{row.model} Dataset {row.dataset}'); fig.tight_layout()
            path=figures/'training_curves'; path.mkdir(exist_ok=True); fig.savefig(path/f'{row.model}_{row.dataset}.png',dpi=130); plt.close(fig)
        if (folder/'test'/'COMPLETE.json').exists():
            m=verify_evaluation(folder/'test'); cm=np.array(m['confusion_matrix'])
            fig,ax=plt.subplots(figsize=(4,4)); ax.imshow(cm,cmap='Blues')
            for i in range(3):
                for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
            ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='True',title=f'{row.model} {row.dataset} n={cm.sum()}')
            path=figures/'confusion_matrices'; path.mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(path/f'{row.model}_{row.dataset}.png',dpi=130); plt.close(fig)
