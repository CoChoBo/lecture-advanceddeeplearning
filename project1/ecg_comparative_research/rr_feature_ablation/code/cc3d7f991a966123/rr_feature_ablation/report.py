"""Pilot timing/diagnostics and final comparable-beat R0/R1/R2 research summaries."""
from pathlib import Path
import html
import base64
import numpy as np
import pandas as pd
from .core import CLASSES,read_json,save_json,sha,log
from .storage import verify_evaluation
from .statistics import extended_metrics


def generate(root,baseline=None,grid=None):
    """No Test ranking: selection remains strictly Validation Macro-F1."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root); reports=root/'reports'; reports.mkdir(exist_ok=True)
    figures=root/'figures'; figures.mkdir(exist_ok=True)
    rows=[]; predictions={}; patients=[]
    for name in ['R0','R1','R2']:
        folder=root/'experiments'/name
        row=dict(model=name,status='NOT_RUN',macro_f1=np.nan,S_precision=np.nan,S_recall=np.nan,S_f1=np.nan,V_f1=np.nan,N_to_S_FP=np.nan)
        if (folder/'TRAINING_COMPLETE.json').exists():
            state=read_json(folder/'TRAINING_COMPLETE.json')
            row.update(best_epoch=state['best_epoch'],validation_macro_f1=state['best_validation_macro_f1'],training_seconds=state['training_seconds'],parameter_count=state['parameter_count'])
        if (folder/'test'/'COMPLETE.json').exists():
            result=verify_evaluation(folder/'test'); cm=np.asarray(result['confusion_matrix'])
            row.update(status='COMPLETED',accuracy=result['accuracy'],macro_f1=result['macro_f1'],weighted_f1=result['weighted_f1'],
                total=result['total'],coverage=result['coverage']['coverage'],S_TP=int(cm[1,1]),N_to_S_FP=int(cm[0,1]),
                V_to_S_FP=int(cm[2,1]),S_to_N=int(cm[1,0]),S_to_V=int(cm[1,2]),total_S_predictions=int(cm[:,1].sum()))
            for c in CLASSES:
                row.update({c+'_'+k:v for k,v in result['per_class'][c].items()})
            pred=pd.read_csv(folder/'test'/'beat_predictions.csv',dtype={'beat_id':str,'record_id':str,'patient_group_id':str})
            predictions[name]=pred
            for identifier,g in pred.groupby('patient_group_id'):
                y=g.true_label.map(dict(N=0,S=1,V=2)).to_numpy(int)
                m,_=extended_metrics(y,g[['probability_'+c for c in CLASSES]].to_numpy(float))
                patients.append(dict(model=name,patient_group_id=identifier,total=len(g),S_support=int((y==1).sum()),
                    S_precision=m['per_class']['S']['precision'],S_recall=m['per_class']['S']['recall'],S_f1=m['per_class']['S']['f1'],
                    N_to_S_FP=int(np.asarray(m['confusion_matrix'])[0,1]),macro_f1=m['macro_f1']))
            fig,ax=plt.subplots(figsize=(4,4)); ax.imshow(cm,cmap='Blues')
            for i in range(3):
                for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
            ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='True',title=name+' Dataset B')
            fig.tight_layout(); fig.savefig(figures/(name+'_confusion_matrix.png'),dpi=140); plt.close(fig)
        if (folder/'train_history.csv').exists():
            h=pd.read_csv(folder/'train_history.csv'); fig,axes=plt.subplots(1,2,figsize=(9,3))
            for key in ['train_loss','validation_loss']: axes[0].plot(h.epoch,h[key],label=key)
            axes[0].legend(); axes[1].plot(h.epoch,h.validation_macro_f1); axes[1].set_ylabel('Validation Macro-F1')
            for ax in axes: ax.set_xlabel('Epoch')
            fig.suptitle(name); fig.tight_layout(); fig.savefig(figures/(name+'_history.png'),dpi=140); plt.close(fig)
        rows.append(row)
    if len(predictions)==3:
        a=predictions['R0']
        for name in ['R1','R2']:
            b=predictions[name]
            if a.beat_id.tolist()!=b.beat_id.tolist() or a.true_label.tolist()!=b.true_label.tolist(): raise ValueError('Variant Test IDs/truth differ')
            changed=b.copy(); changed['R0_prediction']=a.predicted_label.to_numpy()
            changed=changed[changed.predicted_label.ne(changed.R0_prediction)]
            changed['rescued_S']=changed.true_label.eq('S')&changed.R0_prediction.eq('N')&changed.predicted_label.eq('S')
            changed['new_N_to_S_FP']=changed.true_label.eq('N')&changed.R0_prediction.ne('S')&changed.predicted_label.eq('S')
            changed.to_csv(reports/(name+'_changed_predictions_vs_R0.csv'),index=False)
        save_json(reports/'same_test_ids_verified.json',dict(status='PASS',total=len(a),beat_ids_sha256=sha(root/'inputs'/'B'/'test'/'common_evaluation_ids.csv')))
    pd.DataFrame(patients).to_csv(reports/'patient_S_analysis.csv',index=False)
    table=pd.DataFrame(rows); table.to_csv(reports/'comparison_summary.csv',index=False)
    if 'validation_macro_f1' in table and table.validation_macro_f1.notna().all():
        selected=table.sort_values('validation_macro_f1',ascending=False,kind='stable').iloc[0]
        save_json(reports/'validation_selected_model.json',dict(model=selected.model,selection='Validation Macro-F1 only',test_not_used=True))
    counts=[]
    for split in ['train','validation','test']:
        path=root/'inputs'/'B'/split/'beats.csv'
        if not path.exists(): continue
        m=pd.read_csv(path); target=m.evaluation_eligible.astype(str).str.lower().eq('true'); m=m[target]
        coverage=read_json(path.parent/'coverage.json')
        counts.append(dict(split=split,total=len(m),coverage=coverage['coverage'],**m.aami_class.value_counts().to_dict()))
        keys=['rr_absolute_raw','rr_ratio_prev_raw','rr_ratio_normal_raw']
        if all(k in m for k in keys):
            m.groupby('aami_class')[keys].agg(['count','mean','median','std','min','max']).to_csv(reports/(split+'_RR_class_distribution.csv'))
            if split=='test':
                fig,axes=plt.subplots(1,3,figsize=(12,3))
                for ax,key in zip(axes,keys):
                    for c in CLASSES:
                        values=m.loc[m.aami_class.eq(c),key].to_numpy(float)
                        if len(values): ax.hist(values,bins=60,density=True,histtype='step',label=c)
                    ax.set_title(key); ax.legend()
                fig.tight_layout(); fig.savefig(figures/'test_RR_distribution.png',dpi=140); plt.close(fig)
    pd.DataFrame(counts).to_csv(reports/'split_counts_coverage.csv',index=False)
    text=['# RR 특징 비교 — Dataset B',
        '탐색적 후속 실험이다. 기존 Test를 여러 차례 확인한 연구이므로 독립적인 확증 결과로 주장하지 않는다.',
        'R0: 두 상대 RR. R1: 절대 RR(초)+두 상대 RR. R2: 과거부터 현재까지 정상 RR로 나눈 5개 RR+두 상대 RR. 현재 이후 RR 입력 없음.',
        '기존 M1 CNN3/정상 평균 Prototype/차이 특징/MLP를 유지한다. 첫 Linear 입력만 514/515/519로 다르다. 같은 초기 CNN·출력층 Seed, Train 가중 CE, 배치128, AdamW3e-4/WD1e-4, 총30epoch(3epoch pilot 포함), patience7.',
        'Oracle: 첫 연속 N5개의 정답으로 정상 기준을 초기화한다. 정상 기준과 그 이전은 제외한다. 정상 기준 파형은 고정하며 학습 Forward마다 최신 CNN으로 재계산한다.',
        'RR clipping은 공통 Train 대상에서만 계산한다. 원본 Manifest와 파형 캐시는 읽기 전용이다. R2 현재 RR 정규화 값과 normal ratio는 의도적으로 중복된다.',
        table.to_string(index=False,na_rep='N/A'),pd.DataFrame(counts).to_string(index=False),
        'S Recall 상승만으로 개선을 주장하지 않는다. S Precision/F1, N→S FP, S support 및 환자별 분포를 함께 확인한다. 단일 Seed이며 통계적 유의성을 검증하지 않았다.']
    if len(predictions)==3:
        base=rows[0]
        text.append(f'R0 Test Macro-F1={base["macro_f1"]*100:.2f}%, S F1={base["S_f1"]*100:.2f}%, N→S FP={base["N_to_S_FP"]}.')
        for row in rows[1:]:
            text.append(f'{row["model"]}의 R0 대비 Test Macro-F1 차이={(row["macro_f1"]-base["macro_f1"])*100:+.2f}pp, S F1 차이={(row["S_f1"]-base["S_f1"])*100:+.2f}pp, N→S FP 변화={row["N_to_S_FP"]-base["N_to_S_FP"]:+d}.')
        text.append('위 차이는 관측된 탐색 결과이며 미래 환자에서의 개선이나 RR 표현의 보편적 우월성을 보장하지 않는다.')
    else: text.append('아직 본 학습 및 Test 결과가 완성되지 않았다. 성능 결론을 작성하지 않는다.')
    content='\n\n'.join(text)+'\n'; (reports/'comparison_summary.md').write_text(content,encoding='utf-8')
    images=''.join('<h3>'+p.stem+'</h3><img style="max-width:100%" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">' for p in sorted(figures.glob('*.png')))
    (reports/'comparison_summary.html').write_text('<meta charset="utf-8"><h1>RR feature ablation</h1>'+table.to_html(index=False,na_rep='N/A')+'<pre style="white-space:pre-wrap">'+html.escape(content)+'</pre>'+images,encoding='utf-8')
    return rows


def pilot_report(root,config):
    root=Path(root); rows=[]; reviews={}
    for name in ['R0','R1','R2']:
        folder=root/'experiments'/name
        if not (folder/'PILOT_COMPLETE.json').exists(): continue
        state=read_json(folder/'PILOT_COMPLETE.json'); all_history=read_json(folder/'history.json')
        history=[r for r in all_history if r['epoch']<=config['pilot_epochs']]
        recent=history[-min(3,len(history)):]; seconds=float(np.median([r['epoch_seconds'] for r in recent]))
        rows.append(dict(model=name,epochs=history[-1]['epoch'],mean_epoch_seconds=float(np.mean([r['epoch_seconds'] for r in history])),
            recent_median_epoch_seconds=seconds,best_validation_macro_f1=state['best_validation_macro_f1'],
            validation_S_f1=history[-1]['validation_S_f1'],validation_V_f1=history[-1]['validation_V_f1'],
            prediction_counts=str(history[-1]['validation_prediction_counts']),
            parameter_count=state['parameter_count'],gpu_peak_allocated_MiB=max(r['gpu_peak_allocated_MiB'] for r in history),
            completed_epochs_all_stages=all_history[-1]['epoch'],
            maximum_remaining_training_seconds=0. if (folder/'TRAINING_COMPLETE.json').exists() else max(config['max_epochs']-all_history[-1]['epoch'],0)*seconds,
            review_status=state['diagnostics']['status']))
        reviews[name]=state['diagnostics']
    reports=root/'reports'; reports.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(reports/'pilot_summary.csv',index=False)
    complete=len(rows)==3
    status='PASS' if complete and all(r['review_status']=='PASS' for r in rows) else 'REVIEW_REQUIRED' if complete else 'INCOMPLETE'
    result=dict(status=status,models=reviews,remaining_max_budget_seconds=sum(r['maximum_remaining_training_seconds'] for r in rows),
        based_on='measured recent pilot epoch Train+Validation wall time on this device; no Early Stopping savings assumed',
        main_training_started=any((root/'experiments'/name/'TRAINING_COMPLETE.json').exists() for name in ['R0','R1','R2']),
        main_requires_explicit_user_approval=not config.get('execution',{}).get('training_authorized',False))
    save_json(reports/'pilot_review.json',result)
    text=['# R0/R1/R2 짧은 학습 보고서','Dataset B만 사용. Test는 아직 평가하지 않았다.',
          f'{config["pilot_epochs"]}epoch는 구조·손실·예측 분포·실행시간을 확인하는 단계이며 성능 우열을 확정하지 않는다.',
          pd.DataFrame(rows).to_string(index=False) if rows else '아직 Pilot 결과가 없다.',
          '진단: '+str(reviews),
          f'최근 Epoch 시간으로 계산한 세 모델 잔여 최대 예산: {result["remaining_max_budget_seconds"]/3600:.2f}시간. Early Stopping으로 줄어들 수 있으며 보장 시간이 아니다.',
          f'본 학습은 Pilot을 포함해 총{config["max_epochs"]}epoch까지다. Pilot {config["pilot_epochs"]}epoch를 별도로 더하지 않는다. 세 모델 모두 같은 설정이다.',
          '사용자 본 학습 승인이 반영되어 진단 PASS이면 자동으로 계속한다.' if config.get('execution',{}).get('training_authorized',False) else
          '사용자에게 실행 시간과 진단을 보고한 뒤 승인받아 --train --approve-main-training을 실행한다.']
    (reports/'pilot_report.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    return result


