"""Pilot timing/diagnostics and final comparable-beat M0/M1/M2 research summaries."""
from pathlib import Path
import html
import base64
import numpy as np
import pandas as pd
from .core import CLASSES,read_json,save_json,sha,log
from .storage import verify_evaluation
from .statistics import extended_metrics


def pilot_report(root,config):
    root=Path(root); rows=[]; reviews={}
    for name in ['M0','M1','M2']:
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
        main_training_started=any((root/'experiments'/name/'TRAINING_COMPLETE.json').exists() for name in ['M0','M1','M2']),
        main_requires_explicit_user_approval=not config.get('execution',{}).get('training_authorized',False))
    save_json(reports/'pilot_review.json',result)
    text=['# M0/M1/M2 짧은 학습 보고서','Dataset B만 사용. Test는 아직 평가하지 않았다.',
          f'{config["pilot_epochs"]}epoch는 구조·손실·예측 분포·실행시간을 확인하는 단계이며 성능 우열을 확정하지 않는다.',
          pd.DataFrame(rows).to_string(index=False) if rows else '아직 Pilot 결과가 없다.',
          '진단: '+str(reviews),
          f'최근 Epoch 시간으로 계산한 세 모델 잔여 최대 예산: {result["remaining_max_budget_seconds"]/3600:.2f}시간. Early Stopping으로 줄어들 수 있으며 보장 시간이 아니다.',
          f'본 학습은 Pilot을 포함해 총{config["max_epochs"]}epoch까지다. Pilot {config["pilot_epochs"]}epoch를 별도로 더하지 않는다. 세 모델 모두 같은 설정이다.',
          '사용자 본 학습 승인이 반영되어 진단 PASS이면 자동으로 계속한다.' if config.get('execution',{}).get('training_authorized',False) else
          '사용자에게 실행 시간과 진단을 보고한 뒤 승인받아 --train --approve-main-training을 실행한다.']
    (reports/'pilot_report.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    return result


def metrics_from_predictions(frame):
    y=frame.true_label.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=int)
    p=frame[['probability_'+c for c in CLASSES]].to_numpy(dtype=float)
    return extended_metrics(y,p)[0]


def generate(root,baseline=None,grid=None):
    root=Path(root); reports=root/'reports'; reports.mkdir(exist_ok=True)
    figures=root/'figures'; figures.mkdir(exist_ok=True)
    rows=[]; predictions={}; attention_summary=None
    for name in ['M0','M1','M2']:
        folder=root/'experiments'/name; row=dict(model=name,status='NOT_RUN',accuracy=np.nan,macro_f1=np.nan,
            weighted_f1=np.nan,S_precision=np.nan,S_recall=np.nan,S_f1=np.nan,V_f1=np.nan,total=np.nan,coverage=np.nan)
        if (folder/'status.json').exists(): row['status']=read_json(folder/'status.json')['status']
        if (folder/'model_structure.json').exists(): row['parameter_count']=read_json(folder/'model_structure.json')['parameter_count']
        if (folder/'TRAINING_COMPLETE.json').exists():
            state=read_json(folder/'TRAINING_COMPLETE.json')
            row.update(best_epoch=state['best_epoch'],training_seconds=state['training_seconds'])
        if (folder/'test'/'COMPLETE.json').exists():
            m=verify_evaluation(folder/'test'); row.update(status='COMPLETED',accuracy=m['accuracy'],macro_f1=m['macro_f1'],weighted_f1=m['weighted_f1'],
                total=m['total'],coverage=m['coverage']['coverage'],inference_seconds=m['inference_seconds'])
            for c in CLASSES:
                row.update({c+'_'+k:v for k,v in m['per_class'][c].items()})
            predictions[name]=pd.read_csv(folder/'test'/'beat_predictions.csv',dtype={'beat_id':str})
        rows.append(row)
    table=pd.DataFrame(rows); table.to_csv(reports/'comparison_summary.csv',index=False)
    if len(predictions)==3:
        a=predictions['M0']
        for name in ['M1','M2']:
            b=predictions[name]
            if a.beat_id.tolist()!=b.beat_id.tolist() or a.true_label.tolist()!=b.true_label.tolist():
                raise ValueError('M0/M1/M2 Test population mismatch')
    imports=[]
    if baseline:
        path=Path(baseline)/'experiments'/'inter_patient'/'evaluation'
        if (path/'COMPLETE.json').exists():
            verify_evaluation(path)
            predictions['Xia Baseline']=pd.read_csv(path/'beat_predictions.csv',dtype={'beat_id':str})
            imports.append(dict(model='Xia Baseline',path=str(path),status='IMPORTED'))
        else: imports.append(dict(model='Xia Baseline',path=str(path),status='NO_RESULTS'))
    if grid:
        g=Path(grid)
        path=g/'reports'/'selected_top6.json'
        if path.exists():
            # Freeze the first B configuration already selected on Validation, never Test maximum.
            candidates=[s for s in read_json(path)['selected'] if s['dataset']=='B']
            if candidates:
                name=candidates[0]['id']; evaluation=g/'experiments'/name/'test'
                if (evaluation/'COMPLETE.json').exists():
                    verify_evaluation(evaluation)
                    frame=pd.read_csv(evaluation/'beat_predictions.csv',dtype={'beat_id':str})
                    frame=frame.rename(columns={'aami_class':'true_label','prediction':'predicted_label'})
                    predictions['Grid Val-best']=frame
                    imports.append(dict(model='Grid Val-best',experiment_id=name,path=str(evaluation),status='IMPORTED'))
    common=[]
    if any(name in predictions for name in ['M0','M1','M2']):
        ids=set.intersection(*(set(f.beat_id) for f in predictions.values()))
        truth=None
        for name,frame in predictions.items():
            subset=frame[frame.beat_id.isin(ids)].sort_values('beat_id')
            if not len(subset): continue
            if truth is None: truth=subset.true_label.tolist()
            elif truth!=subset.true_label.tolist(): raise ValueError('Common beat truth differs')
            m=metrics_from_predictions(subset)
            common.append(dict(model=name,total=m['total'],accuracy=m['accuracy'],macro_f1=m['macro_f1'],
                S_precision=m['per_class']['S']['precision'],S_recall=m['per_class']['S']['recall'],S_f1=m['per_class']['S']['f1'],
                V_f1=m['per_class']['V']['f1']))
    pd.DataFrame(common).to_csv(reports/'common_beat_metrics.csv',index=False)
    if 'M0' in predictions:
        rr=predictions['M0'][['true_label','rr_ratio_prev','rr_ratio_normal','rr_ratio_prev_raw','rr_ratio_normal_raw']]
        rr.groupby('true_label').agg(['mean','median','std','min','max','count']).to_csv(reports/'relative_RR_class_distribution.csv')
    if (root/'experiments'/'M2'/'test'/'attention_analysis.csv').exists():
        attention_summary=pd.read_csv(root/'experiments'/'M2'/'test'/'attention_class_summary.csv',header=[0,1],index_col=0)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name in ['M0','M1','M2']:
        folder=root/'experiments'/name
        if (folder/'train_history.csv').exists():
            h=pd.read_csv(folder/'train_history.csv')
            fig,axes=plt.subplots(1,2,figsize=(10,3))
            axes[0].plot(h.epoch,h.train_loss,label='Train'); axes[0].plot(h.epoch,h.validation_loss,label='Validation'); axes[0].legend(); axes[0].set_title('Weighted CE')
            axes[1].plot(h.epoch,h.validation_macro_f1*100); axes[1].set_title('Validation Macro-F1 (%)')
            fig.suptitle(name+' Dataset B'); fig.tight_layout(); fig.savefig(figures/(name+'_curves.png'),dpi=140); plt.close(fig)
        if (folder/'test'/'COMPLETE.json').exists():
            m=verify_evaluation(folder/'test'); cm=np.array(m['confusion_matrix'])
            fig,ax=plt.subplots(figsize=(4,4)); ax.imshow(cm,cmap='Blues')
            for i in range(3):
                for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
            ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='True',title=f'{name} B n={cm.sum()}')
            fig.tight_layout(); fig.savefig(folder/'test'/'confusion_matrix.png',dpi=140); plt.close(fig)
            # Add this derived figure to evaluation integrity inventory.
            state=read_json(folder/'test'/'COMPLETE.json'); state['hashes']['confusion_matrix.png']=sha(folder/'test'/'confusion_matrix.png'); save_json(folder/'test'/'COMPLETE.json',state)
    fig,axes=plt.subplots(1,2,figsize=(8,3))
    for ax,metric in zip(axes,['macro_f1','S_recall']):
        vals=[r.get(metric,np.nan) for r in rows]; ax.bar(['M0','M1','M2'],np.array(vals,dtype=float)*100)
        ax.set_title('Dataset B '+metric+' (%)'); ax.set_ylim(0,105); ax.set_xlim(-.6,2.6)
        for i,v in enumerate(vals):
            ax.text(i,2 if pd.isna(v) else v*100+2,'N/A' if pd.isna(v) else f'{v*100:.2f}',ha='center')
    fig.tight_layout(); fig.savefig(figures/'m0_m1_m2_comparison.png',dpi=140); plt.close(fig)
    coverage={s:read_json(root/'inputs'/'B'/s/'coverage.json') for s in ['train','validation','test'] if (root/'inputs'/'B'/s/'coverage.json').exists()}
    text=['# 환자 정상 기준 M0/M1/M2 비교','Dataset B만 사용. M0=CNN+두 상대 RR(형태 기준 없음), M1=Mean Prototype, M2=현재 Query가 선택하는 정상 기준 가중합.',
          table.to_string(index=False,na_rep='N/A'),'## 전체 평가 및 Coverage',str(coverage),
          '## 동일 원본 beat_id 교집합',pd.DataFrame(common).to_string(index=False) if common else '공통 박동 비교가 아직 불가능하므로 직접 개선을 주장하지 않는다.',
          '## 구조 및 해석','CNN3와 MLP 출력층의 초기값은 세 모델에서 동일하다. M0는130→128→3, M1/M2는514→128→3이며 M1/M2의 전체 MLP 초기값도 동일하다. Seed42/배치/Train 가중 CE/예산은 공통이다. M2는 M1보다 Q/K 파라미터32768개가 추가된다.',
          'M2은4-head Q/K softmax의 head 평균으로 원래 정상 임베딩을 가중합한다. V/O projection은 사용하지 않아 비교 공간과 dead parameter 문제를 피한다. dropout0.1은 projected Q/K에 적용하여 정상 가중치의 합을1로 유지한다.',
          'Oracle: 세션 첫 연속정상5개 정답을 사용한다. 초기5개와 그 이전은 제외하며 이후 모든 유효 N/S/V를 독립 분류한다. 정상파형은 고정하되 Train은 매 Forward 최신 CNN으로 인코딩, Eval만 동일 가중치 pass 안에서 캐싱한다. M0도 정상 RR과 같은 평가 집합을 위해 초기 정상 구간을 사용하므로 완전히 비개인화된 모델은 아니다.',
          'RR 입력은 RR_t/(RR_(t-1)+eps), RR_t/(초기5개 사이4RR 중앙값+eps)이다. Train의0.1/99.9분위로만 클리핑 기준을 정한다. 절대 RR은 추적용 metadata일 뿐 모델 입력이 아니다.',
          'Train-only RR clipping: '+str(read_json(root/'rr_clipping.json') if (root/'rr_clipping.json').exists() else 'not supplied in this isolated test fixture'),
          '기존 T-wave280점 입력 유지. 관측구간 종료 후 분류이며 다음 박동 ECG/RR_next를 추가 입력하지 않는다. 기존 delineation의 다음 R-peak/양방향 평활화 때문에 엄격한 온라인 인과성을 주장하지 않는다.',
          '## Attention 탐색 분석',attention_summary.to_string() if attention_summary is not None else 'Test 완료 후 M2 attention_analysis.csv에 가중치/Entropy/거리 저장.',
          'Attention은 정상/비정상 확률이나 의학적 이상 점수가 아니다. Softmax는 다섯 기준 사이의 상대 가중치다. 클래스별 Entropy/거리는 탐색적으로만 해석한다.',
          '## 제한','단일 Seed, Oracle 정상 초기화, Coverage 변화, 추가 파라미터 효과가 있다. M2 우위가 나타나더라도 더 큰 파라미터 수/선택편향/개별 환자 분포를 고려한다. 기존 Baseline/Grid와는 Loss/예산/평가 집합이 달라 full/common 평가를 구분한다. Test로 추가 구조나 하이퍼파라미터를 선택하지 않는다.']
    if len(rows)==3 and all(r.get('status')=='COMPLETED' for r in rows):
        text.append(f'관측된 M2-M1 Test Macro-F1 차이: {(rows[2]["macro_f1"]-rows[1]["macro_f1"])*100:+.3f}pp. 통계적 유의성을 검증한 차이는 아니다.')
    else: text.append('아직 M0/M1/M2 최종 Test가 모두 없어 성능 우열을 판단하지 않는다.')
    content='\n\n'.join(text)+'\n'; (reports/'comparison_summary.md').write_text(content,encoding='utf-8')
    images=''.join('<img style="max-width:100%" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">' for p in sorted(figures.glob('*.png')))
    document='<!doctype html><html lang="ko"><meta charset="utf-8"><title>M0/M1/M2 ECG</title><style>body{font-family:sans-serif;margin:30px}pre{white-space:pre-wrap}</style><h1>M0/M1/M2 ECG</h1>'+table.to_html(index=False,na_rep='N/A')+images+'<pre>'+html.escape(content)+'</pre></html>'
    (reports/'comparison_summary.html').write_text(document,encoding='utf-8')
    save_json(reports/'report_status.json',dict(completed_test_models=sum(r.get('status')=='COMPLETED' for r in rows),planned=3,imports=imports))
    log('Report: '+str((reports/'comparison_summary.html').resolve()))
    return table
