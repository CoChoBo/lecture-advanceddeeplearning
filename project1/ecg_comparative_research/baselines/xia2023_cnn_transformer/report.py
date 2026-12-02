from pathlib import Path
import numpy as np
import pandas as pd
from .utils import CLASSES, read_json, save_json, sha


def generate_comparison(baseline):
    baseline=Path(baseline)
    reports=baseline/'reports'; reports.mkdir(exist_ok=True)
    figures=reports/'figures'; figures.mkdir(exist_ok=True)
    results={}; histories={}
    for key,name in [('A','intra_patient'),('B','inter_patient')]:
        folder=baseline/'experiments'/name
        completion=read_json(folder/'evaluation'/'COMPLETE.json')
        if completion['status']!='PASS': raise ValueError('Both final evaluations are required')
        for relative,expected in completion['hashes'].items():
            if sha(folder/'evaluation'/relative)!=expected: raise ValueError('Changed final evaluation')
        results[key]=read_json(folder/'evaluation'/'metrics.json')
        histories[key]=pd.read_csv(folder/'training_history.csv')
    prep=read_json(reports/'preprocessing_summary.json')
    audit=read_json(reports/'preflight.json')
    rows=[]
    for title,extract in [
        ('Multiclass Accuracy',lambda m:m['accuracy']),('Macro-F1',lambda m:m['macro_f1']),
        ('N F1',lambda m:m['per_class']['N']['f1']),('S Precision',lambda m:m['per_class']['S']['precision']),
        ('S Recall',lambda m:m['per_class']['S']['recall']),('S F1',lambda m:m['per_class']['S']['f1']),
        ('V F1',lambda m:m['per_class']['V']['f1']),('Training Time (s)',lambda m:m['training_wall_seconds']),
        ('Inference Time (s)',lambda m:m['inference_wall_seconds']),
        ('Mean one-vs-rest Accuracy',lambda m:m['mean_one_vs_rest_accuracy']),
        ('Test coverage',lambda m:m['evaluation_coverage'])]:
        rows.append(dict(Metric=title,Intra_patient=extract(results['A']),Inter_patient=extract(results['B'])))
    table=pd.DataFrame(rows)
    table.to_csv(reports/'baseline_comparison.csv',index=False)
    lines=['# Xia 2023 baseline comparison','','| Metric | Intra-patient | Inter-patient |','|---|---|---|']
    lines += [f'| {r.Metric} | {r.Intra_patient:.6f} | {r.Inter_patient:.6f} |' for r in table.itertuples()]
    lines += ['', '## Interpretation and denominators',
        'A and B have different Test records/patients/class distributions. A includes 201 and B excludes it. Differences cannot be attributed solely to patient separation.',
        'Metrics count each successfully preprocessed original target beat once. Coverage and exclusions must accompany all metrics. No fabricated results or paper scores are substituted.',
        'Multiclass accuracy is trace(confusion matrix)/total. Paper Eq19 is one-vs-rest accuracy; its class mean is reported separately.',
        'Training time sums train+validation epoch wall time, excluding preprocessing and checkpoint writes. Inference wall time includes batched data loading, transfers, forward passes and probability aggregation; excludes loading weights/preprocessing and metrics computation.',
        '', '## S-class analysis']
    for key,name in [('A','Intra-patient'),('B','Inter-patient')]:
        m=results[key]; s=m['per_class']['S']; cm=np.asarray(m['confusion_matrix'])
        lines += [f"{name}: S support={s['support']}, precision={s['precision']:.6f}, recall={s['recall']:.6f}, F1={s['f1']:.6f}. S predicted as N={int(cm[1,0])}, S predicted as V={int(cm[1,2])}, N/V predicted as S={int(cm[0,1]+cm[2,1])}."]
    lines += ['', '## Effective inputs', '', '| Dataset | Split | Phase1 targets | Valid unique beats | Windows | Excluded | Coverage |', '|---|---|---|---|---|---|---|']
    for key in ['A','B']:
        for split in ['train','validation','test']:
            p=prep[key][split]
            lines.append(f"| {key} | {split} | {p['phase1_target_beats']} | {p['valid_unique_beats']} | {p['sequence_windows']} | {p['excluded_beats']} | {p['coverage']:.6f} |")
    lines += ['', 'Per-split original class/patient/record counts are stored in preflight.json; exclusions and retained IDs in cache/<A|B>/<split>/.']
    (reports/'baseline_comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,key in zip(axes,['A','B']):
        h=histories[key]
        ax.plot(h.epoch,h.train_loss,label='Train')
        ax.plot(h.epoch,h.validation_loss,label='Validation')
        ax.set(title=key+' Loss',xlabel='Epoch',ylabel='Focal loss'); ax.legend()
    fig.savefig(figures/'loss_curves.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for key in ['A','B']: ax.plot(histories[key].epoch,histories[key].validation_macro_f1,label=key)
    ax.set(xlabel='Epoch',ylabel='Validation Macro-F1'); ax.legend()
    fig.savefig(figures/'validation_macro_f1.png',dpi=160); plt.close(fig)
    for file,labels,extract in [
        ('class_f1.png',CLASSES,lambda m:[m['per_class'][c]['f1'] for c in CLASSES]),
        ('S_precision_recall.png',['S Precision','S Recall'],lambda m:[m['per_class']['S']['precision'],m['per_class']['S']['recall']])]:
        fig,ax=plt.subplots(figsize=(7,4),layout='constrained'); x=np.arange(len(labels))
        for offset,key in [(-.18,'A'),(.18,'B')]: ax.bar(x+offset,extract(results[key]),width=.36,label=key)
        ax.set_xticks(x,labels); ax.set_ylim(0,1); ax.legend()
        fig.savefig(figures/file,dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,key in zip(axes,['A','B']):
        cm=np.asarray(results[key]['confusion_matrix']); ax.imshow(cm,cmap='Blues')
        for i in range(3):
            for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        ax.set_xticks(range(3),CLASSES); ax.set_yticks(range(3),CLASSES)
        ax.set(xlabel='Predicted',ylabel='True',title=key+' Test confusion matrix')
    fig.savefig(figures/'confusion_matrices.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    original=pd.DataFrame(audit['split_statistics'])
    for ax,key in zip(axes,['A','B']):
        g=original[original.dataset.eq(key)].set_index('split').loc[['train','validation','test']]
        bottom=np.zeros(3)
        for c in CLASSES:
            ax.bar(g.index,g[c],bottom=bottom,label=c); bottom+=g[c].to_numpy()
        ax.set(title=key+' original manifest class counts',ylabel='Beats'); ax.legend()
    fig.savefig(figures/'dataset_class_distribution.png',dpi=160); plt.close(fig)
    save_json(reports/'comparison_complete.json',dict(status='PASS',evaluations={k:results[k]['total'] for k in results}))
    return table
