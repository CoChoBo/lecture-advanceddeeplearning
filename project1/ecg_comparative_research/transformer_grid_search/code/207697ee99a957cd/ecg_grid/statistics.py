"""Extended final unique-beat metrics; training selection metrics remain unchanged."""
import numpy as np
import pandas as pd
from pathlib import Path
from .core import CLASSES
from .xia_compat.utils import metrics


def ratio(a,b):
    return float(a/b) if b else None


def binary_curve(y,p):
    y=np.asarray(y,dtype=int); order=np.argsort(-p,kind='stable')
    scores=np.asarray(p)[order]; y=y[order]
    ends=np.r_[np.flatnonzero(np.diff(scores)),len(y)-1]
    tp=np.r_[0,np.cumsum(y)[ends]].astype(float)
    fp=np.r_[0,(ends+1)-np.cumsum(y)[ends]].astype(float)
    positives=int(y.sum()); negatives=len(y)-positives
    recall=tp/positives if positives else np.full(len(tp),np.nan)
    fpr=fp/negatives if negatives else np.full(len(tp),np.nan)
    precision=np.divide(tp,tp+fp,out=np.ones_like(tp),where=(tp+fp)>0)
    auc=float(np.sum(np.diff(fpr)*(recall[1:]+recall[:-1])/2)) if positives and negatives else None
    ap=float(np.sum(np.diff(recall)*precision[1:])) if positives else None
    return auc,ap,pd.DataFrame(dict(threshold=np.r_[np.nan,scores[ends]],fpr=fpr,recall=recall,precision=precision))


def extended_metrics(y,p):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float); pred=p.argmax(1)
    result=metrics(y,pred); cm=np.asarray(result['confusion_matrix']); n=len(y)
    reasons={}; curves={}
    for i,c in enumerate(CLASSES):
        row=result['per_class'][c]; tp=int(cm[i,i]); fn=int(cm[i].sum()-tp); fp=int(cm[:,i].sum()-tp); tn=n-tp-fn-fp
        auc,ap,curve=binary_curve(y==i,p[:,i]); curves[c]=curve
        row.update(tp=tp,tn=tn,fp=fp,fn=fn,sensitivity=ratio(tp,tp+fn),positive_predictive_value=ratio(tp,tp+fp),
            negative_predictive_value=ratio(tn,tn+fn),false_positive_rate=ratio(fp,fp+tn),false_negative_rate=ratio(fn,fn+tp),
            false_discovery_rate=ratio(fp,fp+tp),prevalence=(tp+fn)/n,predicted_prevalence=(tp+fp)/n,
            balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2 if tp+fn and tn+fp else None,
            matthews_correlation=ratio(tp*tn-fp*fn,float(np.sqrt(float(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))),
            roc_auc=auc,average_precision=ap)
        for key,value in row.items():
            if value is None: reasons[c+'_'+key]='Undefined: missing positive/negative class or zero denominator.'
    for key in ['precision','recall','f1','specificity','roc_auc','average_precision']:
        values=[result['per_class'][c][key] for c in CLASSES]
        for average in ['macro','weighted']:
            name=average+'_'+key
            result[name]=float(np.average(values,weights=None if average=='macro' else cm.sum(1))) if all(v is not None for v in values) else None
            if result[name] is None: reasons[name]='Undefined constituent class metric; no silent class omission.'
    for key in ['precision','recall','f1']: result['micro_'+key]=result['accuracy']
    result['balanced_accuracy']=float(np.mean([cm[i,i]/cm[i].sum() for i in range(3) if cm[i].sum()]))
    result['balanced_accuracy_present_classes']=int(np.count_nonzero(cm.sum(1)))
    expected=float(np.dot(cm.sum(0).astype(float),cm.sum(1).astype(float))/n**2)
    result['cohen_kappa']=ratio(result['accuracy']-expected,1-expected)
    result['matthews_correlation']=ratio(float(np.trace(cm)*n-np.dot(cm.sum(0).astype(float),cm.sum(1).astype(float))),
        float(np.sqrt((n**2-np.sum(cm.sum(0).astype(float)**2))*(n**2-np.sum(cm.sum(1).astype(float)**2)))))
    onehot=np.eye(3)[y]
    result['log_loss']=float(-np.log(np.clip(p[np.arange(n),y],1e-15,1)).mean())
    result['brier_score_multiclass']=float(np.square(p-onehot).sum(1).mean())
    result['micro_roc_auc'],result['micro_average_precision'],curves['micro']=binary_curve(onehot.ravel(),p.ravel())
    for key in ['cohen_kappa','matthews_correlation']:
        if result[key] is None: reasons[key]='Zero denominator: degenerate label/prediction distribution.'
    result['undefined_metric_reasons']=reasons
    result['metric_policy']='N/S/V argmax, one vote per unique beat; legacy precision/recall/F1 zero denominator=0. Other undefined metrics=null. AP is stepwise PR area, not trapezoidal PR-AUC. Micro P/R/F1 equal multiclass accuracy. No beat-IID confidence intervals.'
    return result,curves


def export_extended(folder,data,probabilities,result):
    folder=Path(folder); labels=np.asarray(data.labels); extra,curves=extended_metrics(labels,probabilities)
    result.update(extra)
    pd.DataFrame([{'metric':k,'value':v} for k,v in result.items() if v is None or isinstance(v,(int,float))]).to_csv(folder/'overall_metrics.csv',index=False)
    pd.DataFrame(result['per_class']).T.to_csv(folder/'one_vs_rest_metrics.csv',index_label='class')
    pd.DataFrame(list(result['undefined_metric_reasons'].items()),columns=['metric','reason']).to_csv(folder/'undefined_metrics.csv',index=False)
    cm=np.asarray(result['confusion_matrix'],dtype=float)
    for name,denom in [('true',cm.sum(1)[:,None]),('predicted',cm.sum(0)[None,:])]:
        norm=np.divide(cm,denom,out=np.full_like(cm,np.nan),where=denom!=0)
        pd.DataFrame(norm,index=CLASSES,columns=CLASSES).to_csv(folder/('confusion_matrix_normalized_'+name+'.csv'),index_label='true_class')
    for c,curve in curves.items(): curve.to_csv(folder/('roc_pr_curve_'+c+'.csv'),index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for c in CLASSES:
        curve=curves[c]; row=result['per_class'][c]
        if row['roc_auc'] is not None: axes[0].plot(curve.fpr,curve.recall,label=f"{c} AUC={row['roc_auc']:.3f}")
        if row['average_precision'] is not None: axes[1].step(curve.recall,curve.precision,where='pre',label=f"{c} AP={row['average_precision']:.3f}")
    for ax,x,y in [(axes[0],'False positive rate','Sensitivity'),(axes[1],'Recall','Precision')]:
        ax.set(xlabel=x,ylabel=y,xlim=(0,1),ylim=(0,1.01)); ax.legend()
    fig.tight_layout(); fig.savefig(folder/'roc_pr_curves.png',dpi=150); plt.close(fig)
    for group in ['record_id','patient_group_id']:
        rows=[]
        for identifier,indices in data.meta.groupby(group).indices.items():
            m,_=extended_metrics(labels[indices],probabilities[indices]); row={group:identifier}
            row.update({k:v for k,v in m.items() if v is None or isinstance(v,(int,float))})
            row.update({c+'_'+k:v for c in CLASSES for k,v in m['per_class'][c].items()})
            rows.append(row)
        pd.DataFrame(rows).to_csv(folder/('per_'+('record' if group=='record_id' else 'patient')+'_extended_metrics.csv'),index=False)
