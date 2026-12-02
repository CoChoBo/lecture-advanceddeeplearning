from pathlib import Path
import pandas as pd
import numpy as np
from .core import CLASSES,read_json,save_json,sha
from .engine import verify_result


def results_table(root,specs):
    rows=[]
    for spec in specs:
        folder=Path(root)/'experiments'/spec['id']
        row=dict(spec,status='NOT_STARTED')
        if (folder/'status.json').exists(): row.update(read_json(folder/'status.json'))
        if (folder/'TRAINING_COMPLETE.json').exists():
            row.update(read_json(folder/'TRAINING_COMPLETE.json'))
            val=verify_result(folder/'validation')
            row.update({'validation_'+k:v for k,v in val.items() if v is None or isinstance(v,(int,float))})
            row.update(validation_macro_f1=val['macro_f1'],validation_S_f1=val['per_class']['S']['f1'],validation_V_f1=val['per_class']['V']['f1'])
            for c in CLASSES:
                for metric,value in val['per_class'][c].items(): row[f'validation_{c}_{metric}']=value
            if (folder/'test'/'COMPLETE.json').exists():
                test=verify_result(folder/'test')
                row.update({'test_'+k:v for k,v in test.items() if v is None or isinstance(v,(int,float))})
                row.update(test_macro_f1=test['macro_f1'],accuracy=test['accuracy'],test_inference_seconds=test['inference_seconds'])
                for c in CLASSES:
                    for metric,value in test['per_class'][c].items(): row[f'test_{c}_{metric}']=value
        rows.append(row)
    return pd.DataFrame(rows)


def save_tables(root,grid,cls=None):
    root=Path(root); reports=root/'reports'; reports.mkdir(exist_ok=True)
    a=results_table(root,grid); a.to_csv(reports/f'grid_results_{len(grid)}.csv',index=False)
    if cls is not None: results_table(root,cls).to_csv(reports/'cls_results_6.csv',index=False)
    return a


def select_top(root,grid,k=3):
    if len(grid) not in {36,54} or len({s['id'] for s in grid})!=len(grid): raise ValueError('Top selection requires a complete supported unique grid')
    table=results_table(root,grid)
    if len(table)!=len(grid) or not table.status.eq('COMPLETED').all():
        raise RuntimeError('All grid training runs are required before ranking. Failed/pending runs are not treated as completed.')
    selected=[]
    for key in ['A','B']:
        ranked=table[table.dataset.eq(key)].sort_values(
            ['validation_macro_f1','validation_S_f1','validation_V_f1','id'],ascending=[False,False,False,True]).reset_index(drop=True)
        ranked.insert(0,'rank',np.arange(1,len(ranked)+1))
        ranked.to_csv(Path(root)/'reports'/f'ranking_{key}.csv',index=False)
        selected+=ranked.head(k).id.tolist()
    specs={s['id']:s for s in grid}
    decision=dict(rule='Validation Macro-F1, then Validation S F1, then Validation V F1, then experiment ID; no Test metrics used',
                  selected=[specs[key] for key in selected],
                  validation_artifact_hashes={s['id']:sha(Path(root)/'experiments'/s['id']/'validation'/'COMPLETE.json') for s in grid})
    path=Path(root)/'reports'/'selected_top6.json'
    if path.exists() and read_json(path)!=decision: raise ValueError('Frozen Validation-based top6 changed; do not overwrite selection')
    save_json(path,decision)
    table[table.id.isin(selected)].to_csv(Path(root)/'reports'/'selected_top6.csv',index=False)
    return decision


def generate_report(root,grid,cls_specs):
    root=Path(root); reports=root/'reports'; figures=reports/'figures'; figures.mkdir(exist_ok=True)
    grid_table=results_table(root,grid); cls_table=results_table(root,cls_specs)
    if len(grid_table)!=len(grid) or len(cls_table)!=6 or 'test_macro_f1' not in grid_table or 'test_macro_f1' not in cls_table:
        raise ValueError('All grid+6 completed tests required for the final report')
    if grid_table.test_macro_f1.isna().any() or cls_table.test_macro_f1.isna().any(): raise ValueError('Incomplete Test results')
    save_tables(root,grid,cls_specs)
    pairs=[]
    for spec in cls_specs:
        original=spec['parent_id']; modified=spec['id']
        row=dict(original=original,cls=modified,dataset=spec['dataset'])
        for split in ['validation','test']:
            left=Path(root)/'experiments'/original/split; right=Path(root)/'experiments'/modified/split
            a=pd.read_csv(left/'beat_predictions.csv',dtype={'beat_id':str}); b=pd.read_csv(right/'beat_predictions.csv',dtype={'beat_id':str})
            if a.beat_id.tolist()!=b.beat_id.tolist() or a.aami_class.tolist()!=b.aami_class.tolist():
                raise ValueError('CLS pair uses different original evaluation beats')
            ma,mb=verify_result(left),verify_result(right)
            for metric in ['accuracy','macro_f1']:
                row[f'{split}_{metric}_original']=ma[metric]; row[f'{split}_{metric}_cls']=mb[metric]
                row[f'{split}_{metric}_delta']=mb[metric]-ma[metric]
            for c in CLASSES:
                for metric in ['precision','recall','f1']:
                    row[f'{split}_{c}_{metric}_original']=ma['per_class'][c][metric]
                    row[f'{split}_{c}_{metric}_cls']=mb['per_class'][c][metric]
                    row[f'{split}_{c}_{metric}_delta']=mb['per_class'][c][metric]-ma['per_class'][c][metric]
        for field in ['parameter_count','training_seconds']:
            a=read_json(root/'experiments'/original/'TRAINING_COMPLETE.json')[field]
            b=read_json(root/'experiments'/modified/'TRAINING_COMPLETE.json')[field]
            row[field+'_original']=a; row[field+'_cls']=b; row[field+'_delta']=b-a
        pairs.append(row)
    comparison=pd.DataFrame(pairs); comparison.to_csv(reports/'cls_comparison.csv',index=False)
    grouped=grid_table.groupby(['dataset','model'])[['validation_macro_f1','validation_S_f1']].mean().reset_index()
    grouped.to_csv(reports/'model_validation_summary.csv',index=False)
    seq=grid_table.groupby(['dataset','sequence_length'])[['validation_macro_f1','validation_S_f1']].mean().reset_index()
    rr=grid_table.groupby(['dataset','rr_dim'])[['validation_macro_f1','validation_S_f1']].mean().reset_index()
    seq.to_csv(reports/'sequence_validation_summary.csv',index=False); rr.to_csv(reports/'rr_validation_summary.csv',index=False)
    lines=['# ECG Transformer grid search and selected CLS experiments','',
        f'{len(grid)} grid trainings and 6 independently initialized CLS trainings completed. Xia baseline was not a training candidate.',
        'Training budgets can differ between grid and CLS stages (default grid: exactly 10 epochs without early stopping; CLS: maximum 100 epochs, patience 10). Paired differences therefore do not isolate the effect of CLS alone; see each experiment config and completed epoch count.',
        f'Selection used Validation only; all {len(grid)+len(cls_specs)} Test evaluations were deferred until the top6 decision and CLS training were finalized.',
        'All sequence lengths and RR configurations use the same retained original beat IDs within each dataset/split.',
        '', '## Observed answers (descriptive, one seed; no causal/statistical-significance claim)']
    for key in ['A','B']:
        m=grouped[grouped.dataset.eq(key)].set_index('model')
        lines+=['',f'### Dataset {key}',
            f"1. Pure Transformer M1 mean Validation Macro-F1={m.loc['M1','validation_macro_f1']:.6f}. This measures observed classification, not a proof of sufficient physiological feature learning.",
            f"2. CNN3 M2 mean={m.loc['M2','validation_macro_f1']:.6f}; CNN5 M3 mean={m.loc['M3','validation_macro_f1']:.6f}."]
        lines += ['3. Mean Validation Macro-F1 by sequence length: '+str(seq[seq.dataset.eq(key)].set_index('sequence_length').validation_macro_f1.to_dict()),
                  '4. Mean Validation S F1 by RR dimension: '+str(rr[rr.dataset.eq(key)].set_index('rr_dim').validation_S_f1.to_dict()),
                  '5. Best configuration by Validation: '+read_json(reports/'selected_top6.json')['selected'][0 if key=='A' else 3]['id']]
    lines+=['','6. CLS paired Test Macro-F1 changes:']
    lines += [f"- {r.original}: {r.test_macro_f1_delta:+.6f}" for r in comparison.itertuples()]
    lines+=['','## Limitations and denominators',
        'A and B have different Test patients/records/class distributions; their difference cannot be attributed solely to patient separation. A includes 201; B excludes it.',
        'The common population excludes waveform failures, segment-edge beats and insufficient ten-interval history for every RR condition, including RR-1. Inspect input_summary.json and excluded_beats.csv. F/Q and non-beat events remain source barriers.',
        'Model/sequence/RR group means are descriptive averages over the fixed grid, not independent replicate estimates. Top6 is selected on Validation, so its Validation performance is selection-biased. Test never selects or tunes additional models.',
        'AMP and OOM micro-batch recovery are recorded per run. Recovery preserves effective batch16 through valid-token-weighted gradient accumulation, but different dropout draw layout/precision can change numerical trajectories.',
        'Checkpoint timings exclude preprocessing and checkpoint writes. Specificity and paper-style one-vs-rest accuracy are separate from ordinary multiclass accuracy.']
    (reports/'research_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for spec in grid+cls_specs:
        folder=root/'experiments'/spec['id']; history=pd.read_csv(folder/'history.csv')
        fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
        marker='o' if len(history)==1 else None
        axes[0].plot(history.epoch,history.train_loss,label='Train',marker=marker)
        axes[0].plot(history.epoch,history.validation_loss,label='Validation',marker=marker); axes[0].legend()
        axes[1].plot(history.epoch,history.validation_macro_f1,marker=marker)
        axes[0].set(xlabel='Epoch',ylabel='Focal loss'); axes[1].set(xlabel='Epoch',ylabel='Validation Macro-F1')
        fig.suptitle(spec['id'],fontsize=9); fig.savefig(figures/(spec['id']+'_learning.png'),dpi=130); plt.close(fig)
        cm=np.array(verify_result(folder/'test')['confusion_matrix'])
        fig,ax=plt.subplots(figsize=(4,4),layout='constrained'); ax.imshow(cm,cmap='Blues')
        for i in range(3):
            for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        ax.set_xticks(range(3),CLASSES); ax.set_yticks(range(3),CLASSES); ax.set(xlabel='Predicted',ylabel='True')
        ax.set_title(spec['id'],fontsize=7); fig.savefig(figures/(spec['id']+'_confusion.png'),dpi=130); plt.close(fig)
    for spec in cls_specs:
        fig,axes=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
        for ax,identifier in zip(axes,[spec['parent_id'],spec['id']]):
            cm=np.asarray(verify_result(root/'experiments'/identifier/'test')['confusion_matrix'])
            ax.imshow(cm,cmap='Blues')
            for i in range(3):
                for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
            ax.set_xticks(range(3),CLASSES); ax.set_yticks(range(3),CLASSES); ax.set_title('CLS' if identifier==spec['id'] else 'Original')
        fig.savefig(figures/(spec['id']+'_paired_confusion.png'),dpi=130); plt.close(fig)
    return comparison
