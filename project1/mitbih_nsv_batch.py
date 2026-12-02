"""Generate labeled N/S/V ECG waveform and RR plots for every local MIT-BIH record.

Usage (from project1):
    python mitbih_nsv_batch.py --data-dir ./data/mitdb --output-dir ./results/nsv_record_plots

Dependencies: pip install wfdb numpy matplotlib
"""
import argparse
import csv
from pathlib import Path
import traceback
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GROUPS = {'N': {'N','L','R','e','j'}, 'S': {'A','a','J','S'}, 'V': {'V','E'}}
COLORS = {'N':'#2777b4', 'S':'#d58a28', 'V':'#c54456'}
CLASSES = ('N','S','V')


def plot_record(wfdb, prefix, output_dir, channel, per_class, dpi):
    rec = wfdb.rdrecord(str(prefix))
    ann = wfdb.rdann(str(prefix), 'atr')
    if channel >= rec.n_sig:
        raise ValueError(f'channel {channel} unavailable; channels={rec.sig_name}')
    fs = float(rec.fs)
    signal = rec.p_signal[:,channel]
    pre, post = int(round(.25*fs)), int(round(.45*fs))
    t = np.arange(-pre,post)/fs
    idxs = {c:[] for c in CLASSES}
    # Keep the original annotation stream to avoid calculating RR across excluded symbols.
    valid = []
    for sample, symbol in zip(ann.sample,ann.symbol):
        cls = next((c for c in CLASSES if symbol in GROUPS[c]), None)
        valid.append((int(sample), cls))
        if cls is not None and sample-pre>=0 and sample+post<=len(signal):
            idxs[cls].append(int(sample))

    exemplars = {}
    for c, positions in idxs.items():
        if not positions:
            continue
        sub = np.array(positions)[np.linspace(0,len(positions)-1,min(500,len(positions)),dtype=int)]
        waves = np.stack([signal[s-pre:s+post] for s in sub])
        baseline = np.median(waves[:,:max(1,int(.06*fs))],axis=1)
        centered = waves-baseline[:,None]
        med = np.median(centered,axis=0)
        distances = np.mean((centered-med)**2,axis=1)
        order = np.argsort(distances)[:max(1,per_class)]
        exemplars[c] = [(int(sub[j]),centered[j]) for j in order]

    rr={c:[] for c in CLASSES}; ratio={c:[] for c in CLASSES}
    for i in range(2,len(valid)):
        s,c=valid[i]
        if c is None or valid[i-1][1] is None or valid[i-2][1] is None:
            continue
        prev=(s-valid[i-1][0])/fs
        before=(valid[i-1][0]-valid[i-2][0])/fs
        if 0<prev<3 and 0<before<3:
            rr[c].append(prev)
            ratio[c].append(prev/before)

    fig=plt.figure(figsize=(16,11),constrained_layout=True)
    gs=fig.add_gridspec(3,3,height_ratios=[1.05,1.05,1.1])
    for col,c in enumerate(CLASSES):
        ax=fig.add_subplot(gs[0,col])
        if c in exemplars:
            for j,(sample,wave) in enumerate(exemplars[c]):
                ax.plot(t,wave,color=COLORS[c],alpha=.35 if j else 1,lw=1 if j else 2)
        else:
            ax.text(.5,.5,f'No {c} beats',transform=ax.transAxes,ha='center',va='center',fontsize=13,color='gray')
        ax.axvline(0,color='black',alpha=.3,ls='--',lw=.8)
        ax.set_title(f'{c} | {len(idxs[c]):,} annotated beats')
        ax.set_xlabel('Time relative to R peak (s)'); ax.set_ylabel('Baseline-adjusted ECG (mV)'); ax.grid(alpha=.18)
    ax=fig.add_subplot(gs[1,:2])
    for c in CLASSES:
        if c in exemplars:
            ax.plot(t,exemplars[c][0][1],label=c,color=COLORS[c],lw=1.8,alpha=.85)
    ax.axvline(0,color='black',ls='--',alpha=.4)
    ax.set_title('Representative available waveforms overlaid (R-peak aligned)')
    ax.set_xlabel('Time relative to R peak (s)'); ax.set_ylabel('Baseline-adjusted ECG (mV)')
    if exemplars: ax.legend()
    ax.grid(alpha=.2)
    ax=fig.add_subplot(gs[1,2])
    if 'N' in exemplars:
        for c in ('S','V'):
            if c in exemplars:
                ax.plot(t,exemplars[c][0][1]-exemplars['N'][0][1],color=COLORS[c],label=f'{c} - N')
        if any(c in exemplars for c in ('S','V')): ax.legend()
    else:
        ax.text(.5,.5,'N reference unavailable',transform=ax.transAxes,ha='center',va='center',color='gray')
    ax.axhline(0,color='black',alpha=.3)
    ax.set_title('Waveform differences vs representative N')
    ax.set_xlabel('Time relative to R peak (s)'); ax.set_ylabel('Difference (mV)'); ax.grid(alpha=.2)
    ax=fig.add_subplot(gs[2,0])
    for c in CLASSES:
        if rr[c]: ax.hist(rr[c],bins=np.linspace(0,2,65),density=True,histtype='step',lw=1.8,label=c,color=COLORS[c])
    ax.set_title('Current RR (preceding interval)'); ax.set_xlabel('RR (s)'); ax.set_ylabel('Density')
    if any(rr.values()): ax.legend()
    ax.grid(alpha=.2)
    ax=fig.add_subplot(gs[2,1])
    for c in CLASSES:
        if ratio[c]: ax.hist(ratio[c],bins=np.linspace(0,2,65),density=True,histtype='step',lw=1.8,label=c,color=COLORS[c])
    ax.set_title('Current RR / preceding RR'); ax.set_xlabel('RR ratio'); ax.set_ylabel('Density')
    if any(ratio.values()): ax.legend()
    ax.grid(alpha=.2)
    ax=fig.add_subplot(gs[2,2]); ax.axis('off')
    info=(f'MIT-BIH record {prefix.name}\nLead: {rec.sig_name[channel]} | {fs:g} Hz\n\n'
          f'N: {len(idxs["N"]):,}  S: {len(idxs["S"]):,}  V: {len(idxs["V"]):,}\n\n'
          'Official .atr beat labels\nN: N,L,R,e,j\nS: A,a,J,S\nV: V,E\n\n'
          'Waveforms: -0.25 to +0.45 s around R peak\n'
          'Representative waves selected by within-class\nmedian-shape proximity, not handpicked.\n\n'
          'Missing classes are shown as empty.\n'
          'Plots are descriptive, not classification results.')
    ax.text(.03,.96,info,va='top',ha='left',fontsize=11,linespacing=1.45,transform=ax.transAxes)
    fig.suptitle(f'MIT-BIH record {prefix.name}: N vs S vs V — waveform morphology and RR timing',fontsize=16,fontweight='bold')
    out=output_dir/f'mitbih_{prefix.name}_NSV_comparison.png'
    fig.savefig(out,dpi=dpi,bbox_inches='tight')
    plt.close(fig)
    return {'record':prefix.name,'lead':rec.sig_name[channel], 'N':len(idxs['N']), 'S':len(idxs['S']), 'V':len(idxs['V']),
            'RR_N':len(rr['N']),'RR_S':len(rr['S']),'RR_V':len(rr['V']),'status':'OK','png':out.name}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',default='./data/mitdb')
    p.add_argument('--output-dir',default='./results/nsv_record_plots')
    p.add_argument('--channel',type=int,default=0)
    p.add_argument('--per-class',type=int,default=4)
    p.add_argument('--dpi',type=int,default=150)
    args=p.parse_args()
    try:
        import wfdb
    except ImportError:
        raise SystemExit('Install dependencies: pip install wfdb numpy matplotlib')
    source=Path(args.data_dir).expanduser().resolve()
    target=Path(args.output_dir).expanduser().resolve()
    if not source.is_dir(): raise SystemExit(f'Data directory not found: {source}')
    records=sorted(p.with_suffix('') for p in source.glob('*.hea') if p.with_suffix('.dat').is_file() and p.with_suffix('.atr').is_file())
    if not records: raise SystemExit(f'No complete .hea/.dat/.atr record triplets in {source}')
    target.mkdir(parents=True,exist_ok=True)
    print(f'Found {len(records)} records in {source}\nOutput: {target}',flush=True)
    results=[]
    for i,prefix in enumerate(records,1):
        print(f'[{i}/{len(records)}] {prefix.name}...',end=' ',flush=True)
        try:
            result=plot_record(wfdb,prefix,target,args.channel,args.per_class,args.dpi)
            results.append(result)
            print(f'OK (N={result["N"]}, S={result["S"]}, V={result["V"]})',flush=True)
        except Exception as exc:
            results.append({'record':prefix.name,'status':f'ERROR: {exc}'})
            print(f'ERROR: {exc}',flush=True)
    summary=target/'record_summary.csv'
    with summary.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['record','lead','N','S','V','RR_N','RR_S','RR_V','status','png'])
        writer.writeheader(); writer.writerows(results)
    print(f'\nCompleted: {sum(x["status"]=="OK" for x in results)}/{len(results)} records')
    print(f'Summary: {summary}')

if __name__=='__main__': main()
