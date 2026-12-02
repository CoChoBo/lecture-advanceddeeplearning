"""MIT-BIH record 201: N/S/V waveform and RR comparison from official annotations.
Usage: pip install wfdb numpy matplotlib
       python mitbih_nsv_visualize.py --data-dir /path/to/mitdb --record 201
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = {'N': set('NLR e j'.replace(' ','')), 'S': set('AaJS'), 'V': set('VE')}
# AAMI groups: N=N,L,R,e,j; S=A,a,J,S; V=V,E.
COLORS = {'N':'#2777b4', 'S':'#d58a28', 'V':'#c54456'}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir', default='.', help='Folder containing record .dat/.hea/.atr')
    p.add_argument('--record', default='201')
    p.add_argument('--output', default=None)
    p.add_argument('--channel', type=int, default=0)
    p.add_argument('--per-class', type=int, default=4)
    args=p.parse_args()
    try:
        import wfdb
    except ImportError:
        raise SystemExit('Install dependency: pip install wfdb numpy matplotlib')
    prefix=str(Path(args.data_dir)/args.record)
    for ext in ['hea','dat','atr']:
        if not Path(prefix+'.'+ext).exists():
            raise SystemExit(f'Missing {prefix}.{ext}. Download MIT-BIH record files first.')
    rec=wfdb.rdrecord(prefix)
    ann=wfdb.rdann(prefix,'atr')
    fs=rec.fs
    signal=rec.p_signal[:,args.channel]
    pre,post=int(round(.25*fs)),int(round(.45*fs))
    idxs={c:[] for c in LABELS}
    all_beats=[]
    for sample,symbol in zip(ann.sample,ann.symbol):
        if sample-pre<0 or sample+post>len(signal): continue
        cls=next((c for c,syms in LABELS.items() if symbol in syms),None)
        if cls:
            idxs[cls].append(int(sample))
            all_beats.append((int(sample),cls))
    print('Record',args.record,'fs',fs,'channel',rec.sig_name[args.channel])
    print('Counts', {k:len(v) for k,v in idxs.items()})
    if any(not v for v in idxs.values()):
        raise SystemExit('Selected record does not contain all N/S/V classes; try another record.')
    # Representative beats: select median shape relative to within-class median.
    # Sample across record for scalability; no label inference.
    t=np.arange(-pre,post)/fs
    exemplars={}
    for c,positions in idxs.items():
        sub=np.array(positions)[np.linspace(0,len(positions)-1,min(500,len(positions)),dtype=int)]
        waves=np.stack([signal[s-pre:s+post] for s in sub])
        # For shape comparison remove per-beat baseline, not amplitude scaling.
        baseline=np.median(waves[:,:max(1,int(.06*fs))],axis=1)
        centered=waves-baseline[:,None]
        med=np.median(centered,axis=0)
        distances=np.mean((centered-med)**2,axis=1)
        order=np.argsort(distances)[:max(1,args.per_class)]
        exemplars[c]=[(sub[j],centered[j]) for j in order]
    fig=plt.figure(figsize=(16,11),constrained_layout=True)
    gs=fig.add_gridspec(3,3,height_ratios=[1.05,1.05,1.1])
    for col,c in enumerate(['N','S','V']):
        ax=fig.add_subplot(gs[0,col])
        for j,(sample,wave) in enumerate(exemplars[c]):
            ax.plot(t,wave,color=COLORS[c],alpha=.35 if j else 1,lw=1 if j else 2,label=f'{c} beat' if j==0 else None)
        ax.axvline(0,color='black',alpha=.3,ls='--',lw=.8)
        ax.set_title(f'{c} | {len(idxs[c]):,} annotated beats')
        ax.set_xlabel('Time relative to R peak (s)')
        ax.set_ylabel('Baseline-adjusted ECG (mV)')
        ax.grid(alpha=.18)
    ax=fig.add_subplot(gs[1,:2])
    for c in ['N','S','V']:
        ax.plot(t,exemplars[c][0][1],label=c,color=COLORS[c],lw=1.8,alpha=.85)
    ax.axvline(0,color='black',ls='--',alpha=.4)
    ax.set_title('Representative N/S/V waveforms overlaid (R-peak aligned)')
    ax.set_xlabel('Time relative to R peak (s)');ax.set_ylabel('Baseline-adjusted ECG (mV)')
    ax.legend();ax.grid(alpha=.2)
    ax=fig.add_subplot(gs[1,2])
    for c in ['S','V']:
        ax.plot(t,exemplars[c][0][1]-exemplars['N'][0][1],color=COLORS[c],label=f'{c} - N')
    ax.axhline(0,color='black',alpha=.3)
    ax.set_title('Waveform differences vs representative N')
    ax.set_xlabel('Time relative to R peak (s)');ax.set_ylabel('Difference (mV)')
    ax.legend();ax.grid(alpha=.2)
    # Previous RR from chronologically consecutive AAMI beat annotations.
    all_beats.sort()
    rr={c:[] for c in LABELS};ratio={c:[] for c in LABELS}
    for i in range(2,len(all_beats)):
        s,c=all_beats[i]
        prev=(s-all_beats[i-1][0])/fs
        before=(all_beats[i-1][0]-all_beats[i-2][0])/fs
        if prev>0 and before>0 and prev<3 and before<3:
            rr[c].append(prev)
            ratio[c].append(prev/before)
    ax=fig.add_subplot(gs[2,0])
    for c in ['N','S','V']:
        if rr[c]: ax.hist(rr[c],bins=np.linspace(0,2,65),density=True,histtype='step',lw=1.8,label=c,color=COLORS[c])
    ax.set_title('RR_prev distribution');ax.set_xlabel('RR_prev (s)');ax.set_ylabel('Density');ax.legend();ax.grid(alpha=.2)
    ax=fig.add_subplot(gs[2,1])
    for c in ['N','S','V']:
        if ratio[c]: ax.hist(ratio[c],bins=np.linspace(0,2,65),density=True,histtype='step',lw=1.8,label=c,color=COLORS[c])
    ax.set_title('Current RR / preceding RR');ax.set_xlabel('RR ratio');ax.set_ylabel('Density');ax.legend();ax.grid(alpha=.2)
    ax=fig.add_subplot(gs[2,2]);ax.axis('off')
    info=(f'MIT-BIH record {args.record}\nLead: {rec.sig_name[args.channel]} | {fs:g} Hz\n\n'
          'Official .atr beat labels\nN: N,L,R,e,j\nS: A,a,J,S\nV: V,E\n\n'
          'Waveforms: -0.25 to +0.45 s around R peak\n'
          'Representative waves selected by within-class\nmedian-shape proximity; not handpicked.\n\n'
          'Caution: S can overlap N morphologically.\n'
          'Plots are descriptive, not classification results.')
    ax.text(.03,.96,info,va='top',ha='left',fontsize=11,linespacing=1.45,transform=ax.transAxes)
    fig.suptitle('MIT-BIH ECG: N vs S vs V — waveform morphology and RR timing',fontsize=17,fontweight='bold')
    out=Path(args.output or f'mitbih_{args.record}_NSV_comparison.png')
    fig.savefig(out,dpi=180,bbox_inches='tight')
    print('Saved',out.resolve())

if __name__=='__main__':main()
