from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.probes.exp1_modes import extract_acquisition_times
root=Path(__file__).parent
cols=['E_v_band_'+x for x in ('1_4','5_16','17_32','33_64')]
data=[]
summary=[]
fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for i,(name,ref,title) in enumerate([('gauss','gauss','Original M3 · random head'),('gauss','zero','Same weights · skip baseline'),('zero','zero','M3 trained from zero head'),('nongauss','nongauss','Non-Gaussian M3'),('linear','linear','Linear M1 · Adam')]):
    ratios=[]
    for seed in range(101,106):
        def read(run):
            return pd.read_csv(root/'runs'/f'{run}_{seed}'/'metrics.csv',index_col='step')[cols]
        raw=read(name)
        assert np.all(np.diff(raw.index)==10)
        if i!=1: data.append(raw.assign(run=name,seed=seed))
        rel=raw/read(ref).iloc[0]
        ratios.append(rel.values)
        times=[extract_acquisition_times(rel[c].values,thresholds=(.5,),steps=raw.index,relative=False)[.5] for c in cols]
        summary.append(dict(model=name,reference=ref,seed=seed,**dict(zip(cols,times))))
    print(title,np.array([list(d.values())[3:] for d in summary[-5:]],dtype=float))
    if i>=3: continue
    ax=axs[i]
    for j,color,label in [(0,'#a44615','High variance · 1–4'),(3,'#006c83','Low variance · 33–64')]:
        y=np.array(ratios)[:,:,j]
        ax.plot(raw.index,y.mean(0),color=color,lw=2,label=label)
        ax.fill_between(raw.index,y.min(0),y.max(0),color=color,alpha=.1)
    ax.set(title=title,xlim=(0,500),ylim=(0,1.15 if i!=1 else 2.8),xlabel='Adam updates')
    ax.axhline(.5,color='0.35',ls='--',lw=1)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,fontsize=9)
axs[0].set_ylabel('Band error / reference error')
fig.savefig(root/'comparison.png',dpi=160)
pd.concat(data).to_csv(root/'curves.csv')
pd.DataFrame(summary).to_csv(root/'tau50.csv',index=False)
