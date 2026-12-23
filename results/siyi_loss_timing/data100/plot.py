from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.siyi_loss import check
root=Path(__file__).resolve().parent
pairs=[
('Input dimension','I','D512','64','512'),
('Variance spectrum','I','S','Flat','Power law (α = 2)'),
('Mean variance','Half','Scale2','0.25','4.0'),
('Distribution','A0','AN','Gaussian','Non-Gaussian'),
('Training samples','N1','N20','1,000','20,000')]
rows=[]
traces={}
for a in sorted(set(i for p in pairs for i in p[1:3])):
    for s in range(401,404):
        path=root/f'{a}_{s}.csv'
        if not path.exists():continue
        df=pd.read_csv(path).set_index('step')
        assert (np.diff(df.index)==100).all()
        t=df.index[-1]
        def tab(col):return df[col].dropna().rename('loss').reset_index()
        q=check(tab('loss_train'),tab('loss_val'))
        v=df.loss_val
        ref=v.loc[v.index>.8*t].mean()
        g=100*(v/ref-1)
        sm=g.rolling(10).mean()
        def hit(lim):
            good=sm[::-1].cummax()[::-1].loc[:t-2000]<=lim
            return good.idxmax() if good.any() and q['status']=='converged' else np.nan
        traces[a,s]=pd.DataFrame(dict(raw=v,gap=g,smooth=sm,train=df.loss_train))
        rows.append(dict(arm=a,seed=s,end=t,ref=ref,t05=hit(.5),t1=hit(1),t2=hit(2),**q))
r=pd.DataFrame(rows)
print(r[['arm','seed','end','ref','t05','t1','t2','status']].round(5).to_string(index=False))
if len(r)<27 or r.end.min()<20000:quit()
r.to_csv(root/'metrics.csv',index=False)
plt.rcParams.update({'font.family':'Helvetica Neue','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#AAB5BD','axes.titleweight':'bold','axes.titlepad':9})
for key,title in [('gap','Validation loss relative to each run’s plateau'),('raw','Validation MSE per coordinate'),('train','Training MSE per coordinate')]:
    fig,axs=plt.subplots(2,3,figsize=(13.6,7),layout='constrained')
    fig.suptitle(title,fontsize=17,fontweight='bold',x=.015,ha='left')
    for ax,(name,a,b,la,lb) in zip(axs.flat,pairs):
        ax.set_title(name,loc='left',fontsize=13)
        ax.grid(axis='y',alpha=.22)
        for arm,label,c in [(a,la,'#00699B'),(b,lb,'#C44619')]:
            z=pd.concat([traces[arm,s][key] for s in range(401,404)],axis=1).loc[1000:20000]
            sm=pd.concat([traces[arm,s][key].rolling(10).mean() for s in range(401,404)],axis=1).loc[1000:20000]
            ax.plot(z.index/1000,z.median(axis=1),alpha=.27,color=c,lw=.85)
            ax.plot(sm.index/1000,sm.median(axis=1),label=label,lw=2,color=c)
        if key=='gap':
            ax.axhline(1,color='#555',ls='--',lw=1)
            ax.set_yscale('symlog',linthresh=2)
            ticks=[-2,-1,0,1,2,5,10,20,50,100]
            lo,hi=ax.get_ylim()
            vals=[i for i in ticks if lo<=i<=hi]
            ax.set_yticks(vals,[str(i)+'%' for i in vals])
        ax.set_xlim(1,20)
        ax.set_xticks([1,5,10,15,20],['1k','5k','10k','15k','20k'])
        ax.legend(frameon=False,fontsize=9,loc='center right' if key!='gap' and a in ['I','Half'] else 'upper right')
    ax=axs.flat[-1]
    ax.axis('off')
    ax.text(.03,.94,'Reading the curves',fontsize=13,weight='bold',va='top')
    desc='Direct x₀  ·  MLP width 256  ·  3 seeds\n\nThin lines show the median every 100 steps.\nBold lines show the median of trailing\n1,000-step means. The view starts at 1k.'
    if key=='gap':desc+='\n\nThe dashed line is 1% above each run’s\nfinal 20% mean. The vertical scale is\nlinear within ±2% and logarithmic beyond.'
    ax.text(.03,.77,desc,fontsize=11,linespacing=1.35,va='top')
    fig.savefig(root/f'{key}.png',dpi=135)
    plt.close(fig)
