from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
base=root.parent/'siyi_recovery'
df=pd.read_csv(base/'by_seed.csv').query('eligible and seed<=403').set_index(['arm','seed'])
obs=pd.read_csv(base/'losses.csv').query('seed<=403')
val=obs.query('kind=="validation"').pivot(index=['arm','seed'],columns='step',values='loss').loc[df.index]
train=obs.query('kind=="train"').pivot(index=['arm','seed'],columns='step',values='loss').loc[df.index]
def hit(x,limit=1,last=8000):
    return next((t for t in x.index if t<=last and x.loc[t:].max()<=limit),np.inf)
def gap(x,ref):return (x/ref-1)*100
v=val.div(df.ref,axis=0)*100-100
rows=[]; traces={}
for (a,s),b in df.iterrows():
    z=v.loc[(a,s)]
    assert hit(z)==(b.t1 if pd.notna(b.t1) else np.inf)
    row=dict(arm=a,seed=s,old=hit(z),tol2=hit(z,2),tol5=hit(z,5),exclude5=hit(z.drop(5000)),first=z[z<=1].index.min(),gap4=z[4000],gap5=z[5000],gap6=z[6000],stop=b.stop)
    file=root/f'{a}_{s}.csv'
    if not file.exists():file=base/f'fresh/{a}_{s}/validation.csv'
    if file.exists():
        x=pd.read_csv(file).set_index('step').loss.loc[range(0,10001,200)]
        np.testing.assert_allclose(x.loc[val.columns],val.loc[(a,s)],rtol=1e-6)
        g=gap(x,b.ref); traces[a,s]=g
        row['dense_raw']=hit(g)
        row['dense_3pt']=hit(g,last=9600)
        row['dense_5mean']=hit(g.rolling(5).mean().dropna())
        row['dense_5median']=hit(g.rolling(5).median().dropna())
        row['dense_last']=hit(gap(x,x.loc[8000:].mean()).rolling(5).mean().dropna())
        row['avg_gap']=g.loc[1000:10000].clip(lower=0).mean()
        row['t95']=hit(g,5*g.iloc[0]/100)
        row['t99']=hit(g,g.iloc[0]/100)
    rows.append(row)
r=pd.DataFrame(rows)
r.to_csv(root/'seeds.csv',index=False)
m=r.groupby('arm').median(numeric_only=True).drop(columns='seed')
m.to_csv(root/'groups.csv')
print(m.query('old==6000')[['gap4','gap5','exclude5','dense_raw','dense_5mean','dense_last']].round(2))
print('6k without 5k',m.query('old==6000').exclude5.value_counts())
print('6k at 4',sum(m.query('old==6000').gap4<=1))
print('baseline',r.query('arm=="A0"').T)
print('dense summary',m.dropna(subset=['dense_raw']).query('old==6000').dense_raw.value_counts())
print(m.loc[['A0','Wide','NoNorm','AN','Half','Scale2','D32','D128','Eps','V','Low','High','Cosine','Linear'],['old','tol2','dense_raw','dense_5mean','dense_5median','dense_last','avg_gap','t95','t99']].round(3).to_string())
plt.rcParams.update({'font.family':'Helvetica Neue','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a2b3c4','axes.titleweight':'bold','axes.titlepad':11})
fig,axs=plt.subplots(2,2,figsize=(13.4,8.3),layout='constrained')
colors=['#006F76','#D04A30','#3850A1']
t=train.loc['A0'].T
for ax in axs.flat:
    ax.grid(axis='y',alpha=.24)
    ax.set_xlabel('Training step (thousands)')
ax=axs[0,0]
ax.set_title('A   Direct x₀ baseline, seed 401',loc='left')
ax.plot(t.index/1000,t[401],alpha=.43,color=colors[0],label='Train, 100-step mean')
ax.plot(t.index/1000,t[401].rolling(10).mean(),color=colors[0],lw=2,label='Train, 1,000-step mean')
gg=traces['A0',401]
ax.plot(gg.index/1000,(gg/100+1)*df.loc[('A0',401),'ref'],color=colors[1],lw=2,label='Fixed validation, every 200 steps')
ax.set(xlim=(1,10),ylim=(.38,.432),ylabel='Native loss')
ax.legend(frameon=False,fontsize=10)
ax=axs[0,1];ax.set_title('B   A single rebound resets the 1% rule',loc='left')
for i,s in enumerate([401,402,403]):
    g=traces['A0',s]; ax.plot(g.index/1000,g,color=colors[i],lw=1.55,label=f'Seed {s}')
    ax.scatter(z.index/1000,v.loc[('A0',s)],color=colors[i],s=24)
ax.axhline(1,ls='--',color='#3D4853')
ax.set(xlim=(3,8),ylim=(-.5,2.7),ylabel='Validation gap (%)')
ax.legend(frameon=False,ncol=3,fontsize=10)
ax=axs[1,0];ax.set_title('C   All 18 conditions reported at 6k',loc='left')
g=v.groupby('arm').median().loc[m.query('old==6000').index]
ax.plot(g.columns/1000,g.T,color='#7898ac',alpha=.35)
ax.plot(g.columns/1000,g.median(),color=colors[0],marker='o',label='Median across conditions',lw=2.5)
ax.axhline(1,ls='--',color='#3D4853',label='1% cutoff')
ax.set(xlim=(2,9),ylim=(-.6,4.2),ylabel='Median validation gap (%)')
ax.legend(frameon=False,fontsize=10)
ax=axs[1,1];ax.set_title('D   The reference window changes the answer',loc='left')
l=pd.concat([pd.read_csv(root.parent/f'siyi_loss/original/A0_{s}/validation.csv').set_index('step').loss.rename(s) for s in (401,402,403)],axis=1)
for end,c in [(10000,colors[0]),(20000,colors[1])]:
    gv=l.div(l.loc[end-2000:end].mean(),axis=1)*100-100
    print('end',end,[hit(gv.loc[:end,s],last=end-2000) for s in l])
    ax.plot(gv.index/1000,gv.median(axis=1),color=c,marker='o',ms=4,label=f'Reference from {end//1000-2}k–{end//1000}k')
ax.axhline(1,ls='--',color='#3D4853')
ax.set(xlim=(3,20),ylim=(-.7,3.2),ylabel='Baseline median validation gap (%)')
ax.legend(frameon=False,fontsize=10)
fig.savefig(root/'diagnostic.png',dpi=120)
