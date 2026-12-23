import numpy as np, pandas as pd,json
from pathlib import Path
r=Path('../../../../../')
p=pd.read_csv(r/'siyi_45/probe.csv')
q=pd.read_csv(r/'siyi_joint/independent.csv')
docs=[]
def chart(df,names,axis,source):
 assert np.isfinite(df.values).all()
 df.columns=names
 df.to_csv('build/plot%d.csv'%len(docs))
 docs.append(dict(cats=list(map(str,df.index)),series=[dict(name=n,values=df[n].tolist()) for n in names],label=axis,source=source))
b=p.query('layer=="block2"')
a=b.query('arm=="G1" and step in [1000,4000,10000]')
assert (a.groupby(['step','bin']).size()==3).all()
np.testing.assert_allclose(a.extra,(a.acc-a.raw)*100,atol=1e-6)
chart(a.groupby(['bin','step']).extra.mean().unstack(),['1k steps','4k steps','10k steps'],'Noise bin','results/siyi_45/probe.csv. G1, Block 2. Mean gain in percentage points over noisy input across seeds 401–403.')
z=b.query('step%2000==0')
assert (z.groupby(['step','arm']).size()==30).all()
rank=z.groupby(['step','arm'])['rank'].mean().unstack()[['G1','G0','G2']]
rank.index=['0','2k','4k','6k','8k','10k']
chart(rank,['20%','50%','80%'],'Training step','results/siyi_45/probe.csv. Block 2 effective rank averaged over 10 bins and 3 seeds. Series show between-class variance shares.')
d=q.query('bin==6 and arm in ["W256","LargeN"] and step in [2000,3000,5000,10000,20000,30000]')
series=[]
for arm in ('LargeN','W256'):
 for c in ('block2','last'):
  t=d[d.arm==arm].pivot(index='seed',columns='step',values=c)
  assert t.shape==(3,6) and not t.isna().any().any()
  series.append(t.sub(t[2000],axis=0).median()*100)
diff=pd.concat(series,axis=1)
diff.index=['2k','3k','5k','10k','20k','30k']
chart(diff,['5,000 · Block 2','5,000 · Final','256 · Block 2','256 · Final'],'Selected training step','results/siyi_joint/independent.csv. Median within-seed accuracy changes from step 2,000. Seeds 501–503, evaluation bin 6, 4096 fit and 4096 test examples.')
raw=p.query('arm=="G1" and step==10000 and bin==6').groupby('layer')[['raw','acc','extra']].mean()
def sign(v):return f'{v:+.2f}'.replace('-','−')
tabs=[[['Bin 6 at 10k','Accuracy','Gain (pp)'],['Noisy input',f'{100*raw.iloc[0].raw:.2f}%','0.00']]+[[n,f'{100*raw.loc[c,"acc"]:.2f}%',sign(raw.loc[c,'extra'])] for c,n in [('block2','Block 2'),('last','Final layer')]],
[['Between classes','Initial','At 10k']]+[[c,f'{rank[c].iloc[0]:.1f}',f'{rank[c].iloc[-1]:.1f}'] for c in rank],
[['Change (pp)','N = 5,000','N = 256']]+[[label,sign(diff.iloc[j,k]),sign(diff.iloc[j,k+2])] for label,j,k in [('Final at 5k',2,1),('Final at 30k',5,1),('Block 2 at 30k',5,0)]]]
print(tabs)
json.dump(docs,open('build/meta.json','w'))
json.dump(tabs,open('build/tabs.json','w'))
