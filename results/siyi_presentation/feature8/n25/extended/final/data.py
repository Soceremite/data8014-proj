import pandas as pd,numpy as np,json
from pathlib import Path
root=Path('../../../../../siyi_joint')
p=pd.read_csv(root/'paired.csv')
ev=pd.read_csv(root/'events.csv')
assert p.alt.max()==0 and p.query('arm=="LargeN" and step<=30000').strong.max()==0
assert len(ev)==18
hits=p.groupby(['step','arm']).pct.median().unstack()
timing=ev.groupby('arm')[['t5','t50']].median()
curves=[]; tables=[]
def add(df,names,file,note):
 assert not df.isna().any().any()
 df.columns=names
 df.to_csv(f'build/chart{len(curves)}.csv')
 curves.append(dict(cats=[str(k//1000)+'k' if k%1000==0 else '' for k in df.index],series=[dict(name=n,values=df[n].tolist()) for n in names],source='results/siyi_joint/'+file+'. Median of seeds 501–503. '+note,label='Training step (1,000-step intervals)'))
grid=list(range(1000,10001,1000))
def val(arm):
 f=[pd.read_csv(root/f'{arm}_{seed}/validation.csv').set_index('step').loss for seed in [501,502,503]]
 v=pd.concat(f,axis=1)
 assert v.loc[grid+[30000]].count().min()==11
 return v.median(axis=1)
vs=pd.concat([val('W256'),val('LargeN')],axis=1)
add(vs.loc[grid],['N = 256','N = 5,000'],'W256 and LargeN validation.csv','Native validation MSE. Width 256.')
tables.append([['Training hits','N = 256','N = 5,000']]+[[f'{k//1000}k steps',*[f'{hits.loc[k,a]:.2f}%' for a in ['W256','LargeN']]] for k in [2000,5000,30000]])
for arms,names,head in [(['W128','W256','W384'],['128','256','384'],'Width'),(['W256','Mid','MidIS'],['40%','20%','20% weighted'],'Mid-noise share')]:
 add(hits.loc[grid,arms],names,'paired.csv','Strong training hits (%) for N=256. MidIS uses importance weights.')
 if head=='Width':
  tables.append([[head,'5% hits','50% hits']]+[[n,*[f'{int(timing.loc[a,k]):,}' for k in ['t5','t50']]] for n,a in zip(names,arms)])
 else:
  tables.append([[head,'Hits at 5k','Hits at 30k']]+[[n,*[f'{hits.loc[k,a]:.1f}%' for k in [5000,30000]]] for n,a in zip(names,arms)])
for c in curves:
 c['cats']=[str(k) for k in grid]
print(tables)
json.dump(curves,open('build/meta.json','w'));json.dump(tables,open('build/tabs.json','w'))
