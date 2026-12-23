import pandas as pd, numpy as np,json
from pathlib import Path
r=Path('../..')
x=pd.read_csv(r/'siyi_scale/summary/curves.csv').query('arm=="A0" and seed<=403').groupby('step')[['norm_head','norm_tail']].median().loc[100:4000:1].reindex(range(100,4001,100))
assert x.notna().all().all()
t=pd.read_csv(r/'siyi_features/times.csv').query("metric=='norm_' and threshold==0.1 and seed<=403")
f=pd.read_csv(r/'siyi_fourier/times.csv').query("metric=='error' and threshold==0.1 and policy=='exp' and band in ['low','high']")
n=pd.read_csv(r/'siyi_nl2_long/paired.csv').query("step in [10000,20000,30000,40000]").pivot(index='step',columns=['arm','seed'],values='gain')
def fmt(y):return f'{y:,.0f}' if np.isfinite(y) else 'Not met'
def tt(a,g):
 z=t[(t.arm==a)&(t.group==g)].start.fillna(np.inf)
 assert len(z)==3
 return fmt(z.median())
def ff(a,c,b):
 z=f[(f.arch==a)&(f.case==c)&(f.band==b)].time
 assert len(z)==3
 return int(z.median())
def doc(label,cats,pairs,rows,source):
 return dict(cats=cats,series=[dict(name=k,values=list(map(float,w))) for k,w in pairs],rows=rows,label=label,source=source)
cases=['natural','flat','reverse']
cols=['H0.9','T0.9']
data=[doc('Training step',[str(i) for i in x.index],[('High variance',x.norm_head),('Low variance',x.norm_tail)],[['Slope α','First 4','Last 32']]+[[alpha,tt(a,'head'),tt(a,'tail')] for a,alpha in zip(['I','M','A0','S'],['0 (flat)','0.75','1.5','2.0'])],'results/siyi_scale/summary/curves.csv, A0, median variance-normalized posterior MSE. Seeds 401–403.'),
doc('Frequency band with more power',['Low','Equal','High'],[(label,[ff('mlp',c,b) for c in cases]) for label,b in [('Low frequency','low'),('High frequency','high')]],[['Power (L / H)','MLP (L / H)','CNN (L / H)']]+[[lbl]+[' / '.join(fmt(ff(a,c,b)) for b in ['low','high']) for a in ['mlp','cnn']] for c,lbl in zip(cases,['1.8 / 0.2','1.0 / 1.0','0.2 / 1.8'])],'results/siyi_fourier/times.csv, MLP steps to error ≤0.10, exponential schedule, seeds 611–613.'),
doc('Training step',[f'{i//1000}k' for i in n.index],[(label,(n[c]>0).sum(axis=1)) for label,c in zip(['High variance','Low variance'],cols)],[['Steps','High var.','Low var.']]+[[fmt(i)]+[f'{n[c].loc[i].median():+.3f}' for c in cols] for i in n.index],'results/siyi_nl2_long/paired.csv, number of seeds with positive gain over linear estimation, μ=0.9, seeds 501–503.')]
for z in data:print(z['rows'])
json.dump(data,open('build/meta.json','w'))
