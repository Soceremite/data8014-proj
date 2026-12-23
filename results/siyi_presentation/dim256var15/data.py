import pandas as pd, numpy as np,json
from pathlib import Path
from scripts.siyi_loss import check
r=Path('../../siyi_loss_timing/data100')
v={};m=[]
for a,label in zip(['I','D256','A0','IVar15','IAN','IN20'],['Baseline','256 dimensions','Power law (α = 1.5)','Variance 1.5','Non-Gaussian','20,000 samples']):
 vals=[]
 for s in [401,402,403]:
  t=pd.read_csv(r/f'{a}_{s}.csv').set_index('step')
  def tab(k):return t['loss_'+k].dropna().rename('loss').reset_index()
  q=check(tab('train'),tab('val'))
  x=t.loss_val
  ref=x[x.index>x.index[-1]*.8].mean()
  g=(x.rolling(10).mean()/ref-1)*100
  hits=g[::-1].cummax()[::-1].loc[:x.index[-1]-2000]
  tt=hits[hits<=1].index.min()
  m.append([a,s,x.index[-1],q['status'],ref,tt])
  y=pd.read_csv(f'{a}_{s}.csv').set_index('step').loss
  prev=x.loc[:500] if a in ('D256','IVar15') else pd.read_csv(f'../gap10/{a}_{s}.csv').set_index('step').loss
  assert len(prev)==(6 if a in ('D256','IVar15') else 51) and list(y.index)==list(range(0,501,5))
  np.testing.assert_allclose(y.loc[prev.index],prev,rtol=1e-6,atol=1e-7)
  vals.append(y)
 v[label]=pd.concat(vals,axis=1).median(axis=1)
z=pd.DataFrame(m,columns=['arm','seed','end','status','ref','t1']);print(z.tail(15) if False else z[:6]);print(z.groupby('arm').t1.median())
d=pd.DataFrame(v);print(d.loc[[0,10,20,30,40,50]].round(2).to_string())
z.to_csv('times.csv',index=False);d.to_csv('curves.csv')
assert z.status.eq('converged').all() and z.end.min()>=20000
assert list(d.index)==list(range(0,501,5))
d=d.loc[:500][[*d.columns[1:],'Baseline']]
json.dump(dict(cats=[f'{i:,}' for i in d.index],series=[dict(name=k,values=d[k].round(7).tolist()) for k in d],times=z.groupby('arm').t1.median().to_dict()),open('data.json','w'))

doc=json.load(open('data.json'))
doc.update(label='Training step',source='Validation MSE per coordinate, dim256var15/curves.csv, steps 0 to 500, seeds 401 to 403.')
json.dump([doc],open('build/meta.json','w'))
