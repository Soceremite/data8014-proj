import json,pandas as pd,numpy as np
from pathlib import Path
data=json.load(open('build/middle_meta.json'))[:4]
records=[]
for j in range(2):
 frames=[]
 for seed in [611,612,613]:
  tag=f'fullband{j}_{seed}'
  stats=json.load(open(tag+'.json'))
  assert stats['status']=='converged'
  df=pd.read_csv(tag+'.csv').set_index('step')
  old=pd.read_csv(f'band{j}_{seed}.csv').set_index('step')
  assert np.allclose(df.loc[old.index],old,atol=1e-6)
  assert np.array_equal(df.index[:601],np.arange(601)*10)
  frames.append(df.iloc[:601])
  for tol in [.1,.15,.2,.25,.3]:
   ok=(df-1).abs()<=tol
   rec={c:next((k for k in df.index[:-2] if ok[c].loc[k:].all()),np.nan) for c in df}
   records.append(dict(wide='low' if j else 'high',seed=seed,tolerance=tol,loss_score=stats['score'],**rec))
 med=pd.DataFrame(np.median(frames,axis=0),index=frames[0].index,columns=['High (λ = 1.8)','Low (λ = 0.2)'])
 d=dict(label='Training steps',source=f'feature8/fullband{j}_611–613.csv. Two Fourier bands, direct x0. Median of three runs, 2048 samples per seed. Five-point centered mean.')
 d['cats']=list(map(str,med.index))
 d['series']=[dict(name=c,values=med[c].values.tolist()) for c in med]+[dict(name='Target ratio',values=[1]*601)]
 data.append(d)
t=pd.DataFrame(records)
t.to_csv('branch_recovery.csv',index=False)
print(t[t.tolerance==.2]);print(t.groupby(['wide','tolerance'])[['high','low']].median())
# Symmetric windows shrink at the edges so the first and last points stay measured.
for i,d in enumerate(data):
 src=['flat2k_ratio','steep_4000_ratio','schedule_high','schedule_low'][i] if i<4 else None
 for k,s in enumerate(d['series'][:-1]):
  v=pd.read_csv(src+'.csv').iloc[:,k+1].to_numpy() if src else np.array(s['values'])
  n=len(v)
  assert n==len(d['cats'])
  s['values']=[float(v[t-r:t+r+1].mean()) for t in range(n) for r in [min(2,t,n-1-t)]]
  assert max(s['values'])<1.6
print([d['series'][0]['values'][0] for d in data])
json.dump(data,open('build/meta.json','w'))
