import json,numpy as np,pandas as pd
data=json.load(open('build/before_ratio.json'))
for j,arm in enumerate(('flat2k','dense')):
 runs=[np.load(f'{arm}{s}.npz') for s in [401,402,403]]
 steps=np.arange(201)*10
 ids=[11,15,23]
 lam=runs[0]['lam'][ids]
 for seed,r in zip([401,402,403],runs):
  assert np.array_equal(r['step'][:201],steps) and np.array_equal(r['lam'][ids],lam)
  old=np.load(f"../../siyi_scale/{'A0' if j else 'I'}_{seed}/variances.npz")
  mask=old['step']<=2000
  assert np.array_equal(r['variance'][old['step'][mask]//10],old['variance'][mask])
 raw=pd.DataFrame(np.median([r['variance'][:201,ids]/lam for r in runs],axis=0),index=steps,columns=['Direction 12','Direction 16','Direction 24'])
 sm=raw.rolling(5,center=True,min_periods=1).mean()
 assert sm.min().min()>=0 and sm.max().max()<1.5
 pd.concat([raw,sm.add_suffix(' (5-point mean)')],axis=1).to_csv(arm+'_ratio.csv',index_label='Training steps')
 print(arm,sm.max().max(),sm.loc[[500,1000,2000]],'first raw >=1',raw.ge(1).idxmax().tolist())
 series=[dict(name=f'Direction {i+1} (λ = {l:.3f})',values=sm.iloc[:,k].tolist()) for k,(i,l) in enumerate(zip(ids,lam))]
 series.append(dict(name='Target ratio',values=[1]*201))
 data[j]=dict(cats=list(map(str,steps)),lam=lam.tolist(),series=series,label='Training steps',source=f'feature8/{arm}401–403.npz. Generated variance divided by population variance. Median of three seeds, 2048 samples each, centered 5-point mean with shorter endpoint windows.')
json.dump(data,open('build/meta.json','w'))
