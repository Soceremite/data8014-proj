import json,numpy as np,pandas as pd
data=[]
for arm in ['flat','dense']:
 z=[np.load(f'{arm}{s}.npz') for s in [401,402,403]]
 assert all(np.array_equal(a['step'][:101],np.arange(101)*10) and np.array_equal(a['lam'],z[0]['lam']) for a in z)
 v=np.median([a['variance'][:101] for a in z],axis=0)
 df=pd.DataFrame(v,columns=range(1,65),index=np.arange(101)*10)
 df.to_csv(arm+'_10.csv',index_label='Training step')
 ids=[12,16,24]
 series=[dict(name=f'PC {i}',values=df[i].tolist()) for i in ids]
 for i in (ids if arm=='dense' else [12]):
  series.append(dict(name='True '+str(i) if arm=='dense' else 'True',values=[z[0]['lam'][i-1]]*101))
 print(arm,df[ids].max(),df[ids].loc[[100,500,1000]],z[0]['lam'][np.array(ids)-1])
 data.append(dict(cats=list(map(str,df.index)),label='Training steps',source='feature8/'+arm+'{401,402,403}.npz. Median variance across 3 runs, 2048 generated samples each, fixed directions. Dashed lines show population variances.',series=series))
json.dump(data+json.load(open('build/mse.json'))[1:],open('build/meta.json','w'))
