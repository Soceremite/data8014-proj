import numpy as np,json,pandas as pd
z=[np.load(f'../../siyi_scale/A0_{s}/variances.npz') for s in [401,402,403]]
t=z[0]['lam']
for a in z:
 assert np.allclose(t,a['lam']) and np.array_equal(a['step'],z[0]['step'])
m=np.median([a['variance'] for a in z],axis=0)
tab=pd.DataFrame(m.T,index=range(1,65),columns=z[0]['step'])
tab.insert(0,'True',t)
tab.to_csv('direction_variances.csv',index_label='Direction')
data=json.load(open('build/mse.json'))
d=data[0]
d.update(cats=list(map(str,tab.index)),label='Direction',source='results/siyi_scale/A0_{401,402,403}/variances.npz. log10 of true variance or median generated variance across three seeds in each true principal direction.',series=[dict(name=str(k),values=np.log10(tab[k].values).tolist()) for k in [100,1000,10000,'True']])
json.dump(data,open('build/meta.json','w'))
print(tab.loc[[1,8,16,32,64],['True',100,1000,10000]])
print(np.log10(tab[[100,1000,10000]]).min())
