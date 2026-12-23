import numpy as np,pandas as pd,json
from matplotlib import colormaps,colors
p='../../../../../siyi_cross/'
def read(f):return pd.read_csv(p+f+'.csv')
a=read('affinity').query('arm=="A0" and mode=="independent"')
b=read('interventions').query('arm=="A0" and horizon==20 and source!=0')
d=read('dense_order')
def heat(m,cap):
 return [[('#FFFFFF' if np.isnan(v) else colors.to_hex(colormaps['RdBu'](np.clip(.5+.5*v/cap,0,1)))) for v in row] for row in m]
mats=[]
for k in [100,10000]:
 m=np.full((10,10),np.nan)
 for (i,j),v in a.query('step==@k').groupby(['a','b']).cos.median().items():m[i-1,j-1]=m[j-1,i-1]=v
 mats.append(heat(m[::-1],.8))
t=b.groupby(['source','target']).gain.median().unstack()
print(t.round(3).to_string())
mats.append(heat(t.values,.02))
json.dump(mats,open('heat.json','w'))
raw=a.groupby(['step','gap','seed']).cos.mean().groupby(['gap','step']).median().unstack()
q=d.groupby(['step','arm']).Low.median().unstack().loc[200:1000:2]
print(q.index.tolist(),q.max())
assert np.all(np.diff(q.index)==20)
def doc(df,names,label,source):
 return dict(cats=list(map(str,df.index)),label=label,series=[dict(name=name,values=df[col].tolist()) for col,name in zip(df,names)],source='results/siyi_cross/'+source)
json.dump([doc(raw[[100,10000]],['Step 100','Step 10,000'],'Noise bin distance','affinity.csv. Direct x0, independent batches. Median of 3 seed means.'),doc(t.loc[[2]].T,['Reduction in excess MSE'],'Evaluation bin','interventions.csv. Bin 2 only for 20 updates after step 800. Median of 3 seeds.'),doc(q[['AL','AH','A0']],['Low first','High first','Mixed'],'Training step','dense_order.csv. Low-noise excess MSE. Median of 6 paired seeds.')],open('build/meta.json','w'))
