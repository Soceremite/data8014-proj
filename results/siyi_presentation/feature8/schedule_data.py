import numpy as np,pandas as pd,json
from pathlib import Path
base=Path('../../siyi_scale')
fresh=Path('../../siyi_recovery/fresh')
data=json.load(open('build/ratio.json'))
seeds=[401,402,403]
for seed in seeds:
 old=json.load(open(base/f'A0_{seed}/start.json'))
 for arm in ['Linear','Cosine']:
  new=json.load(open(fresh/f'{arm}_{seed}/start.json'))
  assert old['train']==new['train'] and old['initial']==new['init']
def load(arm,n):
 runs=[np.load(f'{arm}{seed}.npz') for seed in seeds]
 assert all(np.array_equal(a['step'][:n],np.arange(n)*10) and np.array_equal(a['lam'],runs[0]['lam']) for a in runs)
 if arm=='dense':
  for seed,a in zip(seeds,runs):
   old=np.load(base/f'A0_{seed}/variances.npz')
   ix=old['step']<=4000
   assert np.array_equal(a['variance'][old['step'][ix]//10],old['variance'][ix])
 return np.stack([a['variance'][:n]/a['lam'] for a in runs])
def fill(d,df,tag):
 sm=df.rolling(5,center=True,min_periods=1).mean()
 pd.concat([df,sm.add_suffix(' (5-point mean)')],axis=1).to_csv(tag+'.csv',index_label='Training step')
 d.update(cats=list(map(str,df.index)),series=[dict(name=c,values=sm[c].tolist()) for c in df]+[dict(name='Target ratio',values=[1]*len(df))],label='Training steps')
 print(tag,sm.max().max(),sm.iloc[::50].round(3))
 assert sm.min().min()>=0
v=load('dense',401)
fill(data[1],pd.DataFrame(np.median(v[:,:,[11,15,23]],axis=0),index=np.arange(401)*10,columns=[a['name'] for a in data[1]['series'][:3]]),'steep_4000_ratio')
arms={'Exponential':v[:,:201],'Linear':load('Linear',201),'Cosine':load('Cosine',201)}
out=data[:2]
for tag,ids in [('high',slice(0,4)),('low',slice(32,64))]:
 df=pd.DataFrame({a:np.median(x[:,:,ids].mean(2),axis=0) for a,x in arms.items()},index=np.arange(201)*10)
 d=dict(source='feature8/{dense,Linear,Cosine}{401,402,403}.npz. '+tag+' variance group (top 4 or bottom 32). Mean of directional variance ratios, median over seeds, centered 5-point mean. 2048 draws per seed.')
 fill(d,df,'schedule_'+tag)
 out.append(d)
json.dump(out+[data[-1]],open('build/meta.json','w'))
