import numpy as np,pandas as pd,json
from pathlib import Path
ids=[11,15,23]
def read(name,n,root=Path('.')):
 runs=[]
 for s in (401,402,403):
  a=np.load(root/f'{name}{s}.npz')
  assert np.array_equal(a['step'][:n],np.arange(n)*10)
  runs.append(a['variance'][:n]/a['lam'])
 return np.stack(runs),a['lam']
def window(x):
 y=x.rolling(5,center=True).mean()
 y.iloc[[0,-1]]=x.iloc[[0,-1]]
 y.iloc[[1,-2]]=x.rolling(3,center=True).mean().iloc[[1,-2]]
 return y
def build():

 docs=[]
 def add(tag,raw,labels,src,lam=None):
  x=pd.DataFrame(np.median(raw,0),columns=labels,index=np.arange(raw.shape[1])*10)
  y=window(x)
  assert np.isfinite(y).all().all() and y.min().min()>=0
  pd.concat([x,y.add_suffix(' 5pt')],axis=1).to_csv(tag+'.csv',index_label='Training step')
  ser=[dict(name=c,values=y[c].tolist()) for c in y]+[dict(name='Target',values=[1]*len(y))]
  docs.append(dict(cats=list(map(str,x.index)),series=ser,label='Training steps',lam=lam,source='feature8/n25/'+tag+'.csv. '+src+' Median of 3 seeds. Centered 5-point average of variance ratios, N = 25,000.'))
  print(tag,'max',y.max().max(),'last',x.iloc[-1].round(3).tolist())
 for a,n in [('flat2k',201),('dense',401)]:
  vals,lam=read(a,n)
  add(a+'_directions',vals[:,:,ids],[f'Direction {i+1}' for i in ids],a,lam[ids].tolist())
 scheds=[vals[:,:201],read('Linear',201)[0],read('Cosine',201)[0]]
 for tag,ix in [('high',slice(0,4)),('low',slice(32,64))]:
  add('schedule_'+tag,np.stack([x[:,:,ix].mean(2) for x in scheds],axis=2),['Exponential','Linear','Cosine'],tag+' variance directions')
 models=[vals[:,:201],read('plain',201)[0],read('cnn',201)[0]]
 for tag,ix in [('high',slice(0,4)),('low',slice(32,64))]:
  add('architecture_'+tag,np.stack([x[:,:,ix].mean(2) for x in models],axis=2),['ResMLP','MLP','CNN'],tag+' variance directions')
 json.dump(docs,open('build/meta.json','w'))
if __name__=='__main__':build()
