import numpy as np,pandas as pd,json
import matplotlib.pyplot as plt
from scripts.siyi_loss import check
d=pd.read_csv('raw.csv'); end=d.step.max()
lam=np.load('dense401.npz')['lam'][32:]
u=(np.sqrt(lam)-.01)/79.99
prob={'Linear':u,'Cosine':np.arccos(1-2*u)/np.pi,'Exponential':np.log(np.sqrt(lam)/.01)/np.log(8000)}
print({k:round(v.mean()*100,3) for k,v in prob.items()})
df=d.query('step>0').copy()
df['until']=((df.step-1)//10000+1)*10000
b=df.groupby(['arm','seed','until'])[['high','low','low_mae']].mean().reset_index()
b.to_csv('blocks_per_seed.csv',index=False)
a=df.groupby(['arm','step','until'])[['high','low','low_mae']].median().reset_index()
b0=a.groupby(['arm','until'])[['high','low','low_mae']].mean().reset_index()
b0.to_csv('blocks.csv',index=False)
print(b0[b0.until==end].round(4));print(b[b.until==end].round(3))
print('first two consecutive windows, ±10%')
for key,g in b0.groupby('arm'):
 ok=(g.low-1).abs()<=.1
 print(key,g.until[ok & ok.shift(1,fill_value=False)].tolist()[:1])
fig,axes=plt.subplots(2,3,figsize=(13,6),layout='constrained',sharex=True,sharey='row')
for col,(arm,title) in enumerate([('dense','Exponential'),('Cosine','Cosine'),('Linear','Linear')]):
 for i,(suffix,lab) in enumerate([('train','Training MSE'),('val','Validation MSE')]):
  ax=axes[i,col]
  for seed,color in zip([401,402,403],['#1761b4','#cc4527','#714ca4']):
   f=pd.read_csv(f'{arm}{seed}_{suffix}.csv');f=f[f.step<=end]
   ax.plot(f.step/1000,f.loss,c=color,lw=.85,alpha=.8,label=str(seed))
  if not col:ax.set_ylabel(lab)
  if not i:ax.set_title(title,weight='bold')
  if i:ax.set_xlabel('Training steps (thousands)')
  ax.spines[['top','right']].set_visible(False)
  ax.set_xlim(0,end/1000);ax.grid(alpha=.17)
axes[0,0].legend(frameon=False,ncol=3,fontsize=9)
fig.suptitle('Direct x₀ loss across nine fresh runs',fontsize=17,weight='bold')
fig.savefig('loss.png',dpi=140)
