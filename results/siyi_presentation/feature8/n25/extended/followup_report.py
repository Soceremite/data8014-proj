from pathlib import Path
import numpy as np,pandas as pd,json
from matplotlib import pyplot as plt
p=Path('followup')
fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained')
rows=[]
for seed,c in zip([401,402,403],['#1167D1','#8D4BC3','#C65121']):
 tag=p/f'Cosine{seed}'
 stats=json.load(open(str(tag)+'.json'))
 q=np.load(str(tag)+'.npz')
 y=(q['variance'][:,32:]/q['lam'][32:]).mean(axis=1)
 assert q['step'][-1]==stats['step']
 if stats['step']>=150000:np.testing.assert_array_equal(q['variance'][:151],np.load(f'Cosine{seed}.npz')['variance'])
 b=y[1:].reshape(-1,10).mean(axis=1)
 t=np.arange(1,len(b)+1)*10000
 rows.extend(zip([seed]*len(t),t,b))
 axs[0].plot(t/1000,b,label=str(seed),color=c)
 for ax,s in zip(axs[1:],['train','val']):
  d=pd.read_csv(str(tag)+'_'+s+'.csv')
  ax.plot(d.step/1000,d.loss,color=c,lw=.8,alpha=.8)
 print(seed,stats['step'],stats['status'],b[-6:])
axs[0].axhline(1,color='#8993A4',ls='--');axs[0].legend()
for ax,name in zip(axs,['Low variance ratio (10k blocks)','Training MSE','Validation MSE']):
 ax.set_title(name);ax.set_xlabel('Training steps (thousands)');ax.grid(alpha=.15)
pd.DataFrame(rows,columns=['seed','until','low_ratio']).to_csv(p/'windows.csv',index=False)
fig.savefig(p/'overview.png',dpi=145)
