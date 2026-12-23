import json,pandas as pd,numpy as np,matplotlib.pyplot as plt
from pathlib import Path
from measure import ids
rows=[];series=[]
fig,axes=plt.subplots(2,2,figsize=(12,6.8),layout='constrained',sharex=True,sharey=True)
for i,(arm,lr) in enumerate([('dense',.001),('slow',.0001)]):
 for j,n in enumerate([5000,25000]):
  root=Path('.') if j else Path('..') if i==0 else Path('../hw2_compare')
  mat=[]
  for s in [401,402,403]:
   z=np.load(root/f'{arm}{s}.npz')
   assert np.array_equal(z['step'][-101:],np.arange(3000,4001,10))
   mat.append(z['variance'][-101:]/z['lam'])
  m=np.median(mat,0)
  for name,a in zip(['401','402','403','Median'],mat+[m]):
   for group,sub in [('Selected',a[:,ids]),('All 64',a)]:
    rows.append(dict(N=n,lr=lr,seed=name,group=group,jitter=abs(np.diff(sub,axis=0)).mean(),mae=abs(sub-1).mean(),mean_ratio=sub.mean()))
  ax=axes[i,j];ax.axhline(1,color='#33455e',lw=1.3,ls='--')
  for idx,color in zip(ids,['#095fc9','#ba4028','#8051ba']):
   ax.plot(z['step'][-101:],m[:,idx],lw=1.4,color=color,label=f'λ = {z["lam"][idx]:.3f}')
  ax.set_title(f'{n:,} training examples    ·    LR {lr}',loc='left',weight='bold',color='#142946')
  ax.legend(loc='upper left',frameon=False,ncol=3,fontsize=9)
  ax.spines[['top','right']].set_visible(False)
  ax.grid(axis='y',alpha=.15)
  ax.set_xlim(3000,4000)
  if not j: ax.set_ylabel('Generated / true variance')
  if i:ax.set_xlabel('Training steps')
  series.append(m[:,ids].max())
axes[0,0].set_ylim(0,max(series)*1.16)
fig.suptitle('Variance recovery without smoothing',fontsize=17,weight='bold',color='#142946')
fig.savefig('raw_comparison.png',dpi=170)
t=pd.DataFrame(rows);t.to_csv('size_comparison.csv',index=False)
print(t[t.seed=='Median'].round(4).to_string(index=False))
