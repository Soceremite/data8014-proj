import numpy as np,pandas as pd,matplotlib.pyplot as plt
from measure import read
fig,axes=plt.subplots(2,3,figsize=(14,7.2),layout='constrained',sharex=True,sharey='row')
rows=[]
for col,(arm,name) in enumerate([('dense','Residual MLP'),('plain','Plain MLP'),('cnn','Local CNN')]):
 a,lam=read(arm,201)
 for row,(group,ix) in enumerate([('High variance',slice(0,4)),('Low variance',slice(32,64))]):
  ax=axes[row,col];m=a[:,:,ix].mean(2)
  x=np.arange(201)*10
  for seed,y in zip([401,402,403],m):
   close=np.abs(y-1)<=.2
   first=next((t for t,q in zip(x,close) if q),np.nan)
   sustained=next((x[k] for k in range(len(x)-10) if close[k:k+11].all()),np.nan)
   rows.append([name,group,seed,first,sustained,y.max(),y[-1]])
   ax.plot(x,y,color='#73a6e2',alpha=.52,lw=.7)
  ax.plot(x,np.median(m,0),lw=1.8,color='#104da0')
  ax.axhline(1,ls='--',color='#bc4b2d',lw=1.5)
  ax.set_yscale('log');ax.set_xlim(0,2000);ax.set_ylim(.01,40)
  ax.set_yticks([.01,.1,1,10,40],['0.01','0.1','1','10','40'])
  ax.grid(axis='y',alpha=.2)
  ax.spines[['top','right']].set_visible(False)
  if col==0:ax.set_ylabel(group+'\nGenerated / true variance')
  if row==0:ax.set_title(name,weight='bold',fontsize=14)
  else:ax.set_xlabel('Training steps')
fig.suptitle('Unsmoothed variance ratios on a logarithmic scale',fontsize=18,weight='bold')
fig.supxlabel('Dark blue shows the median of three seeds. The dashed line marks 1. Ratios below 0.01 fall outside the plot.',fontsize=10)
fig.savefig('network_raw.png',dpi=145)
df=pd.DataFrame(rows,columns=['model','group','seed','first_within_20pct','first_100_steps_within_20pct','peak','step2000'])
print(df.round(3).to_string(index=False));df.to_csv('network.csv',index=False)
