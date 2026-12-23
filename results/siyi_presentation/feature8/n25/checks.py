import numpy as np,pandas as pd,json,matplotlib.pyplot as plt
from scripts.siyi_loss import check
from pathlib import Path
rows=[]
arms=['flat2k','dense','Linear','Cosine','slow','plain','cnn']
fig,axes=plt.subplots(4,2,figsize=(13,13),layout='constrained')
for ax,arm,title in zip(axes.flat,arms,['Flat spectrum','Steep spectrum','Linear schedule','Cosine schedule','Steep spectrum, LR 0.0001','Plain MLP','Local CNN']):
 for seed in [401,402,403]:
  tag=f'{arm}{seed}'
  train=pd.read_csv(tag+'_train.csv')
  val=pd.read_csv(tag+'_val.csv').query('step>0')
  stats=check(train,val)
  result=json.load(open(tag+'.json'))
  assert stats['status']==result['status'] and abs(stats['score']-result['score'])<1e-9
  assert train.step.max()==val.step.max()==result['step']
  d=json.load(open(tag+'_start.json'));assert d['n']==25000
  ref=json.load(open(f'dense{seed}_start.json'));assert arm=='cnn' or ref['init']==d['init']
  if arm!='flat2k':assert ref['train']==d['train']

  rows.append(dict(tag=tag,end=result['step'],**stats))
  for t,c,l in [(train,'#1355b0','Train'),(val,'#bf452a','Validation')]:
   ax.plot(t.step,t.loss,lw=.85,alpha=.67,color=c,label=l if seed in [401,611] else None)
 ax.set_title(title,loc='left',weight='bold')
 ax.set_xlabel('Training steps');ax.set_ylabel('Direct x₀ MSE')
 ax.spines[['top','right']].set_visible(False)
 ax.legend(ncol=2,frameon=False,fontsize=9)
axes.flat[-1].axis('off')
fig.suptitle('Loss checks across 21 fresh runs   ·   25,000 examples',weight='bold',fontsize=17)
fig.savefig('loss_checks.png',dpi=125)
t=pd.DataFrame(rows);t.to_csv('checks.csv',index=False)
print(t[['tag','end','score','status']].round(5).to_string(index=False))
assert t.status.eq('converged').all()
