from pathlib import Path
import pandas as pd,numpy as np,json,sys
from scripts.siyi_loss import check
import matplotlib.pyplot as plt
seeds=[401,402,403];arms=['dense','Linear','Cosine'];labels=['Exponential','Linear','Cosine']
n=int(sys.argv[1])
docs=json.load(open('../build/meta.json'))
def smooth(df):
 z=df.rolling(5,center=True,min_periods=1).mean()
 z.iloc[[0,-1]]=df.iloc[[0,-1]]
 z.iloc[[1,-2]]=df.rolling(3,center=True).mean().iloc[[1,-2]]
 return z
def make(df,file,src):
 sm=smooth(df)
 pd.concat([df,sm.add_suffix(' (5pt)')],axis=1).to_csv(file+'.csv',index_label='step')
 return dict(cats=list(map(str,df.index)),label='Training steps',series=[dict(name=c,values=sm[c].tolist()) for c in sm]+[dict(name='Target',values=[1]*len(sm))],source='n25/extended/'+file+'.csv. '+src+'. Group mean of generated variance divided by true variance in each direction, median of seeds 401–403, centered 5-point mean.')
data=[];stats=[]
for a,label in zip(arms,labels):
 for seed in seeds:
  key=f'{a}{seed}'
  d=np.load(key+'.npz');steps=d['step'][:n+1]
  assert np.array_equal(steps,np.arange(n+1)*1000)
  old=np.load('../'+key+'.npz')
  for k in range(3):np.testing.assert_array_equal(d['variance'][k],old['variance'][k*100])
  ratios=d['variance'][:n+1]/d['lam']
  t=pd.read_csv(key+'_train.csv').query('step<=@n*1000')
  v=pd.read_csv(key+'_val.csv').query('step<=@n*1000')
  assert t.step.max()==v.step.max()==n*1000
  stats.append(dict(arm=label,seed=seed,**check(t,v)))
  data.append(pd.DataFrame(dict(arm=label,seed=seed,step=steps,high=ratios[:,:4].mean(1),low=ratios[:,32:].mean(1),low_mae=abs(ratios[:,32:]-1).mean(1))))
df=pd.concat(data)
df.to_csv('raw.csv',index=False)
st=pd.DataFrame(stats);st.to_csv('loss_check.csv',index=False)
print(st[['arm','seed','score','status']].round(4).to_string(index=False))
p=df.groupby(['step','arm']).median(numeric_only=True).reset_index()
p['block']=(p.step-1)//10000+1
print(p.groupby(['block','arm']).low.mean().unstack().round(3).tail(8))
print('last10k',p[p.step>(n-10)*1000].groupby('arm')[['high','low','low_mae']].mean().round(3))
for i,group in enumerate(['high','low']):
 f=p.pivot(index='step',columns='arm',values=group)[labels]
 docs[2+i]=make(f,'schedule_'+group,'Heun 30, 2048 samples, measured every 1000 updates')
cnn=pd.DataFrame({lab:docs[i]['series'][2]['values'] for i,lab in [(4,'High variance'),(5,'Low variance')]},index=np.arange(201)*10)
orig=pd.DataFrame({lab:pd.read_csv('../architecture_'+g+'.csv').CNN.to_numpy() for g,lab in [('high','High variance'),('low','Low variance')]},index=cnn.index)
orig=orig.loc[:200]
data=make(orig,'cnn','Local CNN every 10 updates through step 200')
means=[]
for seed in seeds:
 q=np.load('../cnn%d.npz'%seed)
 assert q['step'][20]==200
 v=q['variance'][20]
 means.append([v[:4].mean(),v[32:].mean()])
np.testing.assert_allclose(np.median(means,axis=0),[1.8458334,1.744631],rtol=1e-5)
np.testing.assert_allclose(orig.loc[200],[.291392,22.030256],rtol=1e-5)
json.dump(docs[:4]+[data],open('build/meta.json','w'))
fig,ax=plt.subplots(2,3,figsize=(14,6.6),sharex=True,layout='constrained')
for col,(a,name) in enumerate(zip(arms,labels)):
 for i,metric in enumerate(['high','low']):
  g=ax[i,col]
  f=df[df.arm==name].pivot(index='step',columns='seed',values=metric)
  g.plot(f.index/1000,f.values,alpha=.35,lw=.85,color='#5797d7')
  g.plot(f.index/1000,f.median(axis=1),color='#1253aa',lw=1.5)
  g.axhline(1,color='#b3452c',ls='--',lw=1.3)
  g.set_ylim(0,max(1.65,f.max().max()*1.04));g.set_xlim(0,n)
  if not col:g.set_ylabel(('High' if i==0 else 'Low')+' variance ratio')
  if not i:g.set_title(name,weight='bold')
  if i:g.set_xlabel('Training steps (thousands)')
  g.spines[['top','right']].set_visible(False)
fig.suptitle('Variance recovery across training noise schedules',fontsize=18,weight='bold')
fig.supxlabel('Unsmoothed values every 1,000 updates. Dark blue shows the median of three runs. The dashed line marks the target.',fontsize=11)
fig.savefig('schedules.png',dpi=150)
