import torch,numpy as np,sys,pandas as pd,json
from scripts.siyi_scale import setup,gen
from scripts.siyi_fourier import Local
from src.engine.sampler import heun_ode_sample
from types import SimpleNamespace,MethodType
from pathlib import Path
torch.set_num_threads(1)
@torch.no_grad()
def evaluate(arm,seed):
 tag=f'{arm}{seed}'
 data,d,m=setup(SimpleNamespace(seed=seed,arm='A0',n=25000,gamma=1.5,width=256,norm=True))
 if arm=='cnn':m=Local()
 if arm=='plain':
  def nores(self,x,t):
   return self.fc(torch.nn.functional.silu(self.norm(x)+t))
  for b in m.backbone.blocks:b.forward=MethodType(nores,b)
 m.load_state_dict(torch.load(tag+'.pt',weights_only=True,map_location='cpu'));m.eval()
 k=json.load(open(tag+'.json'))['step']
 x=heun_ode_sample(m.forward_F,2048,64,.01,80,generator=gen(40000+seed))
 v=((x@d.U.float()).var(0)/d.eigvals).numpy()
 q=np.load(tag+'.npz')
 r=q['variance']/q['lam']
 return [dict(arm=arm,seed=seed,step=t,high=y[:4].mean(),low=y[32:].mean(),mae=abs(y-1).mean()) for t,y in [(t,r[t//10]) for t in [0,100,500,1000,2000]]+[(k,v)]]
rows=[]
for a in ['dense','plain','cnn','Linear','Cosine']:
 for s in (401,402,403):
  if Path(f'{a}{s}.pt').exists():rows+=evaluate(a,s)
df=pd.DataFrame(rows)
df.to_csv('endpoint.csv',index=False)
print(df.groupby(['arm',df.step.astype(str).where(df.step<=2000,'final')]).median(numeric_only=True)[['high','low','mae']].round(3))
