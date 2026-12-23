from scripts.siyi_scale import setup,gen,replay,update
from scripts.siyi_recovery import schedule,sha
from scripts.siyi_loss import aggregate,check,validation
from src.engine.sampler import heun_ode_sample
import torch,numpy as np,pandas as pd,sys,time,json
from types import SimpleNamespace
torch.set_num_threads(1)
arm=sys.argv[1];seed=int(sys.argv[2]);tag=f'{arm}{seed}'
lr=.0001 if arm=='slow' else .001
r=SimpleNamespace(seed=seed,arm='A0',n=25000,gamma=0 if arm=='flat2k' else 1.5,width=256,norm=True)
data,d,m=setup(r)
assert len(data['train'])==25000
if arm=='plain':
 from types import MethodType
 def without_residual(self,x,t_emb):
  return self.fc(torch.nn.functional.silu(self.norm(x)+t_emb))
 for layer in m.backbone.blocks:
  layer.forward=MethodType(without_residual,layer)
if arm=='cnn':
 from scripts.siyi_fourier import Local
 torch.manual_seed(seed)
 m=Local()
assert sum(p.numel() for p in m.parameters())==(1297 if arm=='cnn' else 381248)
opt=torch.optim.Adam(m.parameters(),lr=lr)
assert not opt.state
json.dump(dict(seed=seed,n=r.n,lr=lr,arm=arm,train=sha(data['train']),init=sha(*m.parameters())),open(tag+'_start.json','w'))
evaluate=validation(data,seed,False)
records=[];steps=[];ls=[];vals=[];start=time.time()
@torch.no_grad()
def measure(k):
 m.eval()
 x=heun_ode_sample(m.forward_F,2048,64,.01,80,generator=gen(40000+seed))
 records.append((x@d.U.float()).var(0).numpy());steps.append(k)
 m.train()
measure(0)
for block in range(150):
 idx,e,s,o=replay(seed+block*1000,'A0')
 idx=torch.randint(r.n,(64000,),generator=gen(seed+block*1000+20000))
 assert idx.max()>24000
 xb=data['train'][idx[o]].view(1000,64,64);eb=e[o].view(1000,64,64)
 sb=schedule(arm,s[o]).view(1000,64)
 for j in range(1000):
  k=block*1000+j+1
  ls.append(update(m,opt,(xb[j],sb[j],eb[j]),False))
  if k%500==0: vals.append([k,evaluate(m)])
  if k%10==0 and ((arm=='slow' and 3000<=k<=4000) or (arm!='slow' and k<=(4000 if arm=='dense' else 2000))):measure(k)
 if k<=4000:
  np.savez(tag+'.npz',lam=d.eigvals.numpy(),variance=records,step=steps)
  print(tag,k,time.time()-start,flush=True)
 if k in [10000,20000,30000,50000,75000,100000,125000,150000]:
  t=aggregate(ls);va=pd.DataFrame(vals,columns=['step','loss']); stats=check(t,va)
  print(tag,k,stats['status'],stats['score'],time.time()-start,flush=True)
  t.to_csv(tag+'_train.csv',index=False);va.to_csv(tag+'_val.csv',index=False)
  json.dump(dict(step=k,**stats),open(tag+'.json','w'))
  if stats['status']=='converged' or k==150000:
   torch.save(m.state_dict(),tag+'.pt');break
