from scripts.siyi_recovery import ROOT,setup,schedule,objective,gen,replay,STEPS
from src.engine.sampler import heun_ode_sample
import torch,numpy as np,sys,time
torch.set_num_threads(1)
arm=sys.argv[1]
seed=int(sys.argv[2])
data,d,m,dim,scale,noise=setup(arm,seed)
opt=torch.optim.Adam(m.parameters(),lr=.001)
records=[]
start=time.time()
@torch.no_grad()
def measure(k):
 m.eval()
 if k in STEPS:
  st=torch.load(ROOT/'fresh'/f'{arm}_{seed}'/'ckpts'/f'{k}.pt',weights_only=True,map_location='cpu')['model']
  assert all(torch.equal(v,st[key]) for key,v in m.state_dict().items())
  print(k,'identical',round(time.time()-start,1),flush=True)
 x=heun_ode_sample(m.forward_F,2048,64,.01,80,generator=gen(40000+seed))
 records.append((x@d.U.float()).var(0).numpy())
 m.train()
measure(0)
for block in range(2):
 idx,e,s,o=replay(seed+block*1000,'A0')
 xb=data['train'][idx[o]].view(1000,64,64)
 eb=e[o].view(1000,64,64)
 sb=schedule(arm,s[o]).view(1000,64)
 for j in range(1000):
  xx,ee,ss=xb[j],eb[j],sb[j]
  yy=xx+ss[:,None]*ee
  opt.zero_grad(set_to_none=True)
  loss=objective(arm,xx,ee,ss,m.forward_F(yy,ss),yy)
  loss.backward()
  opt.step()
  if (j+1)%10==0:measure(block*1000+j+1)
 np.savez(f'{arm}{seed}.npz',lam=d.eigvals.numpy(),variance=records,step=np.arange(len(records))*10)
