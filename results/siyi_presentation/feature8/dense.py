import numpy as np,pandas as pd,torch,sys,time
from scripts.siyi_scale import ROOT,setup,replay,update,gen,pred
from src.engine.sampler import heun_ode_sample
torch.set_num_threads(1)
seed=int(sys.argv[1])
r=next(pd.read_csv(ROOT/'plan.csv').query("arm=='A0' and seed==@seed").itertuples())
data,d,m=setup(r)
opt=torch.optim.Adam(m.parameters(),lr=.001)
orig=np.load(ROOT/f'A0_{seed}/variances.npz')
records=[]
start=time.time()
def measure(k):
 m.eval()
 x=heun_ode_sample(pred(m,False),2048,64,.01,80,generator=gen(40000+seed))
 var=(x@d.U.float()).var(0).numpy()
 if k in orig['step'] and k<10000:
  diff=abs(var-orig['variance'][orig['step']==k][0]).max()
  print(k,'max diff',diff,round(time.time()-start,2),flush=True)
  assert diff<1e-5
 records.append(var)
 m.train()
measure(0)
for block in range(10):
 idx,e,s,o=replay(seed+block*1000,'A0')
 xb=data['train'][idx[o]].view(1000,64,64)
 eb=e[o].view(1000,64,64)
 sb=s[o].view(1000,64)
 for j in range(1000):
  update(m,opt,(xb[j],sb[j],eb[j]),False)
  if (j+1)%10==0:measure(block*1000+j+1)
 np.savez(f'dense{seed}.npz',lam=d.eigvals.numpy(),variance=records,step=np.arange(len(records))*10)
