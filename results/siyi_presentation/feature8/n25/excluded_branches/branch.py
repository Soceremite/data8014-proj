import json,sys,torch,numpy as np,pandas as pd
from torch import nn
from scripts.siyi_fourier import dataset,gen,sigma,aggregate,check
from src.engine.sampler import heun_ode_sample
torch.set_num_threads(1)
seed=int(sys.argv[1])
swap=int(sys.argv[2])
tag=f'fullband{swap}_{seed}'
torch.manual_seed(seed)
U,lam,data,v=dataset('natural',seed)
extra=(torch.randn(20000,64,generator=gen(seed+21200))*lam.sqrt())@U.T
data=torch.cat([data,extra])
assert data.shape==(25000,64)
idx=torch.full((64,),2,dtype=torch.long)
idx[1:29]=0
idx[35:63]=1
assert (lam[idx==0]==1.8).all() and (lam[idx==1]==.2).all()
if swap: idx=torch.where(idx<2,1-idx,idx)
def branch(w):
 b=nn.Sequential(nn.Linear(1,w),nn.SiLU(),nn.Linear(w,1))
 nn.init.zeros_(b[-1].weight)
 nn.init.constant_(b[-1].bias,-2.)
 return b
net=nn.ModuleList([branch(128),branch(8),branch(32)])
def gains(s):
 h=s[:,None].log()/4
 return torch.cat([b(h) for b in net],1).sigmoid()
def out(y,s):
 return ((y@U)*gains(s)[:,idx])@U.T
opt=torch.optim.Adam(net.parameters(),lr=.001)
rng=gen(seed+400)
e=torch.randn(v.shape,generator=gen(seed+300))
sv=sigma((torch.arange(10)+.5)/10,'exp').repeat_interleave(1024)
xv=v.repeat(10,1)
yv=xv+e.repeat(10,1)*sv[:,None]
base=(torch.randn(2048,64,generator=gen(seed+700))@U).var(0)
vals=[];ls=[];rows=[]
@torch.no_grad()
def evaluate(k):
 if k%500==0:
  vals.append([k,(out(yv,sv)-xv).square().mean().item()])
 # Each spectral branch acts by a scalar. Propagate unit inputs through the identical Heun solver.
 g=gen(53)
 z=torch.randn(1,3,generator=gen(53))
 amp=heun_ode_sample(lambda x,s:x*gains(s),1,3,.01,80,generator=g)/z
 ratio=base*amp[0,idx].square()/lam
 if k in [0,500,2000,10000]:
  full=(heun_ode_sample(out,2048,64,.01,80,generator=gen(seed+700))@U).var(0)/lam
  assert torch.allclose(full,ratio,atol=1e-4,rtol=1e-4)
 rows.append([k,ratio[1:29].mean().item(),ratio[35:63].mean().item()])
evaluate(0)
for k in range(1,50001):
 x=data[torch.randint(len(data),(64,),generator=rng)]
 s=sigma(torch.rand(64,generator=rng),'exp')
 y=x+torch.randn(x.shape,generator=rng)*s[:,None]
 opt.zero_grad(set_to_none=True)
 loss=(out(y,s)-x).square().mean()
 loss.backward()
 opt.step()
 ls.append(loss.item())
 if k%(10 if k<=6000 else 100)==0:evaluate(k)
 if k in [1000,2000,4000,10000,20000,30000,50000]:
  df=pd.DataFrame(rows,columns=['step','high','low'])
  df.to_csv(tag+'.csv',index=False)
  print(k,rows[-1],flush=True)
  if k>=10000:
   t=aggregate(ls);va=pd.DataFrame(vals,columns=['step','loss'])
   stats=check(t,va[va.step>0])
   print(stats,flush=True)
   t.to_csv(tag+'_train.csv',index=False);va.to_csv(tag+'_val.csv',index=False)
   json.dump(dict(step=k,n=len(data),**stats),open(tag+'.json','w'))
   torch.save(net.state_dict(),tag+'.pt')
   if stats['status']=='converged':break
