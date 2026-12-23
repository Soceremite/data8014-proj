from scripts.siyi_scale import setup,gen,replay,update
from scripts.siyi_recovery import schedule,sha
from scripts.siyi_loss import aggregate,check,validation
from src.engine.sampler import heun_ode_sample
import torch,numpy as np,pandas as pd,sys,time,json
from types import SimpleNamespace
torch.set_num_threads(1)
arm=sys.argv[1];seed=int(sys.argv[2]);tag=f'followup/{arm}{seed}'
lr=.0001 if arm=='slow' else .001
r=SimpleNamespace(seed=seed,arm='A0',n=25000,gamma=0 if arm=='flat2k' else 1.5,width=256,norm=True)
data,d,m=setup(r)
assert len(data['train'])==25000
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
for block in range(500):
 idx,e,s,o=replay(seed+block*1000,'A0')
 idx=torch.randint(r.n,(64000,),generator=gen(seed+block*1000+20000))
 assert idx.max()>24000
 xb=data['train'][idx[o]].view(1000,64,64);eb=e[o].view(1000,64,64)
 sb=schedule(arm,s[o]).view(1000,64)
 for j in range(1000):
  k=block*1000+j+1
  ls.append(update(m,opt,(xb[j],sb[j],eb[j]),False))
  if k%500==0: vals.append([k,evaluate(m)])
 if k%1000==0:
  measure(k)
  if k==2000:
   orig=np.load(f'../{arm}{seed}.npz')
   assert np.array_equal(orig['variance'][200],records[-1])
 if k%10000==0:
  np.savez(tag+'.npz',lam=d.eigvals.numpy(),variance=records,step=steps)
  t=aggregate(ls);va=pd.DataFrame(vals,columns=['step','loss']);stats=check(t,va)
  low=np.mean(np.array(records[-10:])[:,32:]/d.eigvals.numpy()[None,32:],axis=1)
  print(tag,k,stats['status'],round(stats['score'],5),round(low.mean(),4),round(time.time()-start,1),flush=True)
  t.to_csv(tag+'_train.csv',index=False);va.to_csv(tag+'_val.csv',index=False)
  json.dump(dict(step=k,**stats),open(tag+'.json','w'))
  if k%50000==0:torch.save(m.state_dict(),tag+str(k)+'.pt')

  if k==150000:
   q=np.load(f'{arm}{seed}.npz')
   np.testing.assert_array_equal(q['variance'],records)
  if k>=200000 and stats['status']=='converged':
   recent=np.mean(np.array(records[-60:])[:,32:]/d.eigvals.numpy()[None,32:],axis=1).reshape(-1,10).mean(1)
   if (abs(recent[-2:]-1)<=.10).all() or (max(recent)-min(recent)<.05 and abs(recent[-3:].mean()-recent[:3].mean())<.015):
    torch.save(m.state_dict(),tag+'final.pt')
    print('stop',k,recent,flush=True)
    break
