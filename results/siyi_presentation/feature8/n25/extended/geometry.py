import pandas as pd,numpy as np,torch
from scripts.siyi_scale import setup,gen
from scripts.siyi_fourier import Local
from src.engine.sampler import heun_ode_sample
from types import SimpleNamespace
torch.set_num_threads(1)
rows=[]
for s in (401,402,403):
 _,d,_=setup(SimpleNamespace(seed=s,arm='A0',n=25000,gamma=1.5,width=256,norm=True))
 m=Local()
 m.load_state_dict(torch.load(f'../cnn{s}.pt',map_location='cpu',weights_only=True));m.eval()
 lam=d.eigvals.double().numpy()
 U=d.U.double().numpy()
 cov=np.einsum('ik,jk,k->ij',U,U,lam)
 avg=sum(np.roll(cov,(i,i),axis=(0,1)) for i in range(64))/64
 err=np.linalg.norm(cov-avg)/np.linalg.norm(cov)
 x=heun_ode_sample(m.forward_F,2048,64,.01,80,generator=gen(40000+s))
 y=torch.roll(x,1,1)
 sig=torch.ones(2048)
 with torch.no_grad():
  delta=(torch.roll(m.forward_F(x,sig),1,1)-m.forward_F(y,sig)).abs().max().item()
 assert delta<1e-5
 v=(x@d.U.float()).var(0).numpy()
 early=np.load(f'../cnn{s}.npz')['variance'][-1]
 for k,p in [('true',lam),('shift average',np.einsum('ik,ij,jk->k',U,avg,U)),('2000',early),('10000',v)]:
  rows.append([s,k,err,delta,p[:4].mean(),p[32:].mean(),(p[:4]/lam[:4]).mean(),(p[32:]/lam[32:]).mean()])
df=pd.DataFrame(rows,columns=['seed','source','relative_projection_error','shift_test_max_difference','high_variance','low_variance','high_ratio','low_ratio'])
df.to_csv('cnn_geometry.csv',index=False)
print(df.groupby('source').median().round(4).to_string())
