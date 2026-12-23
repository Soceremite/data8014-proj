from pathlib import Path
import sys, torch, pandas as pd, numpy as np
from scripts.siyi_loss import validation,aggregate,check
from scripts.siyi_scale import gen,replay,update,load_data,set_seed,M3TrainableMLP
root=Path(__file__).resolve().parent
def run(a,s):
    torch.set_num_threads(1)
    set_seed(s)
    d=128 if a=='D128' else 64
    n={'N1':1000,'N20':20000}.get(a,5000)
    scale={'Half':.5,'Scale2':2}.get(a,1)
    cfg=dict(dist_seed=s,dim=d,n_train=n,alpha=0 if a in ['I','D128'] else 2 if a=='S' else 1.5)
    if a=='AN':cfg['dist']='nongauss'
    data,_=load_data(cfg,s)
    m=M3TrainableMLP(dim=d,width=256)
    opt=torch.optim.Adam(m.parameters(),lr=.001)
    assert not opt.state
    for key in ('train','val_cal'):data[key]=data[key]*scale
    fn=validation(data,s,False)
    obs=[(0,fn(m))]
    losses=[]
    for b in range(50):
        seed=s+1000*b
        idx,e,sig,o=replay(seed,'A0')
        if n!=5000:idx=torch.randint(n,(64000,),generator=gen(seed+20000))
        if d!=64:e=torch.randn(len(idx),d,generator=gen(seed+4000000))
        X=data['train'][idx[o]].view(1000,64,d)
        E=e[o].view_as(X)
        S=sig[o].view(1000,64)
        for j in range(1000):
            k=1000*b+j+1
            losses.append(update(m,opt,(X[j],S[j],E[j]),False))
            if k%100==0 or (k<=500 and k%5==0):obs.append((k,fn(m)))
        if k%10000:continue
        v=pd.DataFrame(obs,columns=['step','loss'])
        v[v.step<=500].to_csv(Path.cwd()/f'{a}_{s}.csv',index=False); v=v[v.step%100==0]
        t=aggregate(losses)
        q=check(t,v)
        p=root.parents[1]/f'siyi_recovery/fresh/{a}_{s}/validation.csv'
        if a in ['Half','Scale2']:p=root.parents[1]/f'siyi_recovery/fresh/{a}_{s}/validation.csv'
        if p.exists():
            z=v.merge(pd.read_csv(p),on='step')
            np.testing.assert_allclose(z.loss_x,z.loss_y,atol=1e-7,rtol=1e-6)
        v.merge(t,on='step',how='left',suffixes=('_val','_train')).to_csv(root/f'{a}_{s}.csv',index=False)
        print(a,s,k,q['status'],q['score'],flush=True)
        if k>=20000 and q['status'] in ['converged','overfit_risk']:break
if __name__=='__main__':
    for a in sys.argv[2:]:run(a,int(sys.argv[1]))
