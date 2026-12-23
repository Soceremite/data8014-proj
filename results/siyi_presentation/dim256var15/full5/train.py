from pathlib import Path
import sys, torch, pandas as pd, numpy as np
from scripts.siyi_loss import validation,aggregate,check
from scripts.siyi_scale import gen,replay,update,load_data,set_seed,M3TrainableMLP
root=Path(__file__).resolve().parent
def run(a,s):
    torch.set_num_threads(1)
    set_seed(s)
    d=256 if a=='D256' else 64
    n={'IN1':1000,'IN20':20000}.get(a,5000)
    scale=1.5**0.5 if a=="IVar15" else 1
    cfg=dict(dist_seed=s,dim=d,n_train=n,alpha=1.5 if a=='A0' else 0)
    if a=='IAN':cfg['dist']='nongauss'
    data,_=load_data(cfg,s)
    m=M3TrainableMLP(dim=d,width=256)
    opt=torch.optim.Adam(m.parameters(),lr=.001)
    assert not opt.state
    for key in ('train','val_cal'):data[key]=data[key]*scale
    fn=validation(data,s,False)
    obs=[(0,fn(m))]
    losses=[]
    end=40000 if (a,s)==("D256",402) else 20000
    for b in range(end//1000):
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
            if k%5==0:obs.append((k,fn(m)))
        if k%5000==0:print(a,s,k,flush=True)
    v=pd.DataFrame(obs,columns=['step','loss']).set_index('step')
    orig=pd.read_csv(root.parents[2]/f'siyi_loss_timing/data100/{a}_{s}.csv').set_index('step').loc[:end]
    assert len(orig)==end//100+1 and len(v)==end//5+1
    np.testing.assert_allclose(v.loss.loc[orig.index],orig.loss_val,rtol=1e-6,atol=1e-7)
    tr=aggregate(losses)
    np.testing.assert_allclose(tr.loss,orig.loss_train.iloc[1:],rtol=1e-6,atol=1e-7)
    q=check(tr,v.reset_index())
    v.to_csv(root/f'{a}_{s}.csv')
    print(a,s,q['status'],q['score'],flush=True)
if __name__=='__main__':
    for a in sys.argv[2:]:run(a,int(sys.argv[1]))
