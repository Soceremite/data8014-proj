from pathlib import Path
import sys, torch, pandas as pd, numpy as np
from scripts.siyi_loss import validation,aggregate,check
from scripts.siyi_scale import gen,replay,update,load_data,set_seed,M3TrainableMLP
root=Path(__file__).resolve().parent
def run(a,s):
    torch.set_num_threads(1)
    set_seed(s)
    d=512 if a=='D512' else 64
    n={'IN1':1000,'IN20':20000}.get(a,5000)
    scale={'Half':.5,'IScale2':2}.get(a,1)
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
    for b in range(1):
        seed=s+1000*b
        idx,e,sig,o=replay(seed,'A0')
        if n!=5000:idx=torch.randint(n,(64000,),generator=gen(seed+20000))
        if d!=64:e=torch.randn(len(idx),d,generator=gen(seed+4000000))
        X=data['train'][idx[o]].view(1000,64,d)
        E=e[o].view_as(X)
        S=sig[o].view(1000,64)
        for j in range(500):
            k=1000*b+j+1
            losses.append(update(m,opt,(X[j],S[j],E[j]),False))
            if k%10==0:obs.append((k,fn(m)))
    v=pd.DataFrame(obs,columns=['step','loss']).set_index('step')
    orig=pd.read_csv(root.parents[1]/f'siyi_loss_timing/data100/{a}_{s}.csv').set_index('step').loss_val.loc[:500]
    assert len(orig)==6 and len(v)==51
    np.testing.assert_allclose(v.loss.loc[orig.index],orig,rtol=1e-6,atol=1e-7)
    v.to_csv(root/f'{a}_{s}.csv')
    print(a,s,abs(v.loss.loc[orig.index]-orig).max(),flush=True)
if __name__=='__main__':
    for a in sys.argv[2:]:run(a,int(sys.argv[1]))
