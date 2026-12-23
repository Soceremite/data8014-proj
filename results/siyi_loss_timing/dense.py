"""Reproduce certified training prefixes from step zero, evaluating every 200 updates."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from scripts.siyi_loss import validation,aggregate
from scripts.siyi_scale import setup,replay,update

def run(arm,seed):
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parent
    audit=pd.read_csv(root.parent/'siyi_strict/audit.csv')
    r=audit.query('arm==@arm and seed==@seed').iloc[0]
    data,_,model=setup(r)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    assert not opt.state
    fn=validation(data,seed,r.target=='edm')
    out=[(0,fn(model))]
    losses=[]
    for b in range(10):
        idx,eps,sig,order=replay(seed+b*1000,arm if b==0 else 'A0')
        X=data['train'][idx[order]].view(1000,64,64)
        E=eps[order].view(1000,64,64)
        S=sig[order].view(1000,64)
        for j in range(1000):
            k=b*1000+j+1
            losses.append(update(model,opt,(X[j],S[j],E[j]),r.target=='edm'))
            if k%200==0:out.append((k,fn(model)))
    z=pd.DataFrame(out,columns=['step','loss'])
    ref=root.parent/f'siyi_loss/original/{arm}_{seed}'
    for d,f in [(z,'validation'),(aggregate(losses),'train')]:
        paired=d.merge(pd.read_csv(ref/(f+'.csv')),on='step')
        np.testing.assert_allclose(paired.loss_x,paired.loss_y,rtol=1e-6,atol=1e-7)
        print(arm,seed,f,len(paired),abs(paired.loss_x-paired.loss_y).max(),flush=True)
    z.to_csv(root/f'{arm}_{seed}.csv',index=False)
if __name__=='__main__':
    for arm in sys.argv[2:]:run(arm,int(sys.argv[1]))
