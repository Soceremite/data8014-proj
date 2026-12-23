import sys,torch,numpy as np,pandas as pd
from pathlib import Path
from scripts.siyi_loss import aggregate,check
from scripts.siyi_scale import gen,replay,load_data,set_seed,M3TrainableMLP
from scripts.siyi_recovery import schedule,objective,decode
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parent
def run(job):
    a,s=job
    torch.set_num_threads(1)
    set_seed(s)
    data,_=load_data(dict(dist_seed=s,dim=64,n_train=5000,alpha=0),s)
    m=M3TrainableMLP(dim=64,width=128 if a=='Narrow' else 256)
    if a=='NoNorm':
        m.backbone.out_norm=torch.nn.Identity()
        for block in m.backbone.blocks:block.norm=torch.nn.Identity()
    opt=torch.optim.Adam(m.parameters(),lr=.001)
    assert not opt.state
    x=data['val_cal'][:1024].repeat(10,1)
    e=torch.randn(1024,64,generator=gen(s+3800000)).repeat(10,1)
    sig=(.01*8000**((torch.arange(10)+.5)/10)).repeat_interleave(1024)
    y=x+sig[:,None]*e
    def calc(xx,ee,ss,yy):
        if a=='EDM':
            pred=m(yy,ss)
            return ((pred-xx).square().mean(1)*(1+ss.reciprocal().square())).mean(),pred
        f=m.forward_F(yy,ss)
        return objective(a,xx,ee,ss,f,yy),decode(a,yy,ss,f)
    @torch.no_grad()
    def val(k):
        native,pred=calc(x,e,sig,y)
        return k,(pred-x).square().mean(1).mean().item(),native.item()
    obs=[val(0)]
    losses=[]
    for b in range(60):
        idx,eps,z,o=replay(s+1000*b,'A0')
        X=data['train'][idx[o]].view(1000,64,64)
        E=eps[o].view_as(X)
        S=schedule(a,z[o]).view(1000,64)
        for j in range(1000):
            k=b*1000+j+1
            opt.zero_grad(set_to_none=True)
            loss,_=calc(X[j],E[j],S[j],X[j]+S[j,:,None]*E[j])
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if k%5==0:obs.append(val(k))
        if k%5000==0 or k==1000:
            v=pd.DataFrame(obs,columns=['step','loss','native'])
            t=aggregate(losses)
            q=check(t,v)
            native=check(t,v[['step','native']].rename(columns={'native':'loss'}))
            v.to_csv(root/f'{a}_{s}.csv',index=False)
            t.to_csv(root/f'{a}_{s}_train.csv',index=False)
            print(a,s,k,q['status'],round(q['score'],5),native['status'],flush=True)
            if k>=20000 and k%10000==0 and (q['status'] in ['converged','overfit_risk'] or (a=='Eps' and native['status']=='converged')):break
if __name__=='__main__':
    jobs=[(a,s) for a in sys.argv[2:] for s in (401,402,403)]
    with ProcessPoolExecutor(int(sys.argv[1])) as p:list(p.map(run,jobs))
