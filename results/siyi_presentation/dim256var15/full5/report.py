from pathlib import Path
import pandas as pd,numpy as np,json
from scripts.siyi_loss import check
folder=Path('full5')
old=pd.read_csv('times.csv')
rows=[]
for r in old.itertuples():
    name=f'{r.arm}_{r.seed}.csv'
    f=folder/name
    if not f.exists():continue
    x=pd.read_csv(f).set_index('step').loss
    assert x.index.tolist()==list(range(0,r.end+1,5))
    dense=pd.read_csv(name)
    np.testing.assert_allclose(x.loc[:500],dense.loss,rtol=1e-6,atol=1e-7)
    t=pd.read_csv(Path('../../siyi_loss_timing/data100')/name)
    tr=t[['step','loss_train']].dropna().rename(columns={'loss_train':'loss'})
    q=check(tr,x.reset_index())
    ref=x.loc[x.index>r.end*.8].mean()
    smooth=x.rolling(200).mean()
    good=smooth[::-1].cummax()[::-1].loc[:r.end-2000]<=1.01*ref
    hit=good[good].index.min()
    rows.append(dict(arm=r.arm,seed=r.seed,end=r.end,status=q['status'],score=q['score'],ref=ref,step=hit,previous=r.t1))
z=pd.DataFrame(rows)
if len(z):
    print(z.to_string(index=False))
    z.to_csv(folder/'times.csv',index=False)
if len(z)!=18:raise SystemExit(1)
assert z.status.eq('converged').all() and z.step.notna().all()
d=json.load(open('data.json'))
d['times']=z.groupby('arm').step.median().astype(int).to_dict()
print(d['times'])
json.dump(d,open(folder/'data.json','w'))
