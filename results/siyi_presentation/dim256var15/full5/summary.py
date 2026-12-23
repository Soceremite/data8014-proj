from pathlib import Path
import pandas as pd,numpy as np,json,sys
from scripts.siyi_loss import check
root=Path('full5')
data=['I','D256','A0','IVar15','IAN','IN20']
recipe=['I','Eps','V','EDM','Cosine','Linear']
arch=['I','Wide','Narrow']
stats=[];curves={};times={}
for a in dict.fromkeys(data+recipe+arch):
    curves_a=[];hits=[]
    for s in (401,402,403):
        file=f'{a}_{s}.csv';p=root/file
        if not p.exists():
            if a in data:curves_a.append(pd.read_csv(file).set_index('step').loss)
            continue
        v=pd.read_csv(p).set_index('step')
        x=v['native' if a not in data else 'loss'];end=x.index[-1]
        assert x.index.tolist()==list(range(0,end+1,5))
        ref=x.loc[x.index>end*.8].mean()
        curves_a.append(x.loc[:1000] if a in data+arch else (x.loc[:1000]/ref-1)*100)
        if a in data:
            np.testing.assert_allclose(x.loc[:500],pd.read_csv(file).loss,rtol=1e-6,atol=1e-7)
            t=pd.read_csv(Path('../../siyi_loss_timing/data100')/file)
            tr=t[['step','loss_train']].dropna().rename(columns={'loss_train':'loss'})
        else:tr=pd.read_csv(root/f'{a}_{s}_train.csv')
        q=check(tr,x.rename('loss').reset_index())
        ref=x.loc[x.index>end*.8].mean()
        smooth=x.rolling(200).mean()
        good=smooth[::-1].cummax()[::-1].loc[:end-2000]<=1.01*ref
        hit=good[good].index.min()
        if q['status']=='converged' and end>=20000 and pd.notna(hit):hits.append(int(hit))
        stats.append(dict(arm=a,seed=s,end=end,status=q['status'],score=q['score'],ref=ref,step=hits[-1] if len(hits) and q['status']=='converged' and end>=20000 and pd.notna(hit) else None))
    if len(curves_a)==3:
        curves[a]=pd.concat(curves_a,axis=1).median(axis=1)
        if a=='I':
            reference=[row['ref'] for row in stats if row['arm']=='I']
            if len(reference)==3:
                curves['I_pct']=pd.concat([(x/r-1)*100 for x,r in zip(curves_a,reference)],axis=1).median(axis=1)
    times[a]=int(np.median(hits)) if len(hits)==3 else None
z=pd.DataFrame(stats)
z.to_csv(root/'timings.csv',index=False)
print(z.groupby('arm').agg({'end':'min','score':'max','step':['count','median']}))
d=pd.DataFrame(curves)
d.to_csv(root/'curves.csv')
print(d.loc[[0,500]].round(3))
if 'final' in sys.argv:
    assert len(z)==39 and z.end.min()>=20000 and d.shape==(201,14)
json.dump(dict(cats=[str(t) for t in d.index],curves={k:d[k].round(7).tolist() for k in d},times=times),open(root/'page.json','w'))
