import json,sys
import numpy as np,pandas as pd
z=[np.load(f'dense{s}.npz') for s in (401,402,403)]
end=int(sys.argv[1])
n=end//10+1
assert all(np.array_equal(a['step'][:n],np.arange(n)*10) and np.array_equal(a['lam'],z[0]['lam']) for a in z)
v=np.median([a['variance'][:n] for a in z],axis=0)
assert np.isfinite(v).all()
df=pd.DataFrame(v,columns=range(1,65),index=np.arange(n)*10)
df.to_csv('variance_every_10.csv',index_label='Training step')
data=json.load(open('build/mse.json'))
series=[dict(name=('True ' if ref else 'PC ')+str(i),values=[z[0]['lam'][i-1]]*n if ref else df[i].tolist()) for ref in [False,True] for i in [16,24,40]]
data[0].update(cats=list(map(str,df.index)),label='Training steps',source='feature8/dense{401,402,403}.npz. Median variance of 2048 generated samples per seed every 10 steps, in fixed true directions. Dashed lines show population variances.',series=series)
json.dump(data,open('build/meta.json','w'))
print(df[[16,24,40]].max(),df[[16,24,40]].iloc[::100])
s=open('timeplot.mjs').read().replace("bar?'bar':'scatter'","bar?'bar':'line'").replace('xValues:d.cats.map(Number),','').replace("scatterOptions:{style:'line'}","lineOptions:{smooth:false,grouping:'standard'}").replace("...(bar?{}:{min:0,max:10000,majorUnit:2000,numberFormatCode:'0',majorGridlines:line()})",f"tickLabelInterval:bar?1:{end//50}").replace("execFileSync(process.env.P,['xy.py'],{cwd:root+'/build',stdio:'inherit'});",'').replace('Generated variance (solid) and true variance (dashed)','Generated variance (solid) vs. true variance (dashed)').replace("['Training steps','Band","['Training steps (measured every 10 steps)','Band").replace('2.7),style','1.5),style').replace('1.9:1.5','2.1:1.5').replace('Each point is the median across three seeds.', 'Each point is the median across three fresh runs using 2048 generated examples per seed every 10 training steps.')
open('dense.mjs','w').write(s)
