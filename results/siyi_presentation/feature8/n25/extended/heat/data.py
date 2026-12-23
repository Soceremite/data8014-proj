import json,pandas as pd
from pathlib import Path
d=json.load(open('../cross/build/meta.json'))
p=Path('../../../../../siyi_cross/fixed_mid')
df=pd.read_csv(p/'runs.csv')
g=df.groupby(['sigma','steps']).gain.median().unstack()
assert g.shape==(19,4)
d[1]=dict(cats=[('0.894' if abs(x-.894)<.001 else f'{x:.2g}') for x in g.index],series=[dict(name=str(i)+(' step' if i==1 else ' steps'),values=g[i].tolist()) for i in g],label='Evaluation sigma (log scale)',source='results/siyi_cross/fixed_mid/runs.csv. Median reduction in per-coordinate excess MSE from step 800. Fixed sigma = sqrt(0.01 x 80).')
json.dump(d,open('build/meta.json','w'))
from matplotlib import colormaps,colors
import numpy as np
def heat(v):
 return [[colors.to_hex(colormaps['RdBu'](np.clip(.5+.5*x/.02,0,1))) for x in row] for row in v]
json.dump(heat(g.T.values),open('mid.json','w'))
t=pd.read_csv('../../../../../siyi_cross/dense_order.csv')
p=t.groupby(['arm','step']).Low.median().unstack()
print(p[[400,800,10000]])
print((p.AL if False else p.loc['AL',800]/p.loc['AH',800]))
