import pandas as pd
from pathlib import Path
root=Path(__file__).resolve().parent
df={}
for a in ['I','NoNorm']:
 d=pd.concat([pd.read_csv(root/f'{a}_{s}.csv').set_index('step').loss.rename(s) for s in (401,402,403)],axis=1)
 df[a]=d
 print(a,d.loc[[100,500,1000,2000,5000,10000,20000]].median(axis=1))
 for t in [.51,.50]:
  above=d.rolling(200).mean().iloc[::-1].cummax().iloc[::-1]<=t
  print(t,[above[s][above[s]].index.min() for s in d])
d=df['I']-df['NoNorm']
print('sustained crossover',[(g[g<=0]).index.min() for _,g in d.rolling(200).mean().iloc[::-1].cummax().iloc[::-1].items()])
pd.concat(df,axis=1).to_csv(root/'layernorm.csv')
