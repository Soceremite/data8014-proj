import json,pandas as pd
data=json.load(open('build/unsmoothed.json'))
for d in data[:2]:
 for s in d['series'][:3]:
  s['values']=pd.Series(s['values']).rolling(5,center=True,min_periods=1).mean().tolist()
 d['source']+=' Solid curves show 5-point centered means of seed medians with truncated endpoint windows.'
json.dump(data,open('build/meta.json','w'))
s=open('legend.mjs').read().replace('max:1.6,majorUnit:.4','max:j?1:1.5,majorUnit:j?.2:.5').replace("k>=3?2.1:1.7","k>=3?1.8:2.4").replace("'Training steps',55,y+215","'Training steps (5-point moving average)',55,y+215").replace('Each point is the median across three fresh runs','Solid curves show a centered five-point moving average, truncated at the endpoints. Use the raw observations for timing. Each underlying point is the median across three fresh runs')
open('trend.mjs','w').write(s)
