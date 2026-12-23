from pathlib import Path
import pandas as pd
import json
R=Path('/Users/siyi/data8014-proj/results')
out={}
def read(f):return pd.read_csv(R/f'siyi_{f}.csv')
def label(x):return f'{x/1000:g}k' if x>=1000 else str(int(x))
def put(key,df,x,series,source,cats=None):
 assert not df[x].duplicated().any()
 cats=cats or [label(v) for v in df[x]]
 out[key]=dict(cats=cats,series=[dict(name=n,values=df[c].tolist()) for n,c in series],source=source)
def med(df,cols,x='step'):return df.groupby(x)[cols].median().reset_index()
d=read('scale/summary/curves').query('arm=="A0" and seed<=403 and step in [50,100,300,1000,3300,10000]')
put('s4',med(d,['norm_head','norm_tail']),'step',[('High variance','norm_head'),('Low variance','norm_tail')],'siyi_scale/summary/curves.csv; A0 seeds401–403; normalized posterior risk, original grid')
d=read('synthesis/snr/scale')
for key,cols in [('s7a',['Half','A0','Scale2']),('s7b',['HalfMatch','A0','Match2'])]:
 put(key,d,'step',list(zip(['0.5×','1×','2×'],cols)),'siyi_synthesis/snr/scale.csv; medians, normalized MSE')
d=read('fourier/error').query('arch=="mlp" and policy=="exp" and step in [50,100,150,300,1000,2000,4000,10000]')
for key,case in [('s9a','natural'),('s9b','flat'),('s9c','reverse')]:
 z=d[d.case==case].groupby(['step','band']).error.median().unstack().reset_index()
 put(key,z,'step',[('Low frequency','low'),('High frequency','high')],'siyi_fourier/error.csv; MLP '+case+' exp, seeds611–613; normalized posterior risk')
d=read('synthesis/snr/mass').query('step==10000 and arm in ["A0","Cosine","Linear"]')
z=d.groupby(['bin','arm']).mass.median().unstack().reset_index()
z[['A0','Cosine','Linear']]*=100
put('s10',z,'bin',[('Exponential','A0'),('Cosine','Cosine'),('Linear','Linear')],'siyi_synthesis/snr/mass.csv; median mass, percent, bins ascending sigma',cats=[str(i) for i in range(1,11)])
d=read('features/directions').query('step in [100,400,800,1000,2000,4000,6000,10000]')
z=d.groupby(['arm','seed','step'])['tail'].mean().groupby(['arm','step']).median().unstack('arm').reset_index()
put('s11',z,'step',[(a,b) for a,b in [('Exponential','A0'),('Cosine','Cosine'),('Linear','Linear'),('High noise','High'),('Low noise','Low'),('Log-normal','LogNormal')]],'siyi_features/directions.csv; PC33–64, ten bins per seed mean then seed median')
d=read('synthesis/snr/bands').query('arm=="A0" and snr==1')
put('s13',med(d,['first','last']),'step',[('High variance','first'),('Low variance','last')],'siyi_synthesis/snr/bands.csv; standard spectrum, eval SNR1')
d=read('synthesis/aligned').query('arm in ["AH","AL"] and step in [400,800,1000,2000,4000,10000]')
z=d.groupby(['step','arm'])['tail'].median().unstack().reset_index()
put('s15',z,'step',[('High noise first','AH'),('Low noise first','AL')],'siyi_synthesis/aligned.csv; weak direction relative risk')
d=read('synthesis/snr/probe')
z=d.pivot(index='bin',columns='arm',values='extra').reset_index()
put('s17',z,'bin',[('20% class variance','G1'),('50% class variance','G0'),('80% class variance','G2')],'siyi_synthesis/snr/probe.csv; mean across seeds, accuracy gain pp; 10k block2',cats=[str(i) for i in range(1,11)])
d=read('joint/paired').query('arm in ["W128","W256","W384"] and step in [500,1000,2000,3000,4500,7000,10000,16000,30000]')
z=d.groupby(['step','arm']).pct.median().unstack().reset_index()
put('s19',z,'step',[(f'Width {i}',f'W{i}') for i in [128,256,384]],'siyi_joint/paired.csv; strong nearest-neighbor hits %, medians')
d=read('joint/independent').query('arm in ["W256","LargeN"] and bin==6 and step in [2000,30000]')
z=d.pivot(index=['arm','seed'],columns='step',values=['block2','last'])
changes={}
for a,n in [('W256','N = 256'),('LargeN','N = 5,000')]:
 changes[n]=[(z.loc[a][(c,30000)]-z.loc[a][(c,2000)]).median()*100 for c in ['block2','last']]
out['s20']=dict(cats=['Block 2','Final representation'],series=[dict(name=k,values=v) for k,v in changes.items()],source='siyi_joint/independent.csv; bin6, per-seed paired change in accuracy 2k–30k ×100 then median')
assert all(len(t['cats'])==len(s['values']) for t in out.values() for s in t['series'])
Path('/tmp/siyideck/build/data.json').write_text(json.dumps(out,indent=2,allow_nan=False))
print({k:len(v['cats']) for k,v in out.items()})
print(out['s20'])
