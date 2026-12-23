from pathlib import Path
import csv,statistics as st,json
p=Path.home()/'data8014-proj/results/siyi_recovery'
loss=list(csv.DictReader(open(p/'losses.csv')))
by=list(csv.DictReader(open(p/'by_seed.csv')))
out={}
for key,tests in [('dimensions',[('A0','Gaussian'),('AN','Non-Gaussian')]),('recipe',[('A0','Direct x₀'),('Eps','Noise ε'),('A0E','EDM')]),('capacity',[('A0','0.38M'),('Wide','1.42M'),('NoNorm','No LayerNorm')])]:
 series=[]
 for a,n in tests:
  vals=[]
  for seed in range(401,404):
   v=[float(r['loss']) for r in loss if r['kind']=='validation' and r['arm']==a and int(r['seed'])==seed]
   assert len(v)==11
   vals.append([(b/st.mean(v[-3:])-1)*100 for b in v[1:]])
  series.append(dict(name=n,values=[st.median(u) for u in zip(*vals)]))
 out[key]=dict(cats=[f'{j}k' for j in range(1,11)],series=series,source='results/siyi_recovery/losses.csv, validation loss relative to the 8k–10k average (%), median of seeds 401–403. Arms '+str(tests))
for arm in 'AN D32 I D128 A0 S Half Scale2 Low High Cosine Eps V A0E Wide NoNorm ISkip Skip SSkip AH AL'.split():
 rows=[r for r in by if r['arm']==arm and 401<=int(r['seed'])<=403]
 assert len(rows)==3 and all(r['eligible']=='True' for r in rows)
 print(arm,st.median(float(r['t1'] or 'inf') for r in rows))
json.dump(out,open('lossdata.json','w'))
base=p.parent/'siyi_axis'
times=[]
raw=list(csv.DictReader(open(base/'summary.csv')))
for name in ['axis','rotated','linear_axis','linear_rotated']:
 s=[r for r in raw if r['arm']==name]
 assert len(s)==3 and all(r['status']=='converged' for r in s)
 curves=[]
 for r in s:
  v=[z for z in csv.DictReader(open(base/(name+'_'+r['seed']+'_'+r['budget'])/'curves.csv')) if int(z['step'])<=10000]
  curves.append({int(z['step']):z for z in v})
  for t in [.05,.1,.2]:
   times.append([name,r['seed'],t]+[next((int(z['step']) for i,z in enumerate(v[:-2]) if all(float(y[g])<=t for y in v[i:])),None) for g in ['head','tail']])
 nodes=[200,400,600,800,1000,1200,1400,1600]
 out[name]=dict(cats=[str(i) for i in nodes],series=[dict(name=n,values=[st.median(float(v[i][g]) for v in curves) for i in nodes]) for n,g in [('High variance','head'),('Low variance','tail')]],source='results/siyi_axis/'+name+' seeds 401–403, median relative posterior MSE, ten noise bins. Times computed through 10,000 steps.')
with open('axis_timing.csv','w') as f:
 w=csv.writer(f);w.writerow(['network_basis','seed','threshold','high_variance','low_variance']);w.writerows(times)
d=json.load(open('data.json'))
for k in ['s4','s11','s10']:out[k]=d[k]
out['s11']['series']=out['s11']['series'][:3]
out['mlp']=dict(cats=['Low','Equal','High'],series=[dict(name='Low frequency',values=[100,150,2000]),dict(name='High frequency',values=[2000,150,100])],source='docs/SIYI_FOURIER_RESULTS.md; MLP, seeds 611–613')
out['cnn']=json.load(open('extra.json'))['cnn'];out['cnn']['cats']=['Low','Equal','High']
json.dump(out,open('featuredata.json','w'))
for k in ['dimensions','axis','linear_axis','s11']:print(k,[[round(u,3) for u in v['values']] for v in out[k]['series']])
