from pathlib import Path
import csv,statistics as st,json
p=Path.home()/'data8014-proj/results/siyi_recovery'
loss=list(csv.DictReader(open(p/'losses.csv')))
by=list(csv.DictReader(open(p/'by_seed.csv')))
out={}
for key,tests in [('dimensions',[('D32','32D'),('I','64D'),('D128','128D')]),('recipe',[('A0','Direct x₀'),('Eps','Noise ε'),('A0E','EDM')]),('capacity',[('A0','0.38M'),('Wide','1.42M'),('NoNorm','No LayerNorm')])]:
 series=[]
 for a,n in tests:
  vals=[]
  for seed in range(401,404):
   v=[float(r['loss']) for r in loss if r['kind']=='validation' and r['arm']==a and int(r['seed'])==seed]
   assert len(v)==11
   vals.append([(b/st.mean(v[-3:])-1)*100 for b in v[1:]])
  series.append(dict(name=n,values=[st.median(u) for u in zip(*vals)]))
 out[key]=dict(cats=[f'{j}k' for j in range(1,11)],series=series,source='results/siyi_recovery/losses.csv, validation loss relative to the 8k–10k average (%), median of seeds 401–403. Arms '+str(tests))
for arm in 'D32 I D128 A0 S Half Scale2 Low High Cosine Eps V A0E Wide NoNorm ISkip Skip SSkip AH AL'.split():
 rows=[r for r in by if r['arm']==arm and 401<=int(r['seed'])<=403]
 assert len(rows)==3 and all(r['eligible']=='True' for r in rows)
 print(arm,st.median(float(r['t1'] or 'inf') for r in rows))
json.dump(out,open('lossdata.json','w'))
