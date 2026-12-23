from pathlib import Path
import json
s=Path('../all.mjs').read_text()
a=s.index('set(v[1],');b=s.index('v[2].text.style',a)
s=s[:a]+"""set(v[1],'How do data, noise schedules and architecture affect variance recovery?',54,43,1180,54,23,ink,true)
set(v[2],'All models predict x₀ directly using 25,000 training examples. A ratio of 1 means generated variance matches true variance. The center and right plots compare the top 4 and bottom 32 directions at α = 1.5.',223,98,995,61,13.5,gray)
"""+s[b:]
a=s.index('for(let j=0;j<2;j++){',s.index('for(let j=0;j<2;j++){')+1)
b=s.index('for(let j=0;j<2;j++){',a+1)
c=s.index('s.speakerNotes',b)
middle=s[a:b].replace('Low variance (bottom 32 directions)','Schedule, low variance').replace('High variance (top 4 directions)','Schedule, high variance')
right=middle.replace('Schedule,','Architecture,').replace('j+2','j+4').replace('v[5]','v[7]').replace('v[6]','v[8]').replace('451','847').replace('448','844').replace('Schedule legend','Architecture legend').replace('Lower variance directions','Architecture lower variance')
right=right.replace('const offsets=[0,122,203,286],widths=[122,81,83,92]', 'const offsets=[0,122,214,313],widths=[122,92,99,65]').replace('d.series[k].name,847','d.series[k].name+" "+d.series[k].values.at(-1).toFixed(2),847').replace('26,11,k===3','26,10,k===3').replace('Architecture, low variance','Low variance at 2,000 steps').replace('Architecture, high variance','High variance at 2,000 steps')
s=s[:a]+middle+right+s[c:]
a=s.index("'The right column uses")
b=s.index('const candidatePath',a)
s=s[:a]+"""'On the right, the residual MLP, plain MLP and local CNN receive exactly the same inputs and use exponential noise. The plain MLP removes the four residual additions without changing the initial weights or the 381248 trainable parameters. The local CNN uses 16 channels and a nine-coordinate circular filter with 1297 parameters. Its parameter count and locality both differ from the MLPs.',
'No model receives the population eigenvectors, ranks or variance labels. The projection is used only during evaluation. The right legend gives the unsmoothed ratio at 2000 steps. All three CNN runs passed the loss check at 10000 steps, yet the median low-variance ratio was still 12.21. A transient crossing of one with subsequent overshoot does not establish early recovery. The charts show early updates, not a test of final convergence. The training and validation loss checks are reported separately.'
],sources:docs.map(d=>d.source).concat(['feature8/n25/train.py and measure.py. Raw per-seed traces are stored in feature8/n25.'])})
"""+s[b:]
docs=json.load(open('build/meta.json'))
mx=[max(max(k['values']) for k in d['series']) for d in docs]
def axis(m):
 for lim,unit in [(1.6,.4),(2,.5),(3,1),(4,1),(6,2),(8,2),(10,2),(12,3),(16,4),(20,5),(25,5),(30,10),(50,10)]:
  if m<lim:return lim,unit
 raise Exception(m)
for x,i in [(52,0),(448,2),(844,4)]:
 a=s.index(f'pos({x},y+60');b=s.index('\n',a)
 u,v=axis(mx[i]);w,z=axis(mx[i+1])
 s=s[:a]+s[a:b].replace('max:1.6,majorUnit:.4',f'max:j?{w}:{u},majorUnit:j?{z}:{v}')+s[b:]
Path('slides.mjs').write_text(s)
