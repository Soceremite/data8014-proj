from pathlib import Path
import json
d=json.load(open('build/meta.json'))
n=len(d[2]['cats'])-1
s=Path('../slides.mjs').read_text()
s=s.replace("How do data, noise schedules and architecture affect variance recovery?","How do data, noise schedules and network design affect variance recovery?").replace("The center and right plots compare the top 4 and bottom 32 directions at α = 1.5.","For α = 1.5, we compare the 4 highest-variance directions with the 32 lowest.")
start=s.index('for(let j=0;j<2;j++){',s.index('for(let j=0;j<2;j++){')+1)
end=s.index('for(let j=0;j<2;j++){',start+1)
mid=s[start:end].replace('tickLabelInterval:40',f'tickLabelInterval:{n//5}').replace("categories:d.cats,","categories:d.cats.map(t=>t==='0'?'0':(Number(t)/1000)+'k'),").replace('Training steps (5-point moving average)','Training steps (5-point moving average)').replace('Schedule, high variance','High variance by schedule').replace('Schedule, low variance','Low variance by schedule')
mx=max(max(x['values']) for doc in d[2:4] for x in doc['series'])
limit=next(l for l in [1.6,2,2.5,3,4,5] if l>=mx)
mid=mid.replace('max:j?1.6:1.6,majorUnit:j?0.4:0.4',f'max:{limit},majorUnit:{.4 if limit==1.6 else .5}')
chart=next(x for x in s.splitlines() if 'pos(448,y+60' in x).replace('pos(448,y+60,382,156)','pos(844,229,382,156)').replace('k===3','k===2').replace('k>=3','k>=2').replace('max:j?1.6:1.6,majorUnit:j?0.4:0.4','max:25,majorUnit:5').replace("numberFormatCode:'0.0'","numberFormatCode:'0'")
chart=chart.replace('tickLabelInterval:40','tickLabelInterval:4')
a=s.index('s.speakerNotes.text')
s=s[:start]+mid+"""{
 const d=docs[4],ts={typeface:font,fontSize:'10pt',color:muted}
 set(v[7],'Local CNN with exponential noise',847,169,388,31,14.5,ink,true)
 const keys=['High  0.29×','Low  22.03×','┄┄ 1.0']
 keys.forEach((label,k)=>add(8,'CNN legend '+k,label,847+[0,144,288][k],200,[144,144,90][k],26,11,k===2?gray:colors[k],true,'center'))
"""+chart+"""
 applyPresentationChartFont(c,{fontFamily:font})
 set(v[8],'Training steps (ratios shown at step 200)',847,384,378,23,11,muted,false,'center')
 add(8,'Explanation heading','Why might the CNN miss the target?',847,414,387,31,14,ink,true)
 const body=add(8,'Explanation','The CNN uses the same filters at every position. The rotated data lack this symmetry, which may explain why the CNN assigns similar variance to both groups.',847,448,380,101,12,gray)
 body.text.style={...style(12,gray),wrap:'square'}
 const tab=s.tables.add({rows:3,columns:3,left:847,top:557,width:378,height:93,columnWidths:[164,107,107],values:[['Mean variance','High','Low'],['True data','11.31','0.086'],['CNN at step 200','1.85','1.74']]})
 tab.borders.assign(line('#D3DFEF',1))
 for(let i=0;i<3;i++){tab.rows[i].height=31;for(let j=0;j<3;j++){const c=tab.getCell(i,j);c.fill=i===0?teal:i===1?white:pale;c.margins={left:7,right:7,top:1,bottom:1};c.text.style=style(11,i===0?white:ink,i===0,j?'right':'left')}}
}
"""+s[a:]
s=s.replace('All six plots','All five plots').replace('2048 draws every ten training steps','2048 draws every ten training steps in the outer columns and every 1000 in the center')
a=s.index("'On the right,")
b=s.index('const candidatePath',a)
s=s[:a]+"""'The right column uses only the circular CNN with kernel length nine and 16 channels. Its shared filters commute with cyclic shifts. Starting from isotropic noise, the sampler preserves this symmetry in distribution. The target covariance need not share it.',
'At 200 updates the median ratios are 0.291 and 22.030. The table reports mean raw variances in each group, which differ from the mean of per-direction ratios. At 10000 updates the CNN ratios are 0.155 and 12.206. Averaging the target covariance over all circular shifts gives 0.171 and 12.491, consistent with a structural mismatch. This is a diagnostic and does not uniquely identify a cause.'
],sources:docs.map(d=>d.source).concat(['feature8/n25/extended/train_long.py, analyze.py and cnn_geometry.csv.'])})
"""+s[b:]
s=s.replace("requiredNativeTableOwnerSlides:[5,7,9]","requiredNativeTableOwnerSlides:[5,7,8,9]").replace("'--require-native-table-slide','9'","'--require-native-table-slide','8','--require-native-table-slide','9'")
Path('deck.mjs').write_text(s)
