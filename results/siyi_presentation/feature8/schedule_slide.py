s=open('ratio.mjs').read()
s=s.replace('At fixed noise σ, higher variance λᵢ increases the signal-to-noise ratio. The left plots show generated variance divided by true variance. All models predict x₀ directly with an exponential noise schedule.', 'All models predict x₀ directly. The left plots use exponential noise. The center plots vary the training noise schedule at α = 1.5. A variance ratio of 1 means generated variance matches true variance.').replace('Higher-variance features usually reach the error target first','Higher-variance features tend to recover earlier')
s=s.replace('tickLabelInterval:40','tickLabelInterval:j?80:40').replace('max:1.5,majorUnit:.5','max:1.6,majorUnit:.4')
a=s.index('for(let i=1;i<3;i++){')
chart=next(x for x in s.splitlines() if 'pos(52,y+60' in x).replace('pos(52,','pos(448,').replace('j?80:40','40').replace('max:1.6','max:1.6')
s=s[:a]+"""for(let j=0;j<2;j++){
 const y=169+245*j,d=docs[j+2],ts={typeface:font,fontSize:'10pt',color:muted}
 const title=j?'Low variance (bottom 32 directions)':'High variance (top 4 directions)'
 if(j)add(8,'Lower variance directions',title,451,y,388,31,14.5,ink,true)
 else set(v[5],title,451,y,388,31,14.5,ink,true)
 const offsets=[0,122,203,286],widths=[122,81,83,92]
 for(let k=0;k<4;k++)add(8,'Schedule legend '+j+' '+k,k===3?'┄┄ 1.0':d.series[k].name,451+offsets[k],y+31,widths[k],26,11,k===3?gray:colors[k],true,'center')
"""+chart+"""
 applyPresentationChartFont(c,{fontFamily:font})
 if(j)add(8,'Training steps','Training steps (5-point moving average)',451,y+215,378,23,11,muted,false,'center')
 else set(v[6],'Training steps (5-point moving average)',451,y+215,378,23,11,muted,false,'center')
}
"""+s[a:].replace('for(let i=1;i<3;i++){','for(let i=2;i<3;i++){').replace('d=docs[i+1]','d=docs[4]')
a=s.index("'For the Fourier experiment")
b=s.index("'In a separate width",a)
s=s[:a]+"""'The flat spectrum plot runs to 2000 steps and the steep spectrum plot to 4000. Compare steps using the tick labels.','In the center, we vary only the training noise schedule over σ from 0.01 to 80. We use the same exponential, linear and half-cosine mappings as in the schedule experiments. Hold the sampler fixed. Average the generated-to-true variance ratio over the top four or bottom 32 directions within each seed, then take the median of three seeds. The group mean can hide deviations in individual directions.',"""+s[b:]
s=s.replace('results/siyi_features/times.csv, norm_ threshold 0.10. docs/SIYI_FEATURE_RESULTS.md','scripts/siyi_recovery.py, schedule(). results/siyi_presentation/feature8/schedule_data.py')
open('schedule.mjs','w').write(s)
