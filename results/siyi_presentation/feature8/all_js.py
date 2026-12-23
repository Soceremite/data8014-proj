s=open('schedule.mjs').read()
a=s.index('for(let i=2;i<3;i++){')
b=s.index('const candidatePath',a)
chart=next(x for x in s.splitlines() if 'pos(448,y+60' in x).replace('pos(448,','pos(844,').replace('tickLabelInterval:40','tickLabelInterval:120').replace('k===3','k===2').replace('k>=3','k>=2')
s=s[:a]+"""for(let j=0;j<2;j++){
 const y=169+245*j,d=docs[j+4],ts={typeface:font,fontSize:'10pt',color:muted}
 const title=j?'Wider branch for low variance':'Wider branch for high variance'
 if(j)add(8,'Wide low',title,847,y,382,31,15,ink,true)
 else set(v[7],title,847,y,382,31,15,ink,true)
 const widths=j?[8,128]:[128,8]
 for(let k=0;k<3;k++)add(8,'Branch legend '+j+' '+k,k===2?'┄┄ 1.0':(k?'Low':'High')+' (width '+widths[k]+')',847+[0,150,300][k],y+31,k===2?78:150,26,11,k===2?gray:colors[k],true,'center')
"""+chart+"""
 applyPresentationChartFont(c,{fontFamily:font})
 if(j)add(8,'Training steps','Training steps (5-point moving average)',847,y+215,378,23,11,muted,false,'center')
 else set(v[8],'Training steps (5-point moving average)',847,y+215,378,23,11,muted,false,'center')
}
s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[
'All six plots show generated variance divided by true variance. A ratio above one indicates overshoot. Each curve shows the median over three independent training seeds followed by a centered five-point mean. Windows shrink symmetrically at the boundaries. Sampling uses Heun with 30 steps and 2048 draws every ten training steps.',
'The flat spectrum has no unique ordering. We use the same three direction indices in both plots. The exponential schedule is fixed. The lower plot covers 4000 steps, twice the upper range.',
'The middle column holds the steep spectrum and MLP fixed. We vary the training noise schedule over σ from 0.01 to 80. Average the ratios over the four largest or 32 smallest eigenvalues per seed. A mean of one can hide errors within a group.',
'The right column uses a separate controlled Fourier experiment with 28 directions per band. The low-frequency band has variance 1.8 and the high-frequency band 0.2. Each branch predicts a scalar gain from log noise with one SiLU hidden layer and a sigmoid readout. A fixed 32-unit branch handles the remaining modes. Swapping the 128-unit and 8-unit branches preserves total parameter count and initial gains. All branches train together with direct x₀ MSE and exponential noise.',
'Using raw per-seed ratios within 20% of one at all remaining observations through 10000 steps, the median high and low times are 720 and 4390 with the wide high-variance branch, then 2370 and 1390 after swapping widths. All three pairs reverse at this tolerance. This result concerns early recovery under engineered routing. A 10% tolerance does not give a consistent reversal. The data tie frequency to variance, so these experiments do not establish a general CNN effect.'
],sources:docs.map(d=>d.source).concat(['scripts/siyi_recovery.py and scripts/siyi_fourier.py. See feature8/fullbranch.py and branch_recovery.csv.'])})
"""+s[b:]
s=s.replace('Higher-variance features tend to recover earlier','Branch width can reverse which variance group recovers first')
s=s.replace('All models predict x₀ directly. The left plots use exponential noise. The center plots vary the training noise schedule at α = 1.5. A variance ratio of 1 means generated variance matches true variance.', 'All models predict x₀ directly. A ratio of 1 means generated variance matches true variance. The center plots vary the noise schedule at α = 1.5. The right plots swap branch widths for two Fourier bands (λ = 1.8 and 0.2).')
open('all.mjs','w').write(s)
