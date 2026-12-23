from pathlib import Path
s=Path('../cross/deck.mjs').read_text()
s=s.replace('14–16','14–17').replace('signal scale, frequency and feature learning','signal scale, frequency, features and noise transfer').replace('Transfer after 20 updates','Transfer at fixed noise')
s=s.replace('function mat(m,x,y,w,h){','function mat(m,x,y,w,h,owner=s){').replace('columns=m[0].length,tab=s.tables','columns=m[0].length,tab=owner.tables')
i=s.index("txt(451,201")
j=s.index('function chart',i)
s=s[:i]+"""const palette=['#61778A','#7450C4','#DF6214','#0452B3']
txt(451,201,378,25,'Training σ = 0.894 (log-scale midpoint)',11,ink,true)
docs[1].series.forEach((v,j)=>txt(451+94*j,230,94,24,v.name,11,palette[j],true))
"""+s[j:]
i=s.index('function chart')
j=s.index('chart(0,',i)
s=s[:i]+s[i:j].replace('bar=i===1','bar=false,col=i===1?palette:cs').replace('cs[j]','col[j]').replace('...(!i?', '...(i!==2?').replace('i===2?10:1','i===2?10:i===1?3:1')+s[j:]
s=s.replace("chart(1,397,139,-.02,.02,.01,'MSE reduction','0.00')","chart(1,260,237,-.05,.02,.01,'Excess MSE reduction','0.00')").replace("txt(451,536,378,22,'Evaluation bin after training on bin 2',11,muted)","txt(451,498,378,24,'Evaluation σ (log scale)',11,muted)\ntxt(451,529,378,24,'Positive values indicate lower error.',11,gray)")
s=s.replace('After 800 mixed steps, 20 updates on bin 2 cut low-noise error by 0.0097 but raised high-noise error by 0.0144.','After 20 updates, error fell by 0.0058 at the training noise level but rose by 0.0362 at low noise and 0.0127 at high noise.')
i=s.index("'We copy the step 800")
j=s.index("'Both curricula",i)
s=s[:i]+"""'At step 800 we clone the model and Adam state. The fixed branch uses σ = √(0.01 × 80), while the matched control continues mixed sampling on identical examples and Gaussian noise. Evaluate 19 log-spaced levels with 2,048 validation examples per seed. Curves report median before-minus-after excess MSE. The low and high summaries average the centers of bins 1–3 and 8–10 within each seed. Peak median improvement occurs at σ = 1.402, not exactly the training level. See slide 17 for controls.',"""+s[j:]
s=s.replace("const candidatePath",Path('appendix.txt').read_text()+"\nconst candidatePath").replace('explicitTotalSlideCount:16','explicitTotalSlideCount:17').replace('requiredNativeTableOwnerSlides:[5,7,8,9]','requiredNativeTableOwnerSlides:[5,7,8,9,17]')
s=s.replace("'--require-native-table-slide','9']", "'--require-native-table-slide','9','--require-native-table-slide','17']")
Path('deck.mjs').write_text(s)
s=s[:s.index('const palette=')]+Path('middle.txt').read_text()+s[s.index('function chart'):]
s=s.replace('col=i===1?palette:cs','col=cs')
s='\n'.join(x for x in s.splitlines() if not x.startswith(('chart(1,','txt(451,498','txt(451,529')))
s=s.replace('Transfer at fixed noise','Transfer across noise levels').replace('Forgetting after a switch','Noise sampling order')
s=s.replace('After the switch to high noise at step 400, low-noise error doubled. The gap narrowed when all runs used the same batches after step 800.','With identical draws in a different order, low-noise error was 2.6× higher at step 800 when high noise came last. The gap faded by step 10,000.')
s=s.replace('¹ The right panel shows low-noise excess MSE. All six low-first runs worsened after the switch. The other panels use three seeds.','¹ Low-noise excess MSE across six seeds. We reversed the 85% sampling bias at step 400 and used identical mixed batches after step 800.')
s=s.replace('After 20 updates, error fell by 0.0058 at the training noise level but rose by 0.0362 at low noise and 0.0127 at high noise.','After 20 updates at σ = 0.894, error fell by 0.0058 there but rose by 0.0362 at low noise and 0.0127 at high noise.')
s=s.replace('Curves report median before-minus-after excess MSE.', 'Both center heatmaps show median before-minus-after excess MSE across three seeds. Colors saturate at ±0.02. The upper heatmap varies sigma within each training bin. The lower heatmap fixes it at the log midpoint.').replace('results/siyi_cross/regions.csv and distance.csv','results/siyi_cross/interventions.csv, regions.csv and distance.csv')
Path('deck.mjs').write_text(s)
