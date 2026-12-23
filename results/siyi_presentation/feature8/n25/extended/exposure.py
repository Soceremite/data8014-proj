from pathlib import Path
p=Path('deck.mjs')
s=p.read_text()
a=s.index('for(let j=0;j<2;j++){',s.index('for(let j=0;j<2;j++){')+1)
b=s.index(' const d=docs[4]',a)
c=s[a:b].replace('for(let j=0;j<2;j++){','{ const j=0').replace('docs[j+2]','docs[3]').replace('High variance by schedule','Low variance by schedule')
s=s[:a]+c+"""
 add(8,'Exposure heading','How often is the signal visible?',451,414,387,31,14,ink,true)
 const info=add(8,'Noise exposure','Each schedule samples noise levels at different rates. The exponential schedule draws low noise more often, so weak features more often rise above the noise.',451,448,378,94,12,gray)
 info.text.style={...style(12,gray),wrap:'square'}
 add(8,'Exposure definition','Mean share of training draws with SNR ≥ 1',451,539,380,26,11,ink,true)
 const tbl=s.tables.add({rows:2,columns:3,left:451,top:569,width:378,height:81,columnWidths:[136,122,120],values:[['Exponential','Linear','Cosine'],['37.36%','0.35%','3.76%']]})
 tbl.borders.assign(line('#D3DFEF',1))
 for(let i=0;i<2;i++){tbl.rows[i].height=i?50:31;for(let j=0;j<3;j++){const cell=tbl.getCell(i,j);cell.fill=i?pale:teal;cell.margins={left:2,right:2,top:1,bottom:1};cell.text.style=style(i?15:11,i?ink:white,true,'center')}}
"""+s[b:]
s=s.replace('All five plots','All four plots').replace('Average the ratios over the four largest or 32 smallest eigenvalues per seed.', 'The chart averages the ratios over the 32 smallest eigenvalues per seed. For each of these directions, compute the probability that the sampled noise standard deviation is at most the square root of its eigenvalue, then average those probabilities. The percentages are theoretical expectations under uniform timestep sampling. SNR of one is a reference threshold, not a cutoff for learning.').replace('sources:docs.map','sources:docs.filter((_,i)=>i!==2).map').replace('train_long.py, analyze.py','train_long.py, summary.py, scripts/siyi_recovery.py, analyze.py')
p.write_text(s)
