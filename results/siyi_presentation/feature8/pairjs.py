s=open('dense.mjs').read()
a=s.index('for(let i=0;i<3;i++){')
b=s.index(' set(v[3+2*i]',a)
s=s[:a]+"""for(let j=0;j<2;j++){
 const y=169+245*j,d=docs[j],ts={typeface:font,fontSize:'10pt',color:muted}
 const title=j?'Steep variance spectrum (α = 1.5)':'Flat variance spectrum (α = 0)'
 if(j)add(8,'Steep spectrum',title,55,y,385,31,15,ink,true)
 else set(v[3],title,55,y,385,31,15,ink,true)
 const c=s.charts.add('line',{position:pos(52,y+32,382,184),categories:d.cats,series:d.series.map(({name,values},k)=>({name,values,fill:colors[k],line:{...line(k===3&&!j?'#243350':colors[k],k>=3?2.1:1.7),style:k>=3?'dashed':'solid'},marker:{symbol:'none'}})),hasLegend:true,legend:{position:'top',textStyle:ts},lineOptions:{smooth:false,grouping:'standard'},chartFill:white,chartLine:line(),xAxis:{textStyle:ts,tickLabelPosition:'low',tickLabelInterval:20,line:line('#A5B8CC',1)},yAxis:{textStyle:ts,min:0,max:1.6,majorUnit:.4,numberFormatCode:'0.0',majorGridlines:line('#D9E3F0',1)}})
 applyPresentationChartFont(c,{fontFamily:font})
 if(j)add(8,'Training steps','Training steps',55,y+215,378,23,11,muted,false,'center')
 else set(v[4],'Training steps',55,y+215,378,23,11,muted,false,'center')
}
for(let i=1;i<3;i++){
 const x=55+396*i,d=docs[i+1],bar=true,ts={typeface:font,fontSize:'10.5pt',color:muted}
"""+s[b:]
s=s.replace('16, 24 and 40','12, 16 and 24').replace('The table separately reports denoising accuracy.','All three target variances equal one in the flat case. The basis in that case is arbitrary.').replace('For the first two experiments','For the Fourier experiment')
open('pair.mjs','w').write(s)
