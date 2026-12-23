s=open('pair.mjs').read().replace('pos(52,y+32,382,184)','pos(52,y+60,382,156)').replace('hasLegend:true','hasLegend:false',1)
i=s.index(" const c=s.charts.add('line'")
s=s[:i]+""" const key=(label,offset,w,color)=>add(8,'Variance legend '+j+' '+offset,label,55+offset,y+31,w,26,11,color,true,'center')
 if(j){
  for(let k=0;k<3;k++)key('λ = '+d.series[k+3].values[0].toFixed(3),k*94,94,colors[k])
  key('┄┄ True',282,96,gray)
 }else{
  for(let k=0;k<3;k++)key('━━',59+k*29,29,colors[k])
  key('λ = 1.000',150,83,ink)
  key('┄┄ True',242,87,gray)
 }
"""+s[i:]
open('legend.mjs','w').write(s)
