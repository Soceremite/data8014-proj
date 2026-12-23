from pathlib import Path
p=Path('measure.py')
s=p.read_text()
s=s[:s.index('def branch_stats')]+s[s.index('def build'):];s=s.replace(' times=branch_stats()','')
a=s.index(' for j in range(2):')
s=s[:a]+""" models=[vals[:,:201],read('plain',201)[0],read('cnn',201)[0]]
 for tag,ix in [('high',slice(0,4)),('low',slice(32,64))]:
  add('architecture_'+tag,np.stack([x[:,:,ix].mean(2) for x in models],axis=2),['ResMLP','MLP','CNN'],tag+' variance directions')
 json.dump(docs,open('build/meta.json','w'))
if __name__=='__main__':build()
"""
p.write_text(s)
p=Path('checks.py')
s=p.read_text().replace("([611,612,613] if arm.startswith('fullband') else [401,402,403])","[401,402,403]").replace('  if True:\n','').replace('   d=json','  d=json').replace('   ref=json','  ref=json').replace('   if arm!=','  if arm!=')
p.write_text(s)
