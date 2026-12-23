import zipfile as z
with z.ZipFile('build/expanded.pptx') as f:
 for ty,c in [('un',z.ZIP_STORED),('re',z.ZIP_DEFLATED)]:
  with z.ZipFile('out/'+ty+'.pptx','w',c) as t:
   for n in sorted(f.namelist()): t.writestr(n,f.read(n))
