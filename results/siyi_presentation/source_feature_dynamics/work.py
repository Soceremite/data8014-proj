import openpyxl.cell._writer as cw
safe=cw.safe_string
cw.safe_string=lambda x: str(x) if isinstance(x,float) else safe(x)
import io,json,re,zipfile,os
from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
meta=json.load(open('meta.json'))
with zipfile.ZipFile('expanded.pptx') as z,zipfile.ZipFile('updated.pptx','w',zipfile.ZIP_DEFLATED) as t:
 for k in z.namelist():
  raw=z.read(k)
  if k.endswith('.xlsx'):
   wb=load_workbook(io.BytesIO(raw));ws=wb.active
   rows=list(ws.values)
   if str(rows[-1][0]).startswith('Source:'):
    if 'SIYI_FOURIER' in rows[-1][0]:ws['A1']='Band power'
   else:
    candidates=[d for d in meta if len(d['cats'])==len(rows)-1 and len(d["series"])*2==len(rows[0]) and all(abs(float(rows[i+1][2*j+1])-x)<1e-7 for j,s in enumerate(d['series']) for i,x in enumerate(s['values']))]
    assert len(candidates)==1,(k,rows[:2])
    v=candidates[0];ws['A1']=v['label'];ws.cell(ws.max_row+2,1,'Source: '+v['source'])
   for row in ws:
    for c in row:
     if c.value is None:continue
     c.font=Font(name='Helvetica Neue',size=11,b=c.row==1)
     ws.column_dimensions[get_column_letter(c.column)].width=35
   out=io.BytesIO();wb.save(out);raw=out.getvalue()
  t.writestr(k,raw)
os.replace('updated.pptx','expanded.pptx')
