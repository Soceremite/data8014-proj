import openpyxl.cell._writer as cw
safe=cw.safe_string
cw.safe_string=lambda x: str(x) if isinstance(x,float) else safe(x)
import io,json,re,zipfile,os
from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
sources=json.load(open('sourceList.json'))
with zipfile.ZipFile('draft.pptx') as z,zipfile.ZipFile('updated.pptx','w',zipfile.ZIP_DEFLATED) as t:
 for k in z.namelist():
  raw=z.read(k)
  if k.endswith('.xlsx'):
   i=int(re.search(r'package(\d*)\.xlsx',k)[1] or 1)
   wb=load_workbook(io.BytesIO(raw));ws=wb.active
   ws['A1']={2:'Noise SD',5:'Power profile',9:'Noise bin',13:'Noise bin',15:'Layer'}.get(i,'Training step')
   ws.cell(ws.max_row+2,1,'Source: '+sources[i-1])
   for row in ws:
    for c in row:
     if c.value is None:continue
     c.font=Font(name='Helvetica Neue',size=11,b=True if c.row==1 else False)
     ws.column_dimensions[get_column_letter(c.column)].width=30
   out=io.BytesIO();wb.save(out);raw=out.getvalue()
  t.writestr(k,raw)
os.replace('updated.pptx','draft.pptx')
