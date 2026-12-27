from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageFont

P=Path(__file__).resolve().parent
data=pd.read_csv(P/'resultados/prueba_final_mom_meses.csv')
metrics=pd.read_csv(P/'resultados/prueba_final_mom_metricas.csv')
im=Image.new('RGB',(1520,880),'white'); draw=ImageDraw.Draw(im)
def label(x,y,t,size=26,bold=False,fill='#23364a',anchor='la'):
    draw.text((x,y),t,font=ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf',size),fill=fill,anchor=anchor)
label(65,28,'Momentum durante el contraste final',48,True)
label(65,98,'Caída desde el máximo anterior · retornos netos mensuales',30,True)
colors=['#87919e','#47789e','#198371']
for level in [0,-20,-40,-60]:
    y=167-level*4.2;draw.line((140,y,1460,y),fill='#d7dce1',width=2)
    label(130,y,f'{level} %',23,anchor='rm')
for k,c in zip(['constante','vol_peso','candidata'],colors):
    nav=np.r_[1,(1+data[k+'_net']).cumprod()]
    dd=100*(nav/np.maximum.accumulate(nav)-1)
    draw.line([(140+i*1320/308,167-v*4.2) for i,v in enumerate(dd)],fill=c,width=4)
for t,txt in [(0,'2001'),(60,'2006'),(120,'2011'),(180,'2016'),(240,'2021'),(308,'ago. 2026')]:
    label(140+1320*t/308,442,txt,22,anchor='mm')
for x,c,t in zip([165,532,928],colors,['Mom constante','Solo volatilidad','Volatilidad y dispersión']):
    draw.line((x,498,x+54,498),fill=c,width=6);label(x+65,498,t,25,anchor='lm')
label(65,555,'Sharpe de la regla combinada frente a solo volatilidad',32,True)
table=metrics[(metrics.coste==.001)&(metrics.bloque!='total')].pivot(index='bloque',columns='regla',values='sharpe')
for i,(name,row) in enumerate(table.iterrows()):
    x=125+i*275
    label(x,626,['2001–05','2006–10','2011–15','2016–20','2021–ago. 26'][i],25,True)
    label(x,684,f'{row.vol_peso:.3f} → {row.candidata:.3f}'.replace('.',','),27)
    label(x,733,f'+{row.candidata-row.vol_peso:.3f}'.replace('.',','),31,True,colors[2])
label(65,822,'308 meses · coste del 0,1 % por unidad de cambio de exposición · sin apalancamiento',23)
im.save(P/'figuras/CONTRASTE_FINAL_MOM.png')
