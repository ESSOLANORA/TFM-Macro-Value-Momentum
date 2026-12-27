from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;R=P/'resultados';d=json.loads((R/'seleccion_univariada_anidada.json').read_text(encoding='utf-8'));im=Image.new('RGB',(1500,730),'white');x=ImageDraw.Draw(im);font=lambda n,b=False:ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if b else 'C:/Windows/Fonts/arial.ttf',n)
x.text((60,35),'Selección de una serie macro por ventana',fill='#17233b',font=font(33,True));x.text((60,85),'Diferencia de pérdida logarítmica frente a frecuencia; negativo favorece la serie',fill='#526173',font=font(19))
for fi,f in enumerate(('HML','Mom')):
 y0=145+fi*270;x.text((60,y0),f,fill='#17233b',font=font(25,True));zero=900;x.line((zero,y0+30,zero,y0+230),fill='#9ca9b7',width=3)
 for j,r in enumerate(d['factors'][f]['outer']):
  y=y0+40+j*45;delta=r['outer_logloss']-r['baseline_logloss'];x.text((65,y),r['test_start'],fill='#17233b',font=font(19));x.text((200,y),r['selected_series'],fill='#17233b',font=font(19));end=zero+delta*1550;color='#1676a8' if delta<0 else '#d97831';x.rectangle((min(zero,end),y,max(zero,end),y+25),fill=color);x.text((1300,y),f'{delta:+.3f}',fill=color,font=font(20,True))
x.text((60,680),'Fuente: selección interna y evaluación externa anidada, exclusivamente 1999–2010.',fill='#526173',font=font(18));im.save(P/'figuras'/'figura_5_seleccion_series.png')

