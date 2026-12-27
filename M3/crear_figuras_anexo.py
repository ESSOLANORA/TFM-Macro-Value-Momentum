from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P/'figuras';O.mkdir(exist_ok=True);R=P/'resultados';model=json.load(open(R/'protocolo_anexo_2b_descubrimiento.json'));screen=json.load(open(R/'cribado_newey_west_2b.json'));ter=json.load(open(R/'terciles_macro_descubrimiento.json'))
f=lambda n,b=False:ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if b else 'C:/Windows/Fonts/arial.ttf',n)
def make(title,subtitle):
 im=Image.new('RGB',(1500,780),'white');d=ImageDraw.Draw(im);d.text((60,32),title,font=f(32,True),fill='#17233b');d.text((60,80),subtitle,font=f(19),fill='#526173');return im,d
im,d=make('Escalera predictiva mensual','75 meses de validación interna, 1999–2010; log-loss menor es mejor')
labels={'frecuencia':'Frecuencia','pca1':'PCA1 + logística','pca2':'PCA2 + logística','pca2_l2':'PCA2 + L2','gbm':'GBM pequeño'}
for fi,factor in enumerate(('HML','Mom')):
 x0=60+fi*730;d.text((x0,140),factor,font=f(26,True),fill='#17233b')
 for j,(k,label) in enumerate(labels.items()):
  y=190+j*95;v=model['factors'][factor]['models'][k];d.text((x0,y),label,font=f(18),fill='#17233b');bar=340*min(v['logloss']/1.0,1);d.rectangle((x0+230,y,x0+230+bar,y+28),fill='#17233b' if k=='frecuencia' else '#1676a8');d.text((x0+240+bar,y),f"{v['logloss']:.3f}  AUC {v['auc']:.3f}",font=f(17),fill='#17233b')
d.text((60,710),'El umbral AUC 0,555 de la guía se plantea para aproximadamente 450 meses; aquí hay 75.',font=f(18),fill='#526173');im.save(O/'anexo_figura_modelos.png')
im,d=make('Cribado de variables de régimen','Terciles del indicador con mayor |t| en 1999–2010; selección dentro de muestra')
for fi,factor in enumerate(('HML','Mom')):
 x0=70+fi*720;v=ter[factor];d.text((x0,145),f"{factor} · {v['series']}",font=f(25,True),fill='#17233b');d.text((x0,180),'Media mensual del factor (%)',font=f(17),fill='#526173')
 zero=430;d.line((x0+180,zero-10,x0+630,zero-10),fill='#9ca9b7',width=2)
 for j,row in enumerate(v['terciles']):
  xx=x0+210+j*145;val=row['mean_monthly_pct'];h=abs(val)*90;y=zero-10-h if val>=0 else zero-10;d.rectangle((xx,y,xx+70,y+h),fill='#1676a8' if val>=0 else '#d97831');d.text((xx,540),f"T{j+1}",font=f(19),fill='#17233b');d.text((xx,570),f"{val:+.2f}",font=f(18,True),fill='#17233b')
 z=screen['factors'][factor];d.text((x0,635),f"Holm p={z['top']['p_holm']:.3f}; sombra familiar p={z['max_shadow_p_familywise']:.3f}",font=f(17),fill='#a04d24')
d.text((60,720),'Ninguna serie supera el control de 116 pruebas; los terciles son descriptivos.',font=f(18),fill='#526173');im.save(O/'anexo_figura_cribado.png')
