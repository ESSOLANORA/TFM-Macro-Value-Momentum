from pathlib import Path
import json, math
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
P=Path(__file__).resolve().parent; O=P/'figuras'; O.mkdir(exist_ok=True)
R=P/'resultados'; F='C:/Windows/Fonts/arial.ttf'; B='C:/Windows/Fonts/arialbd.ttf'
def font(n,b=False): return ImageFont.truetype(B if b else F,n)
def base(title,subtitle):
 im=Image.new('RGB',(1500,760),'white');d=ImageDraw.Draw(im);d.text((80,35),title,fill='#17233b',font=font(34,True));d.text((80,88),subtitle,fill='#516174',font=font(20));return im,d
def axes(d,x0,y0,x1,y1,ymin,ymax, ylabel):
 for k in range(5):
  y=y1-(y1-y0)*k/4;v=ymin+(ymax-ymin)*k/4;d.line((x0,y,x1,y),fill='#e0e5eb',width=2);d.text((x0-92,y-12),f'{v:.0f}',fill='#526173',font=font(18))
 d.text((x0-92,y0-42),ylabel,fill='#526173',font=font(18))
sel=json.loads((R/'seleccion_integrada.json').read_text(encoding='utf-8'))
im,d=base('Validación predictiva','Pérdida logarítmica media; menor valor indica mejor predicción')
colors={'frecuencia':'#17233b','logistica':'#1676a8','ebm':'#d97831','lightgbm':'#73984b'};names={'frecuencia':'Frecuencia histórica','logistica':'PCA + logística L2','ebm':'EBM','lightgbm':'LightGBM'}
for fi,f in enumerate(('HML','Mom')):
 x0=110+fi*710;d.text((x0,160),f,fill='#17233b',font=font(27,True))
 for j,m in enumerate(names):
  v=sel['factores'][f]['modelos'][m]['log_loss_media'];y=215+j*105;d.text((x0,y),names[m],fill='#17233b',font=font(20));d.rectangle((x0+245,y,x0+245+min(v,1.05)*360,y+35),fill=colors[m]);d.text((x0+255+min(v,1.05)*360,y+3),f'{v:.3f}',fill='#17233b',font=font(19,True))
d.text((80,690),'Fuente: 10 particiones CPCV, 1999-10 a 2010-12; 135 meses por factor.',fill='#526173',font=font(18));im.save(O/'figura_1_validacion.png')
pred=pd.read_csv(R/'predicciones_triple_final.csv');
for f in ('HML','Mom'):
 q=pred[pred.factor==f].sort_values('month');series={'Mes completo':q.return_full_month.cumsum()*100,'Barrera siempre':q.return_event.cumsum()*100,'Barrera filtrada':(q.return_event*q.exposicion).cumsum()*100};vals=[float(v) for s in series.values() for v in s];low=math.floor(min(vals)/10)*10;high=math.ceil(max(vals)/10)*10;iflat=(high==low);high+=10 if iflat else 0
 im,d=base(f'Rendimiento acumulado aditivo de {f}','Evaluación retrospectiva: enero de 2011 a agosto de 2026; 188 meses')
 x0,y0,x1,y1=140,175,1420,610;axes(d,x0,y0,x1,y1,low,high,'Puntos porcentuales')
 for k,(name,s) in enumerate(series.items()):
  color=['#17233b','#d97831','#1676a8'][k];pts=[(x0+i*(x1-x0)/(len(s)-1),y1-(float(v)-low)/(high-low)*(y1-y0)) for i,v in enumerate(s)];d.line(pts,fill=color,width=4);d.rectangle((140+k*430,650,168+k*430,670),fill=color);d.text((180+k*430,647),name,fill='#17233b',font=font(20))
 d.text((140,615),'2011',fill='#526173',font=font(17));d.text((1370,615),'2026',fill='#526173',font=font(17));im.save(O/f'figura_{2 if f=="HML" else 3}_{f.lower()}.png')
daily=pd.read_csv(P/'datos/factores_diarios/factores_diarios_comunes.csv',parse_dates=['date']);ev=pd.read_csv(R/'eventos_triple_barrera.csv')
im,d=base('Ejemplos de la regla de triple barrera','Dos eventos de descubrimiento; trayectoria diaria del diferencial, sin capitalización')
for fi,(f,m) in enumerate((('HML','1999-10'),('Mom','1999-10'))):
 e=ev[(ev.factor==f)&(ev.month==m)].iloc[0];q=daily[(daily.date.dt.to_period('M').astype(str)==m)];s=(q[f]/100).cumsum()*100;h=e.barrier_half_sigma*100;x0=130+fi*700;x1=x0+590;y0=210;y1=550;lo=min(float(s.min()),-h)*1.25;hi=max(float(s.max()),h)*1.25
 d.text((x0,155),f'{f} · {m} · salida {e.exit_type}',fill='#17233b',font=font(23,True))
 def yy(v):return y1-(v-lo)/(hi-lo)*(y1-y0)
 for v,col in ((h,'#73984b'),(-h,'#d97831'),(0,'#aab5bf')):d.line((x0,yy(v),x1,yy(v)),fill=col,width=3)
 pts=[(x0+i*(x1-x0)/(len(s)-1),yy(float(v))) for i,v in enumerate(s)];d.line(pts,fill='#1676a8',width=4)
 idx=int((pd.Timestamp(e.exit_day)-q.date.min()).days);hit=q.index[q.date==pd.Timestamp(e.exit_day)][0]-q.index.min();xx=x0+hit*(x1-x0)/(len(s)-1);d.ellipse((xx-8,yy(float(s.iloc[hit]))-8,xx+8,yy(float(s.iloc[hit]))+8),fill='#17233b')
 d.text((x0,580),f'Umbral ±{h:.2f} pp; salida {e.exit_day}',fill='#526173',font=font(18))
d.text((80,690),'La figura ilustra la aplicación de la regla; no estima su rentabilidad esperada.',fill='#526173',font=font(18));im.save(O/'figura_4_barreras.png')
print(*(str(x) for x in O.glob('*.png')),sep='\n')

