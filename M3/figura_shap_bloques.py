from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

p=Path(__file__).resolve().parent
data=pd.read_csv(p/'resultados/shap_desarrollo_bloques.csv')
data['dif']=100*(data.tercil3-data.tercil1)
im=Image.new('RGB',(1500,685),'white')
d=ImageDraw.Draw(im)
def font(size,bold=False):
    return ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf',size)
d.text((28,16),'Cómo cambia la predicción entre el tercio alto y el bajo',font=font(44,True),fill='#172a40')
d.text((30,79),'Diferencia media de contribución SHAP en puntos de probabilidad · meses de validación',font=font(28),fill='#41576e')
for i,t in enumerate(['1976–80','1981–85','1986–90','1991–95','1996–00']):
    d.text((620+170*i,152),t,font=font(28,True),fill='#253c50',anchor='mm')
labels=['HML · precios','HML · empleo','Mom · retorno previo','Mom · dinero y crédito']
for idx,(f,j) in enumerate([('HML',0),('HML',1),('Mom',0),('Mom',1)]):
    for m,model in enumerate(['Logistica_interaccion','GBM']):
        y=186+idx*114+m*48
        d.text((30,y+6),labels[idx] if m==0 else '',font=font(27,True),fill='#26465d')
        d.text((360,y+7),'Logística ×' if m==0 else 'GBM',font=font(25),fill='#334b62')
        vals=data[(data.factor==f)&(data.variable==j)&(data.model==model)].sort_values('fold').dif
        for i,v in enumerate(vals):
            x=540+170*i
            d.rounded_rectangle((x,y,x+160,y+44),5,fill='#d7ece9' if v>=0 else '#fae1d4')
            d.text((x+80,y+22),f'{v:+.1f}'.replace('.',','),anchor='mm',font=font(27,True),fill='#194f4c' if v>=0 else '#833f26')
d.text((30,650),'Logística × incluye la interacción. Cada tercio contiene 20 meses. Los colores indican la dirección de la contribución.',font=font(22),fill='#41576e')
im.save(p/'figuras/SHAP_FAMILIAS_BLOQUES.png')
