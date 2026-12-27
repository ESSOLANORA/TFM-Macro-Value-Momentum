"""Resumen visual autocontenido para adjuntar al correo de seguimiento."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
data = json.loads((BASE/'resultados/reanalisis_1963_familias.json').read_text(encoding='utf-8'))
names = [('frecuencia','Referencia: frecuencia histórica'),
         ('logit_familias','Logística por familias'),
         ('gbm_familias','GBM por familias'),
         ('logit_vol','Logística: solo volatilidad')]
palette = {'frecuencia':'#65758a','logit_familias':'#246b9b',
           'gbm_familias':'#cb7a36','logit_vol':'#509078',
           'vol_scaled_benchmark':'#7756a6'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig, axes = plt.subplots(2,2,figsize=(13.4,8.2),constrained_layout=True)
for row,factor in enumerate(('HML','Mom')):
    scores=data['factors'][factor]['scores']
    ax=axes[row,0]
    vals=[scores[k]['logloss'] for k,_ in names]
    labels=[v for _,v in names]
    bars=ax.barh(range(4),vals,color=[palette[k] for k,_ in names],height=.62)
    ax.set_yticks(range(4),labels)
    ax.invert_yaxis()
    ax.set_xlim(0,.77)
    ax.set_xlabel('Pérdida logarítmica · menor es mejor')
    ax.set_title(f'{factor} · Calidad de las probabilidades',loc='left',weight='bold')
    ax.axvline(scores['frecuencia']['logloss'],color='#4c5662',ls='--',lw=1,alpha=.8)
    for bar,value in zip(bars,vals):
        ax.text(value+.007,bar.get_y()+bar.get_height()/2,f'{value:.3f}',va='center',fontsize=9)
    ax.spines[['top','right']].set_visible(False)

    ax=axes[row,1]
    keys=['frecuencia','logit_familias','gbm_familias','logit_vol','vol_scaled_benchmark']
    short=['Exposición constante','Logística familias','GBM familias','Solo volatilidad','Escalado por volatilidad']
    vals=[scores[k]['sharpe_net_illustrative'] for k in keys]
    bars=ax.barh(range(5),vals,color=[palette[k] for k in keys],height=.62)
    ax.set_yticks(range(5),short)
    ax.invert_yaxis()
    ax.set_xlim(0,1.2)
    ax.set_xlabel('Sharpe neto ilustrativo · mayor es mejor')
    ax.set_title(f'{factor} · Resultado como estrategia',loc='left',weight='bold')
    for bar,value in zip(bars,vals):
        ax.text(value+.015,bar.get_y()+bar.get_height()/2,f'{value:.3f}',va='center',fontsize=9)
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('HML y Mom · Datos de desarrollo: 1963–2000 · Predicciones evaluadas: 1976–2000',weight='bold',fontsize=15)
fig.supxlabel('Análisis exploratorio · Macro 1963–2000 revisado retrospectivamente · Coste supuesto: 0,1 % mensual por unidad de exposición',fontsize=10,color='#4c5662')
out=BASE/'figuras/RESUMEN_PARA_DAVID_1963_2000.png'
out.parent.mkdir(exist_ok=True)
fig.savefig(out,dpi=170,facecolor='white')
print(out)
