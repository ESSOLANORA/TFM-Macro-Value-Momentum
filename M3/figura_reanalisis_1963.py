import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;d=json.loads((P/'resultados/reanalisis_1963_familias.json').read_text(encoding='utf-8'))
fig,ax=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
labels=['Frecuencia','Logística familias','GBM familias','Solo volatilidad']
keys=['frecuencia','logit_familias','gbm_familias','logit_vol']
colors=['#6c7789','#2271b5','#c77331','#488b68']
for i,f in enumerate(('HML','Mom')):
    scores=d['factors'][f]['scores']; vals=[scores[k]['logloss'] for k in keys]
    bars=ax[i].bar(labels,vals,color=colors,width=.65)
    ax[i].set_title(f'{f}: 300 meses de validación cronológica')
    ax[i].set_ylabel('Pérdida logarítmica (menor es mejor)')
    ax[i].set_ylim(.62,.72)
    ax[i].tick_params(axis='x',rotation=25)
    for b,v in zip(bars,vals):ax[i].text(b.get_x()+b.get_width()/2,v+.001,f'{v:.3f}',ha='center',fontsize=9)
fig.suptitle('Reanálisis 1963–2000 · Datos macro históricos revisados',fontsize=13)
out=P/'figuras/reanalisis_1963_logloss.png';out.parent.mkdir(exist_ok=True);fig.savefig(out,dpi=180)
print(out)
