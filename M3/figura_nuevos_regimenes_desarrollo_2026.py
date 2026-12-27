from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

P=Path(__file__).resolve().parent;R=P/'resultados'
fam=pd.read_csv(R/'mejores_familias_con_regimenes_2026.csv')
ind=pd.read_csv(R/'nuevos_regimenes_dispersion_2026_predicciones.csv')
ind=ind[ind.regime=='dispersion']
cases=[('HML · precios + empleo',fam,'HML','prices','prices_employment_interaction','HML_2_empleo','M3'),
       ('Mom · retorno + dinero/crédito',fam,'Mom','factor12','factor12_money_interaction','Mom_5_dinero_credito','M3'),
       ('Mom · retorno + dispersión',ind,'Mom','M1','M2',None,None)]
shfam=json.loads((R/'sombras_mejores_familias_2026.json').read_text(encoding='utf-8'))
shind=json.loads((R/'sombras_dispersion_mom_2026.json').read_text(encoding='utf-8'))
labels=[];fold_deltas=[];percentiles=[]
for label,d,f,b,m,sk,sm in cases:
    a=d[(d.factor==f)&(d.model==b)].sort_values('month')
    z=d[(d.factor==f)&(d.model==m)].sort_values('month')
    key='fold_start'
    x=[]
    for fold in sorted(a[key].unique()):
        aa=a[a[key]==fold];zz=z[z[key]==fold]
        x.append(roc_auc_score(zz.label,zz.p)-roc_auc_score(aa.label,aa.p))
    labels.append(label);fold_deltas.append(x)
    p=shfam[sk][sm]['empirical_p'] if sk else shind['empirical_p']
    percentiles.append(100*(1-p))

fig,axes=plt.subplots(1,2,figsize=(12,4.7),gridspec_kw={'width_ratios':[1.7,1]},constrained_layout=True)
ax=axes[0];pos=np.arange(5);width=.25
colors=['#2d78a5','#ae7735','#52987b']
for j,(label,vals) in enumerate(zip(labels,fold_deltas)):
    ax.bar(pos+(j-1)*width,vals,width=width,label=label,color=colors[j])
ax.axhline(0,color='#3e4d61',lw=1)
ax.set_xticks(pos,['1976–80','1981–85','1986–90','1991–95','1996–00'])
ax.set_ylabel('Cambio de AUC frente al modelo base')
ax.set_title('Ganancia por bloque',loc='left',weight='bold')
ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
ax.legend(fontsize=8,loc='lower left')
ax=axes[1];bars=ax.barh(np.arange(3),percentiles,color=colors)
ax.axvline(95,color='#3e4d61',ls='--',lw=1,label='Referencia orientativa 95')
ax.set_yticks(np.arange(3),['HML empleo','Mom dinero/crédito','Mom dispersión'])
ax.invert_yaxis();ax.set_xlim(0,105);ax.set_xlabel('Percentil frente a 200 sombras')
ax.set_title('Control de series desplazadas',loc='left',weight='bold')
for b,p in zip(bars,percentiles):ax.text(p+1,b.get_y()+b.get_height()/2,f'{p:.1f}',va='center',fontsize=8)
ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
ax.legend(fontsize=8,loc='lower right')
fig.suptitle('Nuevos regímenes · análisis de desarrollo 1976–2000',fontsize=15,weight='bold')
fig.supxlabel('Solo etiquetas 1976–2000; macro histórica revisada posteriormente · Mejoras exploratorias',fontsize=9,color='#3e4d61')
out=P/'figuras/NUEVOS_REGIMENES_SOLO_DESARROLLO_2026.png';fig.savefig(out,dpi=170,facecolor='white');print(out)
