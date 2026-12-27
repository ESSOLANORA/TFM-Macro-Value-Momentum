from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
P=Path(__file__).resolve().parent;R=P/'resultados'
q=pd.read_csv(R/'reanalisis_1963_predicciones_familias_individuales.csv')
b=pd.read_csv(R/'reanalisis_1963_predicciones.csv')
series=[]
for model,label,color in [('family_only','Precios solamente','#246b9b'),('family_plus_vol','Precios + volatilidad','#4b9579')]:
    d=q[(q.factor=='HML')&(q.family=='7_precios')&(q.model==model)].sort_values('month')
    series.append((label,color,[roc_auc_score(z.label,z.p) for z in [d.iloc[i*60:(i+1)*60] for i in range(5)]]))
d=b[(b.factor=='HML')&(b.model=='logit_familias')].sort_values('month')
series.append(('Todas las familias','#c87935',[roc_auc_score(z.label,z.p) for z in [d.iloc[i*60:(i+1)*60] for i in range(5)]]))
fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
for label,color,vals in series:
    ax.plot(range(1,6),vals,marker='o',linewidth=2.5,label=label,color=color)
    if label=='Precios solamente':
        for x,y in enumerate(vals,1):ax.annotate(f'{y:.2f}',(x,y),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9,color=color,weight='bold')
    elif label=='Todas las familias':
        ax.annotate(f'{vals[-1]:.2f}',(5,vals[-1]),xytext=(0,-16),textcoords='offset points',ha='center',fontsize=9,color=color)
ax.axhline(.5,ls='--',color='#65758a',linewidth=1,label='Azar (AUC 0,50)')
ax.set_xticks(range(1,6),['1976–80','1981–85','1986–90','1991–95','1996–2000'])
ax.set_ylim(.38,.76);ax.set_ylabel('AUC · mayor es mejor')
ax.set_title('HML · Capacidad predictiva por bloque de cinco años',weight='bold',fontsize=14)
ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
ax.legend(loc='upper right')
fig.supxlabel('Validación walk-forward · 60 meses por bloque · Macroeconomía antigua revisada retrospectivamente',fontsize=9,color='#65758a')
out=P/'figuras/HML_PRECIOS_AUC_POR_FOLD.png';fig.savefig(out,dpi=170,facecolor='white');print(out)
