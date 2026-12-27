from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

P=Path(__file__).resolve().parent;R=P/'resultados'
d=pd.read_csv(R/'interacciones_regimen_guia_2026_predicciones.csv')
ex=pd.read_csv(R/'contraste_factor12_mom_2001_2026.csv')
models=['M1','M2','M3'];labels=['M1: característica','M2: + volatilidad','M3: + interacción']
colors=['#3d7195','#55a28c','#c97b3d']
fig,axes=plt.subplots(2,1,figsize=(12,7),constrained_layout=True)
for ax,f in zip(axes,['HML','Mom']):
    x=np.arange(5);w=.24
    for j,m in enumerate(models):
        vals=[roc_auc_score(g.label,g.p) for _,g in d[(d.factor==f)&(d.model==m)].groupby('fold')]
        ax.bar(x+(j-1)*w,vals,width=w,label=labels[j],color=colors[j])
    ax.axhline(.5,ls='--',lw=1,color='#465366')
    ax.set_ylim(.4,.75);ax.set_xticks(x,[f'{a}–{b}' for a,b in [(1976,1980),(1981,1985),(1986,1990),(1991,1995),(1996,2000)]])
    ax.set_ylabel('AUC · mayor es mejor');ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    ax.set_title(f'{f}: AUC de cada modelo por bloque de validación',loc='left',weight='bold')
    ax.legend(loc='upper right',ncol=3,fontsize=8)
fig.suptitle('Variables de régimen e interacciones, 1976–2000',fontsize=15,weight='bold')
fig.supxlabel('M3 añade una interacción; su leve mejora global en Mom no se mantiene en 2001–2026 (AUC 0,487)',fontsize=9,color='#465366')
out=P/'figuras/REGIMENES_M0_M3_2026.png';fig.savefig(out,dpi=170,facecolor='white');print(out)
