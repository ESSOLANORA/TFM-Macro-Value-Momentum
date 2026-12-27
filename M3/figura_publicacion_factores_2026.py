from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;R=P/'resultados'
prem=pd.read_csv(R/'publicacion_factores_primas_1963_2000.csv')
auc=pd.read_csv(R/'publicacion_factores_auc_1976_2000.csv')
selection=[('HML_3f','1992-07'),('Mom','1993-04')]
colors=['#377da8','#ba7a35'];x=np.arange(2);w=.33
fig,axes=plt.subplots(1,3,figsize=(12.7,4.7),constrained_layout=True)
rows=[prem[(prem.factor==f)&(prem.cutoff==date)].iloc[0] for f,date in selection]
ax=axes[0]
ax.bar(x-w/2,[r.mean_before_pct for r in rows],w,label='Antes',color='#72849b')
ax.bar(x+w/2,[r.mean_after_pct for r in rows],w,label='Después',color='#4c9a80')
ax.set_xticks(x,['HML · 1992','Mom · 1993']);ax.set_ylabel('Retorno medio mensual, %')
ax.set_title('Prima observada',loc='left',weight='bold');ax.legend(fontsize=8)
ax=axes[1]
ax.errorbar(x,[r.difference_after_minus_before_pct for r in rows],
            yerr=[[r.difference_after_minus_before_pct-r.nw_ci95_low_pct for r in rows],
                  [r.nw_ci95_high_pct-r.difference_after_minus_before_pct for r in rows]],
            fmt='o',capsize=4,color='#377da8')
ax.axhline(0,ls='--',color='#465366',lw=1)
ax.set_xticks(x,['HML · 1992','Mom · 1993']);ax.set_ylabel('Cambio mensual, puntos %')
ax.set_title('Incertidumbre del cambio',loc='left',weight='bold')
ax=axes[2]
arows=[auc[(auc.factor==('HML' if f=='HML_3f' else f))&(auc.cutoff==date)].set_index('subperiod') for f,date in selection]
ax.bar(x-w/2,[a.loc['before','auc'] for a in arows],w,label='Antes',color='#72849b')
ax.bar(x+w/2,[a.loc['after','auc'] for a in arows],w,label='Después',color='#4c9a80')
ax.axhline(.5,ls='--',color='#465366',lw=1)
ax.set_ylim(.45,.75);ax.set_xticks(x,['HML precios','Mom retorno reciente'])
ax.set_ylabel('AUC del modelo');ax.set_title('Capacidad predictiva',loc='left',weight='bold')
for ax in axes:ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
fig.suptitle('Publicación de factores y resultados observados hasta 2000',fontsize=15,weight='bold')
fig.supxlabel('Cortes fijados por fecha de publicación · HML julio 1992 · Mom abril 1993 · Diagnóstico histórico, no prueba causal',fontsize=9,color='#465366')
out=P/'figuras/PUBLICACION_FACTORES_1992_1993_DESARROLLO.png';fig.savefig(out,dpi=170,facecolor='white');print(out)
