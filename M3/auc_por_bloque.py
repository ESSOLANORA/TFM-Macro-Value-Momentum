"""AUC por bloque temporal de las predicciones ya guardadas, sin reentrenar."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, log_loss

P=Path(__file__).resolve().parent
df=pd.read_csv(P/'resultados/reanalisis_1963_predicciones.csv')
starts=['1976-01','1981-01','1986-01','1991-01','1996-01']
ends=['1980-12','1985-12','1990-12','1995-12','2000-12']
models=['frecuencia','logit_familias','gbm_familias','logit_vol']
rows=[]
for f in ['HML','Mom']:
    for k,(start,end) in enumerate(zip(starts,ends),1):
        for model in models:
            d=df[(df.factor==f)&(df.model==model)&(df.month>=start)&(df.month<=end)].sort_values('month')
            assert len(d)==60 and d.month.nunique()==60
            rows.append({'factor':f,'fold':k,'period':f'{start[:4]}–{end[:4]}','model':model,
                         'n':len(d),'positive_months':int(d.label.sum()),
                         'auc':float(roc_auc_score(d.label,d.p)),
                         'logloss':float(log_loss(d.label,d.p))})
out=pd.DataFrame(rows)
out.to_csv(P/'resultados/auc_por_fold_1963_2000.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True,sharey=True)
styling=[('logit_familias','Logística familias','#2775a6'),('gbm_familias','GBM familias','#c87935'),('logit_vol','Solo volatilidad','#4c9479')]
for ax,f in zip(axes,['HML','Mom']):
    z=out[out.factor==f]
    for model,label,color in styling:
        d=z[z.model==model]
        ax.plot(d.fold,d.auc,marker='o',lw=2.2,label=label,color=color)
        selected='logit_familias' if f=='HML' else 'logit_vol'
        if model==selected:
            for _,r in d.iterrows():ax.annotate(f'{r.auc:.2f}',(r.fold,r.auc),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9,color=color,weight='bold')
    ax.axhline(.5,color='#596579',ls='--',lw=1,label='Azar: AUC 0,50')
    ax.set_xticks(range(1,6),z[z.model=='frecuencia'].period)
    ax.set_ylim(.25,.85)
    ax.set_title(f'{f} · AUC por bloque',weight='bold')
    ax.set_xlabel('Bloque de validación (60 meses)')
    ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('AUC · mayor es mejor')
axes[1].legend(loc='lower left',fontsize=8)
fig.suptitle('Estabilidad temporal de la capacidad de ordenar meses positivos',weight='bold',fontsize=14)
fig.supxlabel('Walk-forward 1976–2000 · Datos macro anteriores a 1999 revisados retrospectivamente',fontsize=9,color='#596579')
fig.savefig(P/'figuras/AUC_POR_FOLD_1963_2000.png',dpi=170,facecolor='white')
print(out[['factor','fold','period','model','positive_months','auc']].to_string(index=False))
