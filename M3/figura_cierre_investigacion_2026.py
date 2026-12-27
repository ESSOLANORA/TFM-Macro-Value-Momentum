from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
P=Path(__file__).resolve().parent;R=P/'resultados';ROOT=P.parent
dev=pd.read_csv(R/'reanalisis_1963_predicciones_familias_individuales.csv')
dev=dev[(dev.factor=='HML')&(dev.family=='7_precios')&(dev.model=='family_only')].sort_values('month')
late=pd.read_csv(R/'contraste_expansivo_2001_2026_predicciones.csv')
late=late[(late.factor=='HML')&(late.model=='prices_only')].sort_values('month')
periods=[('1976','1980'),('1981','1985'),('1986','1990'),('1991','1995'),('1996','2000'),
         ('2001','2005'),('2006','2010'),('2011','2015'),('2016','2020'),('2021','2026')]
auc=[]
for a,b in periods:
    source=dev if a<'2001' else late
    x=source[(source.month>=a+'-01')&(source.month<=b+'-12')]
    auc.append(roc_auc_score(x.label,x.p))
mom=pd.read_csv(ROOT/'exploracion_datos_tfm/datos/factors/processed/mom_monthly.csv').set_index('date').loc['1963-07':'2000-12']
daily=pd.read_csv(P/'datos/factores_diarios/factores_diarios_comunes.csv').sort_values('date')
v=pd.DataFrame({'month':daily.month,'vol':daily.Mom.rolling(252,min_periods=126).std()*np.sqrt(21)}).groupby('month').vol.last().shift(2).reindex(mom.index).to_numpy()
pos=np.full(len(mom),np.nan)
for st in (150,210,270,330,390):pos[st:st+60]=np.clip(np.nanmedian(v[:st-1])/np.maximum(v[st:st+60],1e-6),0,1)
external=pd.read_csv(R/'contraste_expansivo_2001_2026_predicciones.csv')
external=external[(external.factor=='Mom')&(external.model=='frequency')].sort_values('month')
months=np.r_[mom.index[150:].to_numpy(),external.month.to_numpy()]
returns=np.r_[mom.Mom.to_numpy()[150:]/100,external['return'].to_numpy()]
positions=np.r_[pos[150:],external.vol_scaled_position_cap1.to_numpy()]
sh=lambda x:np.sqrt(12)*np.mean(x)/np.std(x,ddof=1)
constant=[];scaled=[]
for a,b in periods:
    mask=(months>=a+'-01')&(months<=b+'-12')
    constant.append(sh(returns[mask]));scaled.append(sh((positions*returns)[mask]))
labels=[a+'–'+b[-2:] for a,b in periods]
fig,axes=plt.subplots(2,1,figsize=(13.5,8),constrained_layout=True)
ax=axes[0];x=np.arange(len(periods))
ax.bar(x,auc,color=['#2775a6']*5+['#c87935']*5,width=.7)
ax.axhline(.5,color='#4d586a',ls='--',lw=1)
ax.axvline(4.5,color='#4d586a',lw=1,alpha=.5)
ax.set_ylim(.35,.75);ax.set_ylabel('AUC · mayor es mejor')
ax.set_title('HML: filtro de precios · AUC por periodo',loc='left',weight='bold')
for i,val in enumerate(auc):ax.text(i,val+.008,f'{val:.2f}',ha='center',fontsize=8)
ax.set_xticks(x,labels);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
ax.text(2,.735,'Desarrollo',ha='center',color='#2775a6');ax.text(7,.735,'Contraste posterior',ha='center',color='#c87935')
ax=axes[1];w=.36
ax.bar(x-w/2,constant,width=w,label='Mom constante',color='#788699')
ax.bar(x+w/2,scaled,width=w,label='Mom escalado por volatilidad (sin apalancamiento)',color='#4b9579')
ax.axhline(0,color='#4d586a',lw=1);ax.axvline(4.5,color='#4d586a',lw=1,alpha=.5)
ax.set_ylabel('Sharpe bruto · mayor es mejor');ax.set_title('Mom: exposición constante frente a escalado por volatilidad',loc='left',weight='bold')
ax.set_xticks(x,labels);ax.legend(loc='upper right');ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
fig.suptitle('Cierre exploratorio de HML y Mom, 1976–2026',weight='bold',fontsize=16)
fig.supxlabel('Desarrollo 1976–2000 con macro revisada; contraste 2001–2026 con vintages FRED-MD · Periodos de 5 años (último: 68 meses)',fontsize=9,color='#4d586a')
out=P/'figuras/CIERRE_HML_MOM_1976_2026.png';fig.savefig(out,dpi=170,facecolor='white');print(out)
