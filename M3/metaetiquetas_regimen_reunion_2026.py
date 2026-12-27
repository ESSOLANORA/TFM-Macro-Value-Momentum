"""Sensibilidad de metaetiquetas Mom: retorno bruto, escalado y pesos por magnitud.

Fechas y variables fijadas de las comparaciones previas. 2001-2026 es exploratorio.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss

P=Path(__file__).resolve().parent; R=P/'resultados'; ROOT=P.parent
f=pd.read_csv(ROOT/'exploracion_datos_tfm/datos/factors/processed/mom_monthly.csv').set_index('date').loc['1963-07':'2026-08']
months=f.index.to_numpy(); ret=f.Mom.to_numpy(float)/100
prior12=pd.Series(ret).rolling(12,min_periods=12).sum().shift(2).to_numpy()
daily=pd.read_csv(P/'datos/factores_diarios/factores_diarios_comunes.csv').sort_values('date')
v=(pd.DataFrame({'month':daily.month,'vol':daily.Mom.rolling(252,min_periods=126).std()*np.sqrt(21)})
    .groupby('month').vol.last().reindex(months).shift(2).to_numpy(float))
exposure=np.ones(len(ret))
for i in range(len(ret)):
    past=v[:i];past=past[np.isfinite(past)]
    if len(past)>=60 and np.isfinite(v[i]) and v[i]>0:
        exposure[i]=np.clip(np.median(past)/v[i],0,1)
scaled_ret=exposure*ret
X={'M1_factor12':prior12[:,None],
   'M2_factor12_vol':np.column_stack([prior12,v]),
   'M3_factor12_vol_interaction':np.column_stack([prior12,v,prior12*v])}
split=np.flatnonzero(months=='2001-01')[0]
rows=[]
for target_name,target_return in [('original',ret),('scaled',scaled_ret)]:
    y=(target_return>.001).astype(int)
    for weighted in (False,True):
        for name,x in X.items():
            p=np.full(len(ret),np.nan)
            def fit(tr):
                pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
                weights=np.abs(target_return[tr])
                if weighted:weights=np.maximum(weights,0.001)/np.maximum(np.mean(np.maximum(weights,0.001)),1e-9)
                pipe.fit(x[tr],y[tr],logisticregression__sample_weight=weights if weighted else None)
                return pipe
            for st in (150,210,270,330,390):
                tr=np.arange(st-1);te=np.arange(st,st+60)
                p[te]=fit(tr).predict_proba(x[te])[:,1]
            for i in range(150,450):rows.append((target_name,weighted,name,'development',months[i],p[i],y[i],ret[i],exposure[i]))
            pf=fit(np.arange(split-1)).predict_proba(x[split:])[:,1]
            for i in range(split,len(ret)):
                pe=fit(np.arange(i-1)).predict_proba(x[i:i+1])[0,1]
                rows.append((target_name,weighted,name,'expanding',months[i],pe,y[i],ret[i],exposure[i]))
                rows.append((target_name,weighted,name,'frozen',months[i],pf[i-split],y[i],ret[i],exposure[i]))
            print(target_name,weighted,name,'done',flush=True)
d=pd.DataFrame(rows,columns=['target','weighted','model','method','month','p','label','return','vol_exposure'])
d.to_csv(R/'metaetiquetas_regimen_reunion_2026.csv',index=False)
for (target,weighted,model,method),g in d.groupby(['target','weighted','model','method']):
    g=g.sort_values('month');pos=(g.p>=.5).astype(float)
    strat=pos*g.vol_exposure*g['return']-.001*pos.diff().abs().fillna(0)
    sharpe=np.sqrt(12)*strat.mean()/strat.std(ddof=1)
    print(target,weighted,model,method,'auc',round(roc_auc_score(g.label,g.p),3),
          'loss',round(log_loss(g.label,g.p),3),'sharpe',round(sharpe,3),flush=True)
