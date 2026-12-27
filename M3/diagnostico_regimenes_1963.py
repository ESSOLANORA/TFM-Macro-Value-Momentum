"""Regímenes fijados por reglas simples y modelos mínimos, walk-forward 1963-2000.

Decisión para el retorno de t: solo usa información hasta t-2. Los resultados
son exploratorios porque la macro de 1963-1998 contiene revisiones posteriores.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, log_loss

P=Path(__file__).resolve().parent;R=P/'resultados'
base=pd.read_csv(R/'reanalisis_1963_predicciones.csv')
ff=pd.read_csv(P.parent/'exploracion_datos_tfm/datos/factors/processed/ff5_monthly.csv')
mom=pd.read_csv(P.parent/'exploracion_datos_tfm/datos/factors/processed/mom_monthly.csv')
ff['month']=ff.date.astype(str);mom['month']=mom.date.astype(str)
fac=ff[['month','Mkt-RF','RF','HML']].merge(mom[['month','Mom']],on='month').set_index('month').loc['1963-07':'2000-12']
market=(fac['Mkt-RF']+fac.RF)/100
# En 1976-2000 la tendencia a 24 meses nunca es negativa: no segmenta.
# Como segundo ensayo exploratorio se usa 12 meses, fijando el umbral en cero.
trend=market.rolling(12,min_periods=12).sum().shift(2)
daily=pd.read_csv(P/'datos/factores_diarios/factores_diarios_comunes.csv').sort_values('date')
daily=daily[daily.month.between('1963-07','2000-12')]
v=pd.DataFrame({'month':daily.month})
for f in ('HML','Mom'):v[f]=daily[f].rolling(252,min_periods=126).std()*np.sqrt(21)
v=v.groupby('month')[['HML','Mom']].last().shift(2).reindex(fac.index)
assert len(fac)==450
starts=[150,210,270,330,390];cost=.001
def auc(y,p):return float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None
def sharpe(r):return float(np.sqrt(12)*r.mean()/r.std(ddof=1)) if r.std(ddof=1)>0 else None
rows=[];states=[]
for f in ('HML','Mom'):
    ret=fac[f].to_numpy(float)/100;y=(ret>cost).astype(int)
    X=np.column_stack([v[f].to_numpy(float),trend.to_numpy(float)])
    preds={k:np.full(len(y),np.nan) for k in ('vol_only','trend_only','vol_trend','vol_trend_interaction')}
    for fold,st in enumerate(starts,1):
        tr=np.arange(st-1);te=np.arange(st,st+60)
        imputer=SimpleImputer(strategy='median').fit(X[tr]);a=imputer.transform(X)
        scaler=StandardScaler().fit(a[tr]);a=scaler.transform(a)
        matrices={'vol_only':a[:,0:1],'trend_only':a[:,1:2],
                  'vol_trend':a,'vol_trend_interaction':np.column_stack([a,a[:,0]*a[:,1]])}
        for name,matrix in matrices.items():
            model=LogisticRegression(C=.1,max_iter=2000).fit(matrix[tr],y[tr])
            preds[name][te]=model.predict_proba(matrix[te])[:,1]
        threshold=float(np.nanmedian(X[tr,0]))
        for j in te:
            states.append({'factor':f,'month':fac.index[j],'fold':fold,
                           'vol_regime':'alta' if X[j,0]>threshold else 'baja',
                           'market_regime':'bajista' if X[j,1]<0 else 'alcista',
                           'vol':float(X[j,0]),'market_12m':float(X[j,1]),
                           'label':int(y[j]),'factor_return':float(ret[j])})
        for name,p in preds.items():
            q=p[te]
            rows.append({'factor':f,'fold':fold,'period':fac.index[st]+' a '+fac.index[st+59],
                         'model':name,'auc':auc(y[te],q),'logloss':float(log_loss(y[te],q)),
                         'sharpe_net':sharpe((q>=.5)*(ret[te]-cost))})
    for name,p in preds.items():
        te=np.arange(150,450);q=p[te]
        rows.append({'factor':f,'fold':'pooled','period':'1976-2000','model':name,
                     'auc':auc(y[te],q),'logloss':float(log_loss(y[te],q)),
                     'sharpe_net':sharpe((q>=.5)*(ret[te]-cost))})
pd.DataFrame(rows).to_csv(R/'modelos_regimenes_1963.csv',index=False)
states=pd.DataFrame(states)
states.to_csv(R/'estados_regimenes_1963.csv',index=False)
strata=[]
for f in ('HML','Mom'):
    s=states[states.factor==f].set_index('month')
    for model in ('logit_familias','gbm_familias','logit_vol'):
        p=base[(base.factor==f)&(base.model==model)].set_index('month').loc[s.index]
        for regime in ('vol_regime','market_regime'):
            for value,g in s.groupby(regime):
                q=p.loc[g.index]
                strata.append({'factor':f,'model':model,'regime_type':regime,'regime':value,
                               'n':len(g),'positive_months':int(g.label.sum()),'auc':auc(g.label,q.p)})
pd.DataFrame(strata).to_csv(R/'auc_por_regimen_1963.csv',index=False)
print(pd.DataFrame(rows)[pd.DataFrame(rows).fold=='pooled'].to_string(index=False))
print(pd.DataFrame(strata).to_string(index=False))
