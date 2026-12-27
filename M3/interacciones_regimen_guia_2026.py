"""Comparación anidada M0-M3 de dos hipótesis de régimen, 1976-2000.

Exploratoria: parte de 2001-2026 ya había sido consultada antes de este análisis.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import reanalisis_1963_familias as b

def shapeless_sharpe(x):
    return float(np.sqrt(12)*np.mean(x)/np.std(x,ddof=1))

out=[]
for factor in ('HML','Mom'):
    ret=b.monthly[factor].to_numpy(float)
    label=(ret>.001).astype(int)
    own_vol=b.vol[factor].shift(2).to_numpy(float)
    recent=b.monthly[factor].rolling(12,min_periods=12).sum().shift(2).to_numpy(float)
    for fold,st in enumerate(b.starts,1):
        tr=np.arange(st-1)
        te=np.arange(st,st+60)
        z,_=b.prepare(tr,te)
        base=z[:,b.groups.index('7_precios')] if factor=='HML' else recent
        regime=own_vol
        matrices={
            'M1':np.column_stack([base]),
            'M2':np.column_stack([base,regime]),
            'M3':np.column_stack([base,regime,base*regime]),
        }
        prior=label[tr].mean()
        for name,x in matrices.items():
            model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
                                LogisticRegression(C=.1,max_iter=2000))
            model.fit(x[tr],label[tr])
            q=model.predict_proba(x[te])[:,1]
            for i,p in zip(te,q):out.append((factor,fold,b.months[i],name,float(p),int(label[i]),float(ret[i])))
        for i in te:out.append((factor,fold,b.months[i],'M0',float(prior),int(label[i]),float(ret[i])))

d=pd.DataFrame(out,columns=['factor','fold','month','model','p','label','return'])
d.to_csv(b.R/'interacciones_regimen_guia_2026_predicciones.csv',index=False)
for (factor,model),g in d.groupby(['factor','model']):
    fold_auc=[roc_auc_score(x.label,x.p) for _,x in g.groupby('fold')]
    print(factor,model,'AUC',round(roc_auc_score(g.label,g.p),4),
          'logloss',round(log_loss(g.label,g.p),4),
          'folds',[round(v,3) for v in fold_auc],flush=True)
