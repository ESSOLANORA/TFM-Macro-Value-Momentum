"""Sombras de mejoras de familias elegidas en desarrollo; nunca usa 2001+."""
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import reanalisis_1963_familias as b

real=pd.read_csv(b.R/'mejores_familias_con_regimenes_2026.csv')
cases=[('HML','2_empleo','prices_employment','prices_employment_interaction','prices'),
       ('HML','8_bolsa','prices_stock','prices_stock_interaction','prices'),
       ('Mom','5_dinero_credito','factor12_money','factor12_money_interaction','factor12')]
shifts=np.unique(np.linspace(24,450-24,200,dtype=int))
result={}
for factor,family,m2,m3,m1 in cases:
    ret=b.monthly[factor].to_numpy(float);y=(ret>.001).astype(int);yt=y[150:450]
    base_by_fold={};regime_by_fold={}
    recent=b.monthly[factor].rolling(12,min_periods=12).sum().shift(2).to_numpy(float)
    for st in b.starts:
        tr=np.arange(st-1);te=np.arange(st,st+60)
        z,_=b.prepare(tr,te)
        base_by_fold[st]=z[:,b.groups.index('7_precios')] if factor=='HML' else recent
        regime_by_fold[st]=z[:,b.groups.index(family)]
    def auc(name):
        g=real[(real.factor==factor)&(real.model==name)].sort_values('month')
        return roc_auc_score(g.label,g.p)
    base_auc=auc(m1);gains={'M2':auc(m2)-base_auc,'M3':auc(m3)-base_auc}
    shadow={name:[] for name in gains}
    for shift in shifts:
        pred={name:np.full(300,np.nan) for name in gains}
        for st in b.starts:
            tr=np.arange(st-1);te=np.arange(st,st+60)
            base=base_by_fold[st];r=np.roll(regime_by_fold[st],int(shift))
            inputs={'M2':np.column_stack([base,r]),
                    'M3':np.column_stack([base,r,base*r])}
            for name,x in inputs.items():
                model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
                pred[name][te-150]=model.fit(x[tr],y[tr]).predict_proba(x[te])[:,1]
        for name,q in pred.items():shadow[name].append(roc_auc_score(yt,q)-base_auc)
    key=factor+'_'+family
    result[key]={name:{'gain':float(gains[name]),'shadow_95':float(np.quantile(shadow[name],.95)),
                       'empirical_p':float((1+sum(s>=gains[name] for s in shadow[name]))/(1+len(shifts))),
                       'shadow_n':len(shifts)} for name in gains}
    print(key,result[key],flush=True)
(b.R/'sombras_mejores_familias_2026.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
