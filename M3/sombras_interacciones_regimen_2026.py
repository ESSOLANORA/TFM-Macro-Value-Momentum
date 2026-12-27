"""Sombras circulares para mejoras AUC M2/M3 sobre M1 en desarrollo."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import reanalisis_1963_familias as b

def model():
    return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
                         LogisticRegression(C=.1,max_iter=2000))

real=pd.read_csv(b.R/'interacciones_regimen_guia_2026_predicciones.csv')
shifts=np.unique(np.linspace(24,450-24,200,dtype=int))
res={}
for f in ('HML','Mom'):
    y=(b.monthly[f].to_numpy(float)>.001).astype(int)
    vol=b.vol[f].shift(2).to_numpy(float)
    recent=b.monthly[f].rolling(12,min_periods=12).sum().shift(2).to_numpy(float)
    base_by_fold={}
    for st in b.starts:
        tr=np.arange(st-1);te=np.arange(st,st+60)
        z,_=b.prepare(tr,te)
        base_by_fold[st]=z[:,b.groups.index('7_precios')] if f=='HML' else recent
    q1=real[(real.factor==f)&(real.model=='M1')].sort_values('month').p.to_numpy()
    q2=real[(real.factor==f)&(real.model=='M2')].sort_values('month').p.to_numpy()
    q3=real[(real.factor==f)&(real.model=='M3')].sort_values('month').p.to_numpy()
    target=y[150:450]
    auc1=roc_auc_score(target,q1)
    gains={'M2':roc_auc_score(target,q2)-auc1,'M3':roc_auc_score(target,q3)-auc1}
    shadows={'M2':[],'M3':[]}
    for shift in shifts:
        v=np.roll(vol,int(shift))
        pred={key:np.full(300,np.nan) for key in shadows}
        for st in b.starts:
            tr=np.arange(st-1);te=np.arange(st,st+60)
            base=base_by_fold[st]
            x={'M2':np.column_stack([base,v]),
               'M3':np.column_stack([base,v,base*v])}
            for name,a in x.items():
                pred[name][te-150]=model().fit(a[tr],y[tr]).predict_proba(a[te])[:,1]
        for name,q in pred.items():shadows[name].append(roc_auc_score(target,q)-auc1)
    res[f]={name:{'gain':float(gains[name]),
                  'shadow_95':float(np.quantile(shadows[name],.95)),
                  'empirical_p':float((1+sum(s>=gains[name] for s in shadows[name]))/(1+len(shifts))),
                  'shadow_n':len(shifts)} for name in shadows}
    print(f,res[f],flush=True)
(b.R/'sombras_interacciones_regimen_2026.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
