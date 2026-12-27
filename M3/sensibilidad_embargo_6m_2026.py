"""Sensibilidad a seis meses de separación antes de cada bloque de prueba."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import reanalisis_1963_familias as b

rows=[]
for f in ('HML','Mom'):
    r=b.monthly[f].to_numpy(float);y=(r>.001).astype(int)
    recent=b.monthly[f].rolling(12,min_periods=12).sum().shift(2).to_numpy(float)
    vol=b.vol[f].shift(2).to_numpy(float)
    for st in b.starts:
        tr=np.arange(st-6);te=np.arange(st,st+60)
        z,_=b.prepare(tr,te)
        base=z[:,b.groups.index('7_precios')] if f=='HML' else recent
        X={'M1':base[:,None], 'M2':np.column_stack([base,vol]),
           'M3':np.column_stack([base,vol,base*vol])}
        for name,a in X.items():
            m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
            p=m.fit(a[tr],y[tr]).predict_proba(a[te])[:,1]
            for i,q in zip(te,p):rows.append((f,st,name,b.months[i],q,y[i],r[i]))
d=pd.DataFrame(rows,columns=['factor','fold_start','model','month','p','label','return'])
d.to_csv(b.R/'sensibilidad_embargo_6m_2026.csv',index=False)
for (f,name),x in d.groupby(['factor','model']):
    print(f,name,'AUC',round(roc_auc_score(x.label,x.p),3),
          'loss',round(log_loss(x.label,x.p),3),flush=True)
