"""BAA menos AAA como régimen secundario, mismo calendario walk-forward."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss
import reanalisis_1963_familias as b

spread=(pd.to_numeric(b.raw['BAA'],errors='coerce')-pd.to_numeric(b.raw['AAA'],errors='coerce'))
spread=spread.shift(1).rolling(3,min_periods=1).mean().reindex(b.months).to_numpy(float)
rows=[]
for f in ('HML','Mom'):
    r=b.monthly[f].to_numpy(float);y=(r>.001).astype(int)
    recent=b.monthly[f].rolling(12,min_periods=12).sum().shift(2).to_numpy(float)
    for st in b.starts:
        tr=np.arange(st-1);te=np.arange(st,st+60)
        z,_=b.prepare(tr,te)
        base=z[:,b.groups.index('7_precios')] if f=='HML' else recent
        a={'M1':base[:,None], 'M2':np.column_stack([base,spread]),
           'M3':np.column_stack([base,spread,base*spread])}
        for name,x in a.items():
            m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
            q=m.fit(x[tr],y[tr]).predict_proba(x[te])[:,1]
            for i,p in zip(te,q):rows.append((f,st,name,b.months[i],p,y[i],r[i]))
d=pd.DataFrame(rows,columns=['factor','fold_start','model','month','p','label','return'])
d.to_csv(b.R/'diferencial_credito_regimen_2026.csv',index=False)
for (f,name),g in d.groupby(['factor','model']):
    print(f,name,'auc',round(roc_auc_score(g.label,g.p),3),
          'loss',round(log_loss(g.label,g.p),3),
          'folds',[round(roc_auc_score(x.label,x.p),3) for _,x in g.groupby('fold_start')],flush=True)
