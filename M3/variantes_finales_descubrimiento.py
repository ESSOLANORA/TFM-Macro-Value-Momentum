"""Últimas variantes interpretables del protocolo, 1963-2000 walk-forward."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,log_loss
import reanalisis_1963_familias as b

P=b.P;R=b.R;months=b.months
def feature(series):return pd.to_numeric(b.raw[series],errors='coerce').pct_change(12,fill_method=None).shift(2).reindex(months).to_numpy(float)
cpi=feature('CPIAUCSL');ppi=feature('PPICMM')
rows=[]
for f in ('HML','Mom'):
    ret=b.monthly[f].to_numpy(float);y=(ret>.001).astype(int)
    vv=b.vol[f].shift(2).to_numpy(float)
    factor12=b.monthly[f].rolling(12,min_periods=12).sum().shift(2).to_numpy(float)
    preds={name:np.full(len(y),np.nan) for name in ('cpi_yoy','ppi_yoy','cpi_ppi_yoy','financial_families','financial_families_vol','factor12','factor12_vol')}
    vscale=np.full(len(y),np.nan)
    for st in b.starts:
        tr=np.arange(st-1);te=np.arange(st,st+60)
        z,_=b.prepare(tr,te)
        inputs={'cpi_yoy':cpi[:,None],'ppi_yoy':ppi[:,None],'cpi_ppi_yoy':np.column_stack([cpi,ppi]),
                'financial_families':z[:,[5,7]],'financial_families_vol':np.column_stack([z[:,[5,7]],vv]),
                'factor12':factor12[:,None],'factor12_vol':np.column_stack([factor12,vv])}
        for name,a in inputs.items():
            model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
            model.fit(a[tr],y[tr]);preds[name][te]=model.predict_proba(a[te])[:,1]
        vm=np.nanmedian(vv[tr]);vscale[te]=np.clip(vm/np.maximum(vv[te],1e-6),0,1)
    ix=np.arange(150,450)
    for name,p in preds.items():
        q=p[ix];pos=(q>=.5).astype(float);strategy=pos*ret[ix]
        sharpe=lambda x:float(np.sqrt(12)*x.mean()/x.std(ddof=1)) if x.std(ddof=1)>0 else None
        print(f,name,roc_auc_score(y[ix],q),log_loss(y[ix],q),sharpe(strategy),flush=True)
        for j in ix:rows.append({'factor':f,'month':months[j],'model':name,'p':float(p[j]),'label':int(y[j]),'return':float(ret[j])})
    v=vscale[ix];r=ret[ix]
    print(f,'volscale_cap1_gross_sharpe',float(np.sqrt(12)*(v*r).mean()/(v*r).std(ddof=1)),flush=True)
pd.DataFrame(rows).to_csv(R/'variantes_finales_descubrimiento_predicciones.csv',index=False)
