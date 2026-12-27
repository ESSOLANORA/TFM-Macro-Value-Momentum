"""Sensibilidad: reentrenamiento mensual expansivo con predictores PIT ya fijados.

Exploratorio: se decidió ejecutar tras inspeccionar el contraste congelado.
"""
import numpy as np
import pandas as pd
import contraste_vintages_2001_2026 as base

R=base.R
full=pd.concat([base.train,base.test])
out=[]
for factor in ('HML','Mom'):
    returns=base.monthly.loc[full.index,factor].to_numpy(float)/100
    labels=(returns>.001).astype(int)
    v=base.v.loc[full.index,factor].to_numpy(float)
    cpi=np.r_[base.train_cpi,base.test_cpi]
    for k,month in enumerate(base.testmonths):
        idx=len(base.trainmonths)+k
        tr=np.arange(idx-1) # deja fuera t-1; incluye hasta t-2
        te=full.iloc[[idx]]
        a,z,columns=base.prep(full.iloc[tr],te,base.cols)
        famtrain,famtest=base.family_pc(a,z,columns,base.groups)
        ptrain,ptest=base.family_pc(a,z,columns,['7_precios']) if all(any(base.meta.loc[c,'family']==g for c in columns) for g in ['7_precios']) else (None,None)
        va,vb=base.scale1(v[tr],v[idx:idx+1]);y=labels[tr]
        prob={'frequency':float(y.mean()),
              'all_families_vol':float(base.fit_predict(np.column_stack([famtrain,va]),np.column_stack([famtest,vb]),y)[0]),
              'vol_only':float(base.fit_predict(va,vb,y)[0])}
        if factor=='HML':
            prob['prices_only']=float(base.fit_predict(ptrain,ptest,y)[0])
            prob['prices_vol']=float(base.fit_predict(np.column_stack([ptrain,va]),np.column_stack([ptest,vb]),y)[0])
            ca,cb=base.scale1(cpi[tr],cpi[idx:idx+1]);prob['cpi_yoy']=float(base.fit_predict(ca,cb,y)[0])
        med=np.nanmedian(v[tr]);volpos=float(np.clip(med/max(v[idx],1e-6),0,1))
        for name,p in prob.items():out.append({'factor':factor,'month':month,'model':name,'p':p,'label':int(labels[idx]),'return':float(returns[idx]),'vol_scaled_position_cap1':volpos})
        if k%60==0:print(factor,month,flush=True)
pd.DataFrame(out).to_csv(R/'contraste_expansivo_2001_2026_predicciones.csv',index=False)
print('saved',len(out),flush=True)
