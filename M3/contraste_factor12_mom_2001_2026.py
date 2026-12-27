"""Contraste exploratorio de retorno previo del factor Mom y volatilidad."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
P=Path(__file__).resolve().parent;R=P/'resultados';ROOT=P.parent
ff=pd.read_csv(ROOT/'exploracion_datos_tfm/datos/factors/processed/ff5_monthly.csv')
mom=pd.read_csv(ROOT/'exploracion_datos_tfm/datos/factors/processed/mom_monthly.csv')
f=ff[['date','HML']].merge(mom[['date','Mom']],on='date').set_index('date').loc['1963-07':'2026-08']
months=f.index;ret=f.Mom.to_numpy(float)/100;y=(ret>.001).astype(int)
prior12=pd.Series(ret,index=months).rolling(12,min_periods=12).sum().shift(2).to_numpy(float)
daily=pd.read_csv(P/'datos/factores_diarios/factores_diarios_comunes.csv').sort_values('date')
vol=daily.Mom.rolling(252,min_periods=126).std()*np.sqrt(21)
v=pd.DataFrame({'month':daily.month,'vol':vol}).groupby('month').vol.last().reindex(months).shift(2).to_numpy(float)
X={'prior12':prior12[:,None],
   'prior12_vol':np.column_stack([prior12,v]),
   'prior12_vol_interaction':np.column_stack([prior12,v,prior12*v]),
   'vol_only':v[:,None]}
split=np.flatnonzero(months=='2001-01')[0]
out=[]
def model():return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
for name,a in X.items():
    frozen=model().fit(a[:split],y[:split])
    p_frozen=frozen.predict_proba(a[split:])[:,1]
    p_exp=[]
    for idx in range(split,len(y)):
        tr=np.arange(idx-1) # hasta t-2
        p_exp.append(float(model().fit(a[tr],y[tr]).predict_proba(a[idx:idx+1])[0,1]))
    for method,probs in [('frozen',p_frozen),('expanding',p_exp)]:
        for j,p in enumerate(probs,split):out.append({'factor':'Mom','month':months[j],'model':name,'method':method,'p':float(p),'label':int(y[j]),'return':float(ret[j])})
    print(name,'done',flush=True)
pd.DataFrame(out).to_csv(R/'contraste_factor12_mom_2001_2026.csv',index=False)
