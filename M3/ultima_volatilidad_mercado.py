"""Última familia de variables a priori de la guía: volatilidad diaria del mercado."""
import io,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss
P=Path(__file__).resolve().parent;R=P/'resultados';ROOT=P.parent
with zipfile.ZipFile(P/'datos/factores_diarios/ff5_daily.zip') as z:lines=z.read(z.namelist()[0]).decode('latin1').splitlines()
header=next(i for i,s in enumerate(lines) if s.strip().startswith(',') and 'Mkt-RF' in s.split(','))
body=[]
for line in lines[header+1:]:
    first=line.split(',',1)[0].strip()
    if len(first)!=8 or not first.isdigit():break
    body.append(line)
market=pd.read_csv(io.StringIO('date'+lines[header]+'\n'+'\n'.join(body)))[['date','Mkt-RF']]
market['date']=pd.to_datetime(market.date.astype(str),format='%Y%m%d');market['Mkt-RF']=pd.to_numeric(market['Mkt-RF'],errors='coerce')
market=market[market['Mkt-RF']>-90].sort_values('date')
market['month']=market.date.dt.to_period('M').astype(str)
market_vol=market['Mkt-RF'].rolling(252,min_periods=126).std()*np.sqrt(21)
market_month=pd.DataFrame({'month':market.month,'vol':market_vol}).groupby('month').vol.last().shift(2)
daily=pd.read_csv(P/'datos/factores_diarios/factores_diarios_comunes.csv').sort_values('date')
own={}
for f in ('HML','Mom'):
    v=daily[f].rolling(252,min_periods=126).std()*np.sqrt(21)
    own[f]=pd.DataFrame({'month':daily.month,'vol':v}).groupby('month').vol.last().shift(2)
ff=pd.read_csv(ROOT/'exploracion_datos_tfm/datos/factors/processed/ff5_monthly.csv')
mom=pd.read_csv(ROOT/'exploracion_datos_tfm/datos/factors/processed/mom_monthly.csv')
monthly=ff[['date','HML']].merge(mom[['date','Mom']],on='date').set_index('date').loc['1963-07':'2026-08']
months=monthly.index;split=np.flatnonzero(months=='2001-01')[0]
market_monthly=ff.set_index('date').reindex(months)
market_return=(market_monthly['Mkt-RF']+market_monthly['RF'])/100
bear=(market_return.rolling(24,min_periods=24).sum().shift(2)<0).astype(float).to_numpy()
def model():return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
rows=[]
for f in ('HML','Mom'):
    ret=monthly[f].to_numpy(float)/100;y=(ret>.001).astype(int)
    v1=own[f].reindex(months).to_numpy(float);v2=market_month.reindex(months).to_numpy(float)
    trailing=pd.Series(ret,index=months).rolling(12,min_periods=12).sum().shift(2).to_numpy(float)
    features={'market_vol':v2[:,None],'own_market_vol':np.column_stack([v1,v2]),
              'market_vol_factor12':np.column_stack([v2,trailing]),
              'own_market_vol_factor12':np.column_stack([v1,v2,trailing])}
    if f=='Mom':
        bear_vol=bear*v2
        features['bear_vol_factor12']=np.column_stack([trailing,bear_vol])
        features['bear_vol_factor12_interaction']=np.column_stack([trailing,bear_vol,trailing*bear_vol])
    for name,X in features.items():
        p=np.full(len(y),np.nan)
        for st in (150,210,270,330,390):
            tr=np.arange(st-1);te=np.arange(st,st+60)
            p[te]=model().fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
        ix=np.arange(150,450)
        print(f,'dev',name,'auc',round(roc_auc_score(y[ix],p[ix]),3),'loss',round(log_loss(y[ix],p[ix]),3),flush=True)
        for j in ix:rows.append({'factor':f,'month':months[j],'method':'development','model':name,'p':float(p[j]),'label':int(y[j]),'return':float(ret[j])})
        frozen=model().fit(X[:split],y[:split]);pf=frozen.predict_proba(X[split:])[:,1]
        pe=[]
        for idx in range(split,len(y)):
            tr=np.arange(idx-1);pe.append(float(model().fit(X[tr],y[tr]).predict_proba(X[idx:idx+1])[0,1]))
        for method,q in [('frozen',pf),('expanding',pe)]:
            for j,pred in enumerate(q,split):rows.append({'factor':f,'month':months[j],'method':method,'model':name,'p':float(pred),'label':int(y[j]),'return':float(ret[j])})
        print(f,'external',name,'frozen_auc',round(roc_auc_score(y[split:],pf),3),'exp_auc',round(roc_auc_score(y[split:],pe),3),flush=True)
pd.DataFrame(rows).to_csv(R/'ultima_volatilidad_mercado.csv',index=False)
