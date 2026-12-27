"""Sombras circulares para GBM mensual 2.B, solo descubrimiento."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss,roc_auc_score
from lightgbm import LGBMClassifier
P=Path(__file__).resolve().parent;R=P/'resultados';macro=pd.read_csv(R/'fred_md_candidatos_todos_descubrimiento.csv');X=macro.drop(columns='month').to_numpy(float);panel=pd.read_csv(R/'panel_punto_en_tiempo.csv');daily_vol=pd.read_csv(R/'volatilidad_diaria_tminus2.csv');starts=[60,75,90,105,120];cost=.001
def evaluate(X,y,vol):
 probs=[];truth=[]
 for start in starts:
  tr=np.arange(start-1);te=np.arange(start,start+15);active=np.flatnonzero(np.mean(np.isfinite(X[tr]),axis=0)>=.8);a=np.column_stack([X[:,active],vol]);m=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),LGBMClassifier(n_estimators=30,num_leaves=3,max_depth=2,min_child_samples=15,learning_rate=.05,reg_lambda=1,verbosity=-1,n_jobs=1,random_state=17));m.fit(a[tr],y[tr]);probs.extend(m.predict_proba(a[te])[:,1]);truth.extend(y[te])
 return float(log_loss(truth,probs,labels=[0,1])),float(roc_auc_score(truth,probs))
report={'shifts':'all unique circular lags 24 through n-24, excluding zero','minimum_shift_months':24,'factors':{}}
for factor in ('HML','Mom'):
 d=panel[(panel.factor==factor)&(panel.month<'2011-01')].sort_values('month');y=(d.outcome.to_numpy(float)>cost).astype(int);vol=d[['month']].merge(daily_vol[daily_vol.factor==factor][['month','realized_monthly_vol_pct']],on='month',validate='one_to_one').realized_monthly_vol_pct.to_numpy(float);real=evaluate(X,y,vol);null=[]
 for lag in range(24,len(X)-23):
  null.append({'lag':lag,'logloss':evaluate(np.roll(X,lag,axis=0),y,vol)[0]})
 values=np.array([z['logloss'] for z in null]);p=(1+np.sum(values<=real[0]))/(len(values)+1);report['factors'][factor]={'real_logloss':real[0],'real_auc':real[1],'n_shadows':len(null),'null_median_logloss':float(np.median(values)),'null_5pct_logloss':float(np.quantile(values,.05)),'empirical_p_lower_better':float(p),'shadows':null};print(factor,real,'p',p,'n',len(null),flush=True)
(R/'sombras_circulares_gbm_mensual.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
