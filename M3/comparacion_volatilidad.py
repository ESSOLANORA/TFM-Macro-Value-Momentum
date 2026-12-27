"""Ablación de volatilidad dentro de 1999-2010 para responder al tutor."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from sklearn.metrics import log_loss,roc_auc_score
P=Path(__file__).resolve().parent;R=P/'resultados';macro=pd.read_csv(R/'fred_md_candidatos_todos_descubrimiento.csv');X=macro.drop(columns='month').to_numpy(float);panel=pd.read_csv(R/'panel_punto_en_tiempo.csv');vdf=pd.read_csv(R/'volatilidad_diaria_tminus2.csv');cost=.001;starts=(60,75,90,105,120)
def gbm():return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),LGBMClassifier(n_estimators=30,num_leaves=3,max_depth=2,min_child_samples=15,learning_rate=.05,reg_lambda=1,verbosity=-1,n_jobs=1,random_state=17))
report={'period':'1999-10 a 2010-12','fold_starts':starts,'test_months_per_fold':15,'factor':{}}
for f in ('HML','Mom'):
 d=panel[(panel.factor==f)&(panel.month<'2011-01')].sort_values('month');vol=d[['month']].merge(vdf[vdf.factor==f][['month','realized_monthly_vol_pct']],on='month',validate='one_to_one').realized_monthly_vol_pct.to_numpy(float);ret=d.outcome.to_numpy(float);y=(ret>cost).astype(int);pred={k:[] for k in ('frecuencia','vol_logit','macro_gbm','macro_vol_gbm')};truth=[]
 for start in starts:
  tr=np.arange(start-1);te=np.arange(start,start+15);active=np.flatnonzero(np.mean(np.isfinite(X[tr]),axis=0)>=.8);mX=X[:,active];truth.extend(y[te]);pred['frecuencia'].extend(np.repeat(y[tr].mean(),len(te)))
  m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=17));m.fit(vol[tr,None],y[tr]);pred['vol_logit'].extend(m.predict_proba(vol[te,None])[:,1])
  m=gbm();m.fit(mX[tr],y[tr]);pred['macro_gbm'].extend(m.predict_proba(mX[te])[:,1])
  both=np.column_stack([mX,vol]);m=gbm();m.fit(both[tr],y[tr]);pred['macro_vol_gbm'].extend(m.predict_proba(both[te])[:,1])
 out={}
 for name,p in pred.items():out[name]={'logloss':float(log_loss(truth,p,labels=[0,1])),'auc':float(roc_auc_score(truth,p)),'exposure_rate':float(np.mean(np.array(p)>=.5))}
 q=np.nanquantile(vol,[1/3,2/3]);ter=[]
 for i,(lo,hi) in enumerate(((-np.inf,q[0]),(q[0],q[1]),(q[1],np.inf))):
  mask=(vol>lo)&(vol<=hi);r=ret[mask];ter.append({'tercile':i+1,'n':int(mask.sum()),'mean_monthly_pct':float(100*r.mean()),'sharpe_gross':float(np.sqrt(12)*r.mean()/r.std(ddof=1))})
 report['factor'][f]={'models':out,'terciles_in_sample':ter};print(f,out,'terciles',ter,flush=True)
(R/'ablacion_volatilidad_profesor.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
