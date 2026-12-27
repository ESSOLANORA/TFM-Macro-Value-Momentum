"""Diagnóstico 2.B mensual de descubrimiento, sin leer la reserva 2011+."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from sklearn.metrics import log_loss,roc_auc_score
P=Path(__file__).resolve().parent;R=P/'resultados'; COST=.001
macro=pd.read_csv(R/'fred_md_candidatos_todos_descubrimiento.csv'); names=[x for x in macro if x!='month'];X=macro[names].to_numpy(float);panel=pd.read_csv(R/'panel_punto_en_tiempo.csv');daily_vol=pd.read_csv(R/'volatilidad_diaria_tminus2.csv');assert all(m<'2011-01' for m in macro.month)
fold_starts=[60,75,90,105,120];models=['frecuencia','pca1','pca2','pca2_l2','gbm']
def fit_predict(name,tr,te,y,vol,X):
 if name=='frecuencia':return np.repeat(y[tr].mean(),len(te))
 eligible=np.flatnonzero(np.mean(np.isfinite(X[tr]),axis=0)>=.8);a=np.column_stack([X[:,eligible],vol]);n=len(eligible)
 if name.startswith('pca'):
  k=1 if name=='pca1' else 2;reg=.1 if name=='pca2_l2' else 1e6
  model=make_pipeline(ColumnTransformer([('macro',make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),PCA(n_components=k)),list(range(n))),('vol',StandardScaler(),[n])]),LogisticRegression(C=reg,max_iter=1000,random_state=17))
 else:
  model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),LGBMClassifier(n_estimators=30,num_leaves=3,max_depth=2,min_child_samples=15,learning_rate=.05,reg_lambda=1,verbosity=-1,n_jobs=1,random_state=17))
 model.fit(a[tr],y[tr]);return model.predict_proba(a[te])[:,1]
def sharpe(r):
 r=np.asarray(r,float);v=r.std(ddof=1);return float(np.sqrt(12)*r.mean()/v) if v else None
monthly_rows=[]
report={'scope':'descubrimiento 1999-10 a 2010-12 exclusivamente','cost_per_entry_fraction':COST,'fold_starts':fold_starts,'fold_test_months':15,'purge_months':1,'factors':{}}
for factor in ('HML','Mom'):
 d=panel[(panel.factor==factor)&(panel.month<'2011-01')].sort_values('month');assert d.month.tolist()==macro.month.tolist();ret=d.outcome.to_numpy(float);vol=d[['month']].merge(daily_vol[daily_vol.factor==factor][['month','realized_monthly_vol_pct']],on='month',validate='one_to_one').realized_monthly_vol_pct.to_numpy(float);y=(ret>COST).astype(int);pred={m:np.full(len(d),np.nan) for m in models};vol_pos=np.full(len(d),np.nan)
 for start in fold_starts:
  tr=np.arange(start-1);te=np.arange(start,start+15)
  for m in models:pred[m][te]=fit_predict(m,tr,te,y,vol,X)
  print(factor,start,flush=True)
  target=np.median(vol[tr]);vol_pos[te]=np.clip(target/vol[te],0,2)
 test=np.flatnonzero(np.isfinite(pred['frecuencia']));p0=pred['frecuencia'][test];rows={}
 for m in models:
  p=np.clip(pred[m][test],1e-6,1-1e-6);rows[m]={'logloss':float(log_loss(y[test],p,labels=[0,1])),'auc':float(roc_auc_score(y[test],p))}
  if m!='frecuencia':rows[m]['delta_logloss_vs_freq']=rows[m]['logloss']-rows['frecuencia']['logloss']
 for idx in test:
  for model_name in models:
   probability=float(pred[model_name][idx]);position=float(probability>=.5);monthly_rows.append({'factor':factor,'month':d.iloc[idx].month,'model':model_name,'probability':probability,'label':int(y[idx]),'factor_return':float(ret[idx]),'position':position,'gross_return':position*float(ret[idx]),'net_return_10pb':position*(float(ret[idx])-COST),'vol_scaled_position':float(vol_pos[idx])})
 baseline=ret[test];vscaled=vol_pos[test]*baseline;econ={'factor_constante':{'sharpe_bruto':sharpe(baseline),'sharpe_neto_10pb':sharpe(baseline-COST),'media_mensual':float(baseline.mean())},'factor_escalado_vol':{'sharpe_bruto':sharpe(vscaled),'sharpe_neto_10pb':sharpe(vscaled-COST*vol_pos[test]),'media_mensual':float(vscaled.mean()),'exposicion_media':float(vol_pos[test].mean())}}
 for m in models:
  pos=(pred[m][test]>=.5).astype(float);r=pos*baseline;econ[m]={'sharpe_bruto':sharpe(r),'sharpe_neto_10pb':sharpe(r-COST*pos),'media_mensual':float(r.mean()),'exposicion_media':float(pos.mean())}
 report['factors'][factor]={'n_total':len(d),'n_oos':len(test),'positive_rate_oos':float(y[test].mean()),'models':rows,'economics_gross':econ}
 print(factor,rows,flush=True)
pd.DataFrame(monthly_rows).to_csv(R/'predicciones_mensuales_anexo_2b.csv',index=False)
(R/'protocolo_anexo_2b_descubrimiento.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')

