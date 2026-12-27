"""Prueba anidada de cada serie FRED-MD por separado, solo descubrimiento."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
P=Path(__file__).resolve().parent;R=P/'resultados';df=pd.read_csv(R/'fred_md_candidatos_todos_descubrimiento.csv');names=[x for x in df if x!='month'];X=df[names].to_numpy(float);events=pd.read_csv(R/'eventos_triple_barrera.csv')
def score_feature(j,train,test,y,vol):
 a=np.column_stack([X[:,j],vol]);model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),LogisticRegression(C=.1,max_iter=500,random_state=17));model.fit(a[train],y[train]);p=model.predict_proba(a[test])[:,1];return float(log_loss(y[test],p,labels=[0,1]))
report={'method':'nested single-series search; 80% coverage within each inner train; volatility controlled','outer_starts':[75,90,105,120],'test_len':15,'gap':1,'factors':{}}
for factor in ('HML','Mom'):
 e=events[(events.factor==factor)&(events.month<'2011-01')].sort_values('month');y=e.label.to_numpy(int);vol=e.factor_vol12.to_numpy(float);rows=[]
 for start in report['outer_starts']:
  tr=np.arange(start-1);te=np.arange(start,start+15);inner=[(np.arange(s-1),np.arange(s,s+10)) for s in range(45,start-10,10)]
  ranks=[]
  for j,name in enumerate(names):
   if not all(np.mean(np.isfinite(X[a,j]))>=.8 for a,b in inner):continue
   vals=[score_feature(j,a,b,y,vol) for a,b in inner];ranks.append((float(np.mean(vals)),name,j))
  ranks.sort();best=ranks[0];outer=score_feature(best[2],tr,te,y,vol);baseline=float(log_loss(y[te],np.repeat(y[tr].mean(),len(te)),labels=[0,1]));row={'test_start':e.iloc[start].month,'selected_series':best[1],'inner_logloss':best[0],'outer_logloss':outer,'baseline_logloss':baseline,'n_candidates':len(ranks)};rows.append(row);print(factor,row,flush=True)
 report['factors'][factor]={'outer':rows,'mean_selected':float(np.mean([r['outer_logloss'] for r in rows])),'mean_baseline':float(np.mean([r['baseline_logloss'] for r in rows]))}
(R/'seleccion_univariada_anidada.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
