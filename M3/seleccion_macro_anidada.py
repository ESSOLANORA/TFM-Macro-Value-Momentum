"""Selección anidada cronológica de representaciones macro, solo 1999-2010."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
P=Path(__file__).resolve().parent;R=P/'resultados';macro=pd.read_csv(R/'fred_md_candidatos_todos_descubrimiento.csv');events=pd.read_csv(R/'eventos_triple_barrera.csv');cols=[c for c in macro if c!='month'];X=macro[cols].to_numpy(float);N=len(cols)
MODELS=['frecuencia','vol_sola','cuatro_pca2','pca4','pca8','l1_c003','l1_c01','l1_c03']
def predict(name,train,test,y,vol,four):
 if name=='frecuencia':return np.repeat(y[train].mean(),len(test)),[]
 active=np.flatnonzero(np.mean(np.isfinite(X[train]),axis=0)>=.8)
 x=np.column_stack([X[:,active],vol]);kmacro=len(active)
 if name=='vol_sola':
  m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=17));a=vol[:,None]
 elif name=='cuatro_pca2':
  m=make_pipeline(ColumnTransformer([('macro',make_pipeline(StandardScaler(),PCA(n_components=2)),[0,1,2,3]),('vol',StandardScaler(),[4])]),LogisticRegression(C=.1,max_iter=1000,random_state=17));a=four
 elif name.startswith('pca'):
  k=int(name[3:]);m=make_pipeline(ColumnTransformer([('macro',make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),PCA(n_components=k)),list(range(kmacro))),('vol',StandardScaler(),[kmacro])]),LogisticRegression(C=.1,max_iter=1000,random_state=17));a=x
 else:
  c={'l1_c003':.03,'l1_c01':.1,'l1_c03':.3}[name];m=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),LogisticRegression(l1_ratio=1,solver='liblinear',C=c,max_iter=1000,random_state=17));a=x
 m.fit(a[train],y[train]);selected=[]
 if name.startswith('l1'):selected=[(cols+['factor_vol12'])[i] for i,v in enumerate(m[-1].coef_[0]) if abs(v)>1e-7]
 return m.predict_proba(a[test])[:,1],selected
report={'periodo':'1999-10 a 2010-12','outer_test_starts':[75,90,105,120],'outer_test_len':15,'gap':1,'candidate_filter':'80% nonmissing recalculated within each train fold','inner_test_len':10,'models':MODELS,'factores':{}}
for factor in ['HML','Mom']:
 e=events[(events.factor==factor)&(events.month<'2011-01')].sort_values('month');y=e.label.to_numpy(int);vol=e.factor_vol12.to_numpy(float);four=e[['unemployment','inflation_yoy','fedfunds','credit_spread','factor_vol12']].to_numpy(float);outer=[]
 for start in report['outer_test_starts']:
  tr=np.arange(start-1);te=np.arange(start,start+15)
  inner=[(np.arange(s-1),np.arange(s,s+10)) for s in range(45,start-10,10)]
  means={}
  for name in MODELS:
   vals=[]
   for a,b in inner:
    try:p,_=predict(name,a,b,y,vol,four);vals.append(float(log_loss(y[b],p,labels=[0,1])))
    except ValueError:vals.append(float('inf'))
   means[name]=float(np.mean(vals))
  selected=min(MODELS,key=lambda n:(means[n],MODELS.index(n)))
  p,features=predict(selected,tr,te,y,vol,four);p0,_=predict('frecuencia',tr,te,y,vol,four)
  item={'outer_start':e.iloc[start].month,'selected':selected,'selected_features':features,'inner_scores':means,'outer_logloss':float(log_loss(y[te],p,labels=[0,1])),'baseline_logloss':float(log_loss(y[te],p0,labels=[0,1]))};outer.append(item);print(factor,item['outer_start'],selected,round(item['outer_logloss'],3),round(item['baseline_logloss'],3),features,flush=True)
 report['factores'][factor]={'outer':outer,'mean_selected':float(np.mean([x['outer_logloss'] for x in outer])),'mean_baseline':float(np.mean([x['baseline_logloss'] for x in outer]))}
(R/'seleccion_macro_anidada.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
