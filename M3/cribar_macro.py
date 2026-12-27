"""Audita todo FRED-MD disponible en vintages t-2 y selecciona sin tocar 2011+."""
import io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import log_loss
from analisis_pec3 import vintages
P=Path(__file__).resolve().parent; OUT=P/'resultados'; refs=vintages()
base=pd.read_csv(OUT/'eventos_triple_barrera.csv'); months=sorted(base.month.unique()); months=[m for m in months if m<'2011-01']
def read(ref):
 path,member=ref
 with zipfile.ZipFile(path) as z: raw=z.read(member)
 df=pd.read_csv(io.BytesIO(raw),low_memory=False) if member else pd.read_csv(path,low_memory=False)
 codes=df.iloc[0].drop('sasdate').apply(pd.to_numeric,errors='coerce')
 df=df[df.sasdate.astype(str).str.match(r'^\d{1,2}/\d{1,2}/\d{4}$')].copy()
 df['period']=pd.to_datetime(df.sasdate,format='%m/%d/%Y').dt.to_period('M');df=df.set_index('period').drop(columns='sasdate').apply(pd.to_numeric,errors='coerce')
 return df,codes
def transform(s,c):
 if c in (4,5,6):s=np.log(s.where(s>0))
 if c in (2,5):s=s.diff()
 elif c in (3,6):s=s.diff().diff()
 elif c==7:s=s.pct_change(fill_method=None).diff()
 return s
rows=[];code_map={}
for m in months:
 snapshot=pd.Period(m,freq='M')-2;df,codes=read(refs[snapshot]);df=df.loc[df.index<=snapshot]
 item={'month':m}
 for col in df.columns:
  c=codes.get(col,np.nan)
  if pd.isna(c):continue
  code_map.setdefault(col,int(c))
  t=transform(df[col],int(c)).dropna()
  item[col]=float(t.iloc[-1]) if len(t) and t.index[-1]>=snapshot-3 else np.nan
 rows.append(item)
frame=pd.DataFrame(rows).set_index('month').replace([np.inf,-np.inf],np.nan)
# Solo columnas presentes con al menos 80% de cobertura en descubrimiento.
frame.to_csv(OUT/'fred_md_candidatos_todos_descubrimiento.csv')
coverage=frame.notna().mean(); cols=sorted(coverage[coverage>=.8].index)
frame=frame[cols];frame.to_csv(OUT/'fred_md_candidatos_descubrimiento.csv')
# 5 ventanas de origen creciente; 1 mes de separación; 15 meses de prueba.
folds=[(np.arange(0,start-1),np.arange(start,start+15)) for start in (60,75,90,105,120)]
folds=[(a,b) for a,b in folds if b[-1]<len(frame)]
results={'n_series_primer_vintage':len(read(refs[pd.Period('1999-08')])[1]),'n_candidatas_cobertura_80':len(cols),'n_meses':len(frame),'folds':len(folds),'metric':'log_loss','factores':{}}
for factor in ('HML','Mom'):
 y=base[(base.factor==factor)&(base.month<'2011-01')].sort_values('month').label.to_numpy(int)
 assert len(y)==len(frame)
 vol=base[(base.factor==factor)&(base.month<'2011-01')].sort_values('month').factor_vol12.to_numpy(float)
 x=np.column_stack([frame.to_numpy(float),vol]);scores={k:[] for k in ('frecuencia','vol_sola','cuatro_pca2','pca4','pca8','l1')};selection=[]
 for tr,te in folds:
  p=np.repeat(y[tr].mean(),len(te));scores['frecuencia'].append(float(log_loss(y[te],p,labels=[0,1])))
  model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=17))
  model.fit(vol[tr,None],y[tr]);p=model.predict_proba(vol[te,None])[:,1];scores['vol_sola'].append(float(log_loss(y[te],p,labels=[0,1])))
  four=base[(base.factor==factor)&(base.month<'2011-01')].sort_values('month')[['unemployment','inflation_yoy','fedfunds','credit_spread','factor_vol12']].to_numpy(float)
  model=make_pipeline(ColumnTransformer([('macro',make_pipeline(StandardScaler(),PCA(n_components=2)),[0,1,2,3]),('vol',StandardScaler(),[4])]),LogisticRegression(C=.1,max_iter=1000,random_state=17))
  model.fit(four[tr],y[tr]);p=model.predict_proba(four[te])[:,1];scores['cuatro_pca2'].append(float(log_loss(y[te],p,labels=[0,1])))
  for n in (4,8):
   model=make_pipeline(ColumnTransformer([('macro',make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),PCA(n_components=n)),list(range(len(cols)))),('vol',StandardScaler(),[len(cols)])]),LogisticRegression(C=.1,max_iter=1000,random_state=17))
   model.fit(x[tr],y[tr]);p=model.predict_proba(x[te])[:,1];scores[f'pca{n}'].append(float(log_loss(y[te],p,labels=[0,1])))
  model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),LogisticRegression(l1_ratio=1,solver='liblinear',C=.1,max_iter=1000,random_state=17))
  model.fit(x[tr],y[tr]);p=model.predict_proba(x[te])[:,1];scores['l1'].append(float(log_loss(y[te],p,labels=[0,1])))
  chosen=[(cols+['factor_vol12'])[i] for i,v in enumerate(model[-1].coef_[0]) if abs(v)>1e-7];selection.append(chosen)
  print(factor,len(tr),len(te),{k:round(v[-1],3) for k,v in scores.items()},chosen,flush=True)
 freq={c:sum(c in sel for sel in selection) for c in cols+['factor_vol12']};freq={k:v for k,v in freq.items() if v}
 results['factores'][factor]={'scores':scores,'mean':{k:float(np.mean(v)) for k,v in scores.items()},'l1_selection_frequency':dict(sorted(freq.items(),key=lambda kv:-kv[1]))}
(OUT/'cribado_macro_descubrimiento.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({f:v['mean'] for f,v in results['factores'].items()},indent=2))
