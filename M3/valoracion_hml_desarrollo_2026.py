"""Diferencial BE/ME value-growth de carteras French, solo desarrollo 1963-2000."""
import zipfile
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss
import reanalisis_1963_familias as b

with zipfile.ZipFile(b.P/'datos/french6_portfolios_2x3_2026.zip') as z:
    lines=z.read(z.namelist()[0]).decode('latin1').splitlines()
header=next(i for i,s in enumerate(lines) if 'Value Weight Average of BE/ME Calculated' in s)
head=next(i for i in range(header+1,len(lines)) if lines[i].startswith(',SMALL LoBM'))
names=[v.strip() for v in lines[head].split(',')][1:]
rows=[]
for s in lines[head+1:]:
    v=[x.strip() for x in s.split(',')]
    if len(v)!=7 or len(v[0])!=6 or not v[0].isdigit():break
    rows.append(v)
bm=pd.DataFrame(rows,columns=['yyyymm']+names).set_index('yyyymm')
bm.index=bm.index.str[:4]+'-'+bm.index.str[4:]
bm=bm.apply(pd.to_numeric,errors='coerce').replace([-99.99,-999],np.nan)
spread=(np.log(bm['SMALL HiBM']/bm['SMALL LoBM'])+
        np.log(bm['BIG HiBM']/bm['BIG LoBM']))/2
valuation=spread.shift(1).reindex(b.months).to_numpy(float)
assert np.isfinite(valuation).sum()>=449
pd.DataFrame({'month':b.months,'value_growth_log_bm_spread_lag1':valuation}).to_csv(b.R/'valoracion_hml_senal_1963_2000.csv',index=False)
ret=b.monthly.HML.to_numpy(float);y=(ret>.001).astype(int)
out=[]
for st in b.starts:
    tr=np.arange(st-1);te=np.arange(st,st+60)
    z,_=b.prepare(tr,te);prices=z[:,b.groups.index('7_precios')]
    inputs={'valoracion_sola':valuation[:,None],
            'precios':prices[:,None],
            'precios_valoracion':np.column_stack([prices,valuation]),
            'precios_valoracion_interaccion':np.column_stack([prices,valuation,prices*valuation])}
    for name,x in inputs.items():
        m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
        q=m.fit(x[tr],y[tr]).predict_proba(x[te])[:,1]
        for i,p in zip(te,q):out.append((name,st,b.months[i],p,y[i],ret[i]))
d=pd.DataFrame(out,columns=['model','fold_start','month','p','label','return'])
d.to_csv(b.R/'valoracion_hml_desarrollo_2026_predicciones.csv',index=False)
for name,g in d.groupby('model'):
    g=g.sort_values('month');pos=(g.p>=.5).astype(float)
    strat=pos*g['return']-.001*pos.diff().abs().fillna(0)
    sh=float(np.sqrt(12)*strat.mean()/strat.std(ddof=1))
    print(name,'AUC',round(roc_auc_score(g.label,g.p),4),'loss',round(log_loss(g.label,g.p),4),
          'Sharpe',round(sh,3),'folds',[round(roc_auc_score(x.label,x.p),3) for _,x in g.groupby('fold_start')],flush=True)
