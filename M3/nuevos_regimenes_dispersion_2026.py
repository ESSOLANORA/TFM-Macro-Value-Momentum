"""Amplitud y dispersión de 49 industrias, solo desarrollo 1963-2000.

Cada señal en el mes objetivo t usa únicamente las industrias observadas hasta t-1.
No accede a las etiquetas ni a las predicciones de 2001-2026.
"""
import io,zipfile
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss
import reanalisis_1963_familias as b

with zipfile.ZipFile(b.P/'datos/french49_industries.zip') as z:
    lines=z.read(z.namelist()[0]).decode('latin1').splitlines()
header=next(i for i,s in enumerate(lines) if 'Average Value Weighted Returns -- Monthly' in s)
names=[s.strip() for s in lines[header+1].split(',')][1:]
records=[]
for s in lines[header+2:]:
    parts=[v.strip() for v in s.split(',')]
    if len(parts)!=50 or len(parts[0])!=6 or not parts[0].isdigit():break
    records.append(parts)
industries=pd.DataFrame(records,columns=['yyyymm']+names).set_index('yyyymm')
industries.index=industries.index.str[:4]+'-'+industries.index.str[4:]
industries=industries.apply(pd.to_numeric,errors='coerce').replace([-99.99,-999],np.nan)/100
I=industries.loc['1963-07':'2000-12']
assert I.shape[1]==49 and len(I)==450,(I.shape,I.index.min(),I.index.max())
valid=I.notna().sum(axis=1)
assert valid.min()>=40,valid.min()
signals=pd.DataFrame(index=I.index)
signals['breadth']=(I.gt(0).sum(axis=1)/valid).shift(1).rolling(3,min_periods=1).mean()
signals['dispersion']=I.std(axis=1).shift(1).rolling(3,min_periods=1).mean()
signals.to_csv(b.R/'regimenes_industrias_senales_1963_2000.csv')
print('coverage_min',int(valid.min()),'coverage_median',float(valid.median()),flush=True)

rows=[]
for f in ('HML','Mom'):
    ret=b.monthly[f].to_numpy(float);y=(ret>.001).astype(int)
    factor12=b.monthly[f].rolling(12,min_periods=12).sum().shift(2).to_numpy(float)
    for st in b.starts:
        tr=np.arange(st-1);te=np.arange(st,st+60)
        z,_=b.prepare(tr,te)
        base=z[:,b.groups.index('7_precios')] if f=='HML' else factor12
        for sig in ('breadth','dispersion'):
            regime=signals[sig].reindex(b.months).to_numpy(float)
            inputs={'M1':base[:,None],
                    'M2':np.column_stack([base,regime]),
                    'M3':np.column_stack([base,regime,base*regime])}
            for model,a in inputs.items():
                clf=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
                q=clf.fit(a[tr],y[tr]).predict_proba(a[te])[:,1]
                for i,p in zip(te,q):rows.append((f,sig,model,st,b.months[i],p,y[i],ret[i]))
d=pd.DataFrame(rows,columns=['factor','regime','model','fold_start','month','p','label','return'])
d.to_csv(b.R/'nuevos_regimenes_dispersion_2026_predicciones.csv',index=False)
for (f,sig,m),g in d.groupby(['factor','regime','model']):
    g=g.sort_values('month');pos=(g.p>=.5).astype(float)
    strat=pos*g['return']-.001*pos.diff().abs().fillna(0)
    sharpe=float(np.sqrt(12)*strat.mean()/strat.std(ddof=1))
    foldauc=[float(roc_auc_score(v.label,v.p)) for _,v in g.groupby('fold_start')]
    print(f,sig,m,'auc',round(roc_auc_score(g.label,g.p),4),
          'loss',round(log_loss(g.label,g.p),4),'sharpe',round(sharpe,3),
          'folds',[round(v,3) for v in foldauc],flush=True)
