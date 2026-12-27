"""Contraste exploratorio 2001-2026 con modelos congelados y FRED-MD vintage t-2.

Ningún hiperparámetro se selecciona a partir de este tramo. No se denomina
prueba confirmatoria porque ya había sido consultado en prototipos previos.
"""
import io, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss

P=Path(__file__).resolve().parent;R=P/'resultados';ROOT=P.parent
FRED=P/'datos/fred_md'
meta=pd.read_csv(R/'reanalisis_1963_metadatos.csv').set_index('series')
refs={}
for path in FRED.glob('*.zip'):
    with zipfile.ZipFile(path) as z:
        for member in z.namelist():
            m=re.search(r'(\d{4})[-_]?m?(\d{2})\.csv$',member,re.I)
            if m:refs[f'{m.group(1)}-{m.group(2)}']=(path,member)
for path in FRED.glob('20??-??-md.csv'):
    refs[path.name[:7]]=(path,None)
def load_vintage(key):
    path,member=refs[key]
    raw=zipfile.ZipFile(path).read(member) if member else path.read_bytes()
    d=pd.read_csv(io.BytesIO(raw),low_memory=False)
    tc={c:int(v) for c,v in d.iloc[0].items() if c!='sasdate' and pd.notna(v)}
    d=d.iloc[1:].copy();d['month']=pd.to_datetime(d.sasdate,format='%m/%d/%Y',errors='coerce').dt.to_period('M')
    d=d.dropna(subset=['month']).set_index('month')
    return d,tc
initial,tc=load_vintage('2000-11')
cols=[c for c in meta.index if c in initial.columns and c in tc]
groups=sorted(meta.loc[cols,'family'].unique())
price_cols=[c for c in cols if meta.loc[c,'family']=='7_precios']
assert len(price_cols)>=12 and len(groups)==8
def transformed(s,code):
    s=pd.to_numeric(s,errors='coerce')
    z=np.log(s.where(s>0)) if code in (4,5,6) else s
    if code in (2,5):z=z.diff()
    elif code in (3,6):z=z.diff().diff()
    elif code==7:z=s.pct_change(fill_method=None).diff()
    return z.ffill().rolling(3,min_periods=1).mean()
def panel_from_vintage(d,months):
    cutoffs=pd.PeriodIndex(months,freq='M')-2
    values={}
    for c in cols:
        if c not in d:
            values[c]=np.full(len(months),np.nan);continue
        s=transformed(d[c],tc[c])
        values[c]=s.reindex(cutoffs,method='ffill').to_numpy(float)
    return pd.DataFrame(values,index=months)
def cpi_yoy(d,months):
    s=pd.to_numeric(d['CPIAUCSL'],errors='coerce')
    answer=[]
    for m in pd.PeriodIndex(months,freq='M'):
        cut=m-2;x=s.loc[:cut].dropna()
        if x.empty:answer.append(np.nan);continue
        last=x.index[-1]
        answer.append(float(x.loc[last]/x.loc[last-12]-1) if last-12 in x.index else np.nan)
    return np.array(answer,float)
ff=pd.read_csv(ROOT/'exploracion_datos_tfm/datos/factors/processed/ff5_monthly.csv')
mom=pd.read_csv(ROOT/'exploracion_datos_tfm/datos/factors/processed/mom_monthly.csv')
monthly=ff[['date','HML','Mkt-RF','RF']].merge(mom[['date','Mom']],on='date').set_index('date')
trainmonths=pd.period_range('1963-07','2000-12',freq='M').astype(str)
testmonths=pd.period_range('2001-01','2026-08',freq='M').astype(str)
missing=[str(pd.Period(m,freq='M')-2) for m in testmonths if str(pd.Period(m,freq='M')-2) not in refs]
assert not missing,missing
train=panel_from_vintage(initial,trainmonths)
train_cpi=cpi_yoy(initial,trainmonths)
testrows=[];test_cpi=[];code_changes={}
for k,m in enumerate(testmonths):
    snapshot=str(pd.Period(m,freq='M')-2)
    vintage,codes=load_vintage(snapshot)
    testrows.append(panel_from_vintage(vintage,[m]).iloc[0])
    test_cpi.append(cpi_yoy(vintage,[m])[0])
    changed=sum(c in codes and codes[c]!=tc[c] for c in cols)
    if changed:code_changes[m]=changed
    if k%50==0:print('vintage',m,snapshot,flush=True)
test=pd.DataFrame(testrows,index=testmonths);test_cpi=np.array(test_cpi,float)
daily=pd.read_csv(P/'datos/factores_diarios/factores_diarios_comunes.csv').sort_values('date')
v=pd.DataFrame({'month':daily.month})
for f in ('HML','Mom'):v[f]=daily[f].rolling(252,min_periods=126).std()*np.sqrt(21)
v=v.groupby('month')[['HML','Mom']].last().shift(2)
def prep(train,test,columns):
    a=train[columns].to_numpy(float);b=test[columns].to_numpy(float)
    coverage=np.mean(np.isfinite(a),axis=0)>=.8
    columns=np.array(columns)[coverage].tolist();a=a[:,coverage];b=b[:,coverage]
    med=np.nanmedian(a,axis=0);med[~np.isfinite(med)]=0
    a=np.where(np.isfinite(a),a,med);b=np.where(np.isfinite(b),b,med)
    lo=np.quantile(a,.01,axis=0);hi=np.quantile(a,.99,axis=0)
    a=np.clip(a,lo,hi);b=np.clip(b,lo,hi)
    mu=a.mean(axis=0);sd=a.std(axis=0);sd[sd==0]=1
    return (a-mu)/sd,(b-mu)/sd,columns
def family_pc(a,b,columns,wanted):
    outa=[];outb=[]
    for g in wanted:
        ix=[i for i,c in enumerate(columns) if meta.loc[c,'family']==g]
        pca=PCA(n_components=1).fit(a[:,ix]);sign=np.sign(pca.components_[0,np.argmax(np.abs(pca.components_[0]))])
        outa.append(pca.transform(a[:,ix]).ravel()*sign)
        outb.append(pca.transform(b[:,ix]).ravel()*sign)
    x=np.column_stack(outa);z=np.column_stack(outb)
    mu=x.mean(axis=0);sd=x.std(axis=0);sd[sd==0]=1
    return (x-mu)/sd,(z-mu)/sd
all_a,all_b,all_cols=prep(train,test,cols)
all_train,all_test=family_pc(all_a,all_b,all_cols,groups)
price_a,price_b,price_names=prep(train,test,price_cols)
price_train,price_test=family_pc(price_a,price_b,price_names,['7_precios'])
def scale1(x,z):
    med=np.nanmedian(x);x=np.where(np.isfinite(x),x,med);z=np.where(np.isfinite(z),z,med)
    mu=x.mean();sd=x.std() or 1
    return ((x-mu)/sd)[:,None],((z-mu)/sd)[:,None]
def fit_predict(x,z,y):
    return LogisticRegression(C=.1,max_iter=2000).fit(x,y).predict_proba(z)[:,1]
output=[];summary={'setup':'frozen at 2000-12, FRED-MD vintage t-2 for 2001-2026','train_n':len(trainmonths),'test_n':len(testmonths),'initial_vintage':'2000-11','n_common_series':len(cols),'n_price_series':len(price_names),'tcode_changes_seen':code_changes,'factors':{}}
for f in ('HML','Mom'):
    rtrain=monthly.loc[trainmonths,f].to_numpy(float)/100
    rtest=monthly.loc[testmonths,f].to_numpy(float)/100
    y=(rtrain>.001).astype(int);label=(rtest>.001).astype(int)
    va,vb=scale1(v.loc[trainmonths,f].to_numpy(float),v.loc[testmonths,f].to_numpy(float))
    medvol=np.nanmedian(v.loc[trainmonths,f].to_numpy(float));posvol=np.clip(medvol/np.maximum(v.loc[testmonths,f].to_numpy(float),1e-6),0,1)
    prob={'frequency':np.full(len(testmonths),y.mean()),
          'all_families_vol':fit_predict(np.column_stack([all_train,va]),np.column_stack([all_test,vb]),y),
          'vol_only':fit_predict(va,vb,y)}
    if f=='HML':
        prob['prices_only']=fit_predict(price_train,price_test,y)
        prob['prices_vol']=fit_predict(np.column_stack([price_train,va]),np.column_stack([price_test,vb]),y)
        ca,cb=scale1(train_cpi,test_cpi);prob['cpi_yoy']=fit_predict(ca,cb,y)
    for name,p in prob.items():
        for m,pr,yr,rr in zip(testmonths,p,label,rtest):
            output.append({'factor':f,'month':m,'model':name,'p':float(pr),'label':int(yr),'return':float(rr),'vol_scaled_position_cap1':float(posvol[list(testmonths).index(m)])})
    summary['factors'][f]={'positive_rate_test':float(label.mean()),'n_test':len(label)}
pd.DataFrame(output).to_csv(R/'contraste_vintages_2001_2026_predicciones.csv',index=False)
(R/'contraste_vintages_2001_2026_metadata.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
print('saved',len(output),'predictions',flush=True)
