"""Reanálisis 2.B tras comentarios del tutor: histórico revisado, 1963-2000.

No representa datos macro disponibles en tiempo real antes de 1999.
"""
import csv, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score

P=Path(__file__).resolve().parent; R=P/'resultados'; R.mkdir(exist_ok=True)
source=P/'datos/fred_md/2026-09-md.csv'
with source.open(encoding='utf-8-sig') as f:
    rows=csv.reader(f); names=next(rows); codes=next(rows)
raw=pd.read_csv(source,skiprows=[1]); raw['month']=pd.to_datetime(raw.sasdate).dt.to_period('M').astype(str)
raw=raw.set_index('month'); tc={n:int(float(c)) for n,c in zip(names[1:],codes[1:]) if c}
def family(n):
    if n.startswith('S&P') or n in ('VIXCLSx','VXOCLSx'):return '8_bolsa'
    if n.startswith(('DTCOL','DTCTH')) or n=='INVEST':return '5_dinero_credito'
    if n in ('CES0600000008','CES2000000008','CES3000000008'):return '2_empleo'
    if n in ('DPCERA3M086SBEA','CMRMTSPLx','RETAILx','UMCSENTx'):return '4_consumo_pedidos_inventarios'
    i=names.index(n)
    if i<=names.index('CUMFNS'):return '1_produccion_renta'
    if i<=names.index('AWHMAN'):return '2_empleo'
    if i<=names.index('PERMITW'):return '3_vivienda'
    if i<=names.index('ISRATIOx'):return '4_consumo_pedidos_inventarios'
    if i<=names.index('CONSPI'):return '5_dinero_credito'
    if i<=names.index('EXCAUSx'):return '6_tipos_cambios'
    return '7_precios'
def transform(s,c):
    s=pd.to_numeric(s,errors='coerce')
    z=np.log(s.where(s>0)) if c in (4,5,6) else s
    if c in (2,5):return z.diff()
    if c in (3,6):return z.diff().diff()
    if c==7:return s.pct_change(fill_method=None).diff()
    return z
features={}; meta=[]
for n in names[1:]:
    if n not in raw or n not in tc:continue
    x=transform(raw[n],tc[n]); g=family(n)
    # Se predice el retorno del mes t al cierre de t-1: financieras de t-1,
    # series reales conservadoramente hasta t-2. Nunca se usa el mes objetivo.
    lag=1 if g in ('6_tipos_cambios','8_bolsa') else 2
    features[n]=x.shift(lag).ffill().rolling(3,min_periods=1).mean()
    meta.append({'series':n,'tcode':tc[n],'family':g,'release_lag_months':lag})
X=pd.DataFrame(features).loc['1963-07':'2000-12']
daily=pd.read_csv(P/'datos/factores_diarios/factores_diarios_comunes.csv')
daily=daily[daily.month.between('1963-07','2000-12')]
factorbase=P.parent/'exploracion_datos_tfm/datos/factors/processed'
ff=pd.read_csv(factorbase/'ff5_monthly.csv'); mom=pd.read_csv(factorbase/'mom_monthly.csv')
ff['month']=pd.to_datetime(ff.date.astype(str),format='%Y-%m').dt.to_period('M').astype(str)
mom['month']=pd.to_datetime(mom.date.astype(str),format='%Y-%m').dt.to_period('M').astype(str)
monthly=ff[['month','HML']].merge(mom[['month','Mom']],on='month',validate='one_to_one').set_index('month')/100
monthly=monthly.loc['1963-07':'2000-12']
daily=daily.sort_values('date')
vol=pd.DataFrame({'month':daily.month})
for factor in ('HML','Mom'):
    vol[factor]=daily[factor].rolling(252,min_periods=126).std()*np.sqrt(21)
vol=vol.groupby('month')[['HML','Mom']].last()
months=monthly.index.intersection(X.index); X=X.loc[months]; monthly=monthly.loc[months];vol=vol.loc[months]
assert len(months)==450,(len(months),months.min(),months.max())
groups=sorted(set(m['family'] for m in meta)); starts=[150,210,270,330,390]; cost=.001
result={'period':'1963-07/2000-12','source':'FRED-MD snapshot 2026-09, historical revised','n_months':len(months),'n_raw_series':len(features),'transform_codes':{str(i):sum(m['tcode']==i for m in meta) for i in range(1,8)},'groups':groups,'fold_starts':starts,'test_months_per_fold':60,'purge_months':1,'cost_fraction':cost,'factors':{}}
predrows=[];family_predrows=[]
def sharpe(r):
    return float(np.sqrt(12)*r.mean()/r.std(ddof=1)) if r.std(ddof=1)>0 else None
def prepare(tr,te):
    eligible=[m for m in meta if X.iloc[tr][m['series']].notna().mean()>=.8]
    cols=[m['series'] for m in eligible]; a=X[cols].to_numpy(float)
    med=np.nanmedian(a[tr],axis=0); med[~np.isfinite(med)]=0
    a=np.where(np.isfinite(a),a,med)
    lo=np.quantile(a[tr],.01,axis=0); hi=np.quantile(a[tr],.99,axis=0)
    a=np.clip(a,lo,hi); mean=a[tr].mean(axis=0);sd=a[tr].std(axis=0);sd[sd==0]=1
    a=(a-mean)/sd
    # PC1 por familia, ajustada sólo al entrenamiento. Signo fijado por mayor carga.
    family_cols=[]
    for g in groups:
        ix=[i for i,m in enumerate(eligible) if m['family']==g]
        if not ix:family_cols.append(np.zeros(len(a)));continue
        pc=PCA(n_components=1).fit(a[tr][:,ix])
        sign=np.sign(pc.components_[0,np.argmax(np.abs(pc.components_[0]))])
        family_cols.append(pc.transform(a[:,ix]).ravel()*sign)
    z=np.column_stack(family_cols)
    zm=z[tr].mean(axis=0);zs=z[tr].std(axis=0);zs[zs==0]=1
    z=(z-zm)/zs
    return z,eligible
for f in ('HML','Mom'):
    ret=monthly[f].to_numpy(float); y=(ret>cost).astype(int)
    vv=vol[f].shift(2).to_numpy(float) # sólo sesiones hasta t-2
    vol_scaled=np.full(len(y),np.nan)
    p={n:np.full(len(y),np.nan) for n in ('frecuencia','logit_familias','gbm_familias','logit_vol')}
    selected=[]; importance={g:[] for g in groups+['volatilidad_factor']}
    group_real={g:np.full(len(y),np.nan) for g in groups}
    group_only={g:np.full(len(y),np.nan) for g in groups}
    shadow_shifts=np.linspace(24,len(y)-24,200,dtype=int).tolist()
    group_shadows={g:{s:np.full(len(y),np.nan) for s in shadow_shifts} for g in groups}
    for st in starts:
        tr=np.arange(st-1); te=np.arange(st,st+60);z,eligible=prepare(tr,te)
        v=vv.copy();v[:]=np.where(np.isfinite(v),v,np.nanmedian(v[tr]));vm=v[tr].mean();vs=v[tr].std() or 1
        vol_scaled[te]=np.clip(np.nanmedian(v[tr])/np.maximum(v[te],1e-6),0,2)
        familyX=np.column_stack([z,(v-vm)/vs])
        p['frecuencia'][te]=y[tr].mean()
        for j,g in enumerate(groups):
            a=familyX[:,[j,-1]]
            m=LogisticRegression(C=.1,max_iter=2000).fit(a[tr],y[tr])
            group_real[g][te]=m.predict_proba(a[te])[:,1]
            one=familyX[:,j:j+1]
            group_only[g][te]=LogisticRegression(C=.1,max_iter=2000).fit(one[tr],y[tr]).predict_proba(one[te])[:,1]
            for shift in shadow_shifts:
                b=a.copy();b[:,0]=np.roll(b[:,0],shift)
                m=LogisticRegression(C=.1,max_iter=2000).fit(b[tr],y[tr])
                group_shadows[g][shift][te]=m.predict_proba(b[te])[:,1]
        models={'logit_familias':(LogisticRegression(C=.1,max_iter=2000),familyX),
                'gbm_familias':(GradientBoostingClassifier(n_estimators=30,max_leaf_nodes=3,max_depth=2,min_samples_leaf=15,learning_rate=.05,random_state=17),familyX),
                'logit_vol':(LogisticRegression(C=.1,max_iter=2000),familyX[:,-1:])}
        for name,(model,a) in models.items():
            model.fit(a[tr],y[tr]);p[name][te]=model.predict_proba(a[te])[:,1]
            if name=='logit_familias':
                original=log_loss(y[te],p[name][te],labels=[0,1])
                for j,g in enumerate(groups+['volatilidad_factor']):
                    changes=[]
                    for shift in range(12,49):
                        shifted=a[te].copy();shifted[:,j]=np.roll(shifted[:,j],shift)
                        changes.append(log_loss(y[te],model.predict_proba(shifted)[:,1],labels=[0,1])-original)
                    importance[g].append(float(np.mean(changes)))
        selected.append({'test_first':str(months[st]),'test_last':str(months[st+59]),'train_n':len(tr),'eligible_series':len(eligible)})
        print(f,st,flush=True)
    te=np.flatnonzero(np.isfinite(p['frecuencia']));scores={}
    for name,prob in p.items():
        q=prob[te]; position=q>=.5; strategy=position*(ret[te]-cost)
        scores[name]={'logloss':float(log_loss(y[te],q)),'auc':float(roc_auc_score(y[te],q)),'sharpe_net_illustrative':float(np.sqrt(12)*strategy.mean()/strategy.std(ddof=1)) if strategy.std(ddof=1)>0 else None,'exposure':float(position.mean())}
        for j in te:predrows.append({'factor':f,'month':months[j],'model':name,'p':prob[j],'label':y[j],'return':ret[j]})
    sr=vol_scaled[te]*(ret[te]-cost)
    scores['vol_scaled_benchmark']={'sharpe_net_illustrative':float(np.sqrt(12)*sr.mean()/sr.std(ddof=1)),'mean_exposure':float(vol_scaled[te].mean())}
    family_screen={}
    for g in groups:
        real=log_loss(y[te],group_real[g][te]);null=[log_loss(y[te],group_shadows[g][s][te]) for s in shadow_shifts]
        pshadow=(1+sum(v<=real for v in null))/(1+len(null))
        family_screen[g]={'logloss_real_plus_vol':float(real),'shadow_p_lower_better':float(pshadow),'beats_90pct_shadows':bool(pshadow<=.1),'shadow_n':len(null)}
        for j in te:
            family_predrows.append({'factor':f,'month':months[j],'family':g,'model':'family_plus_vol','p':float(group_real[g][j]),'label':int(y[j]),'return':float(ret[j])})
            family_predrows.append({'factor':f,'month':months[j],'family':g,'model':'family_only','p':float(group_only[g][j]),'label':int(y[j]),'return':float(ret[j])})
    family_model_scores={g:{'auc':float(roc_auc_score(y[te],group_real[g][te])),
                            'logloss':float(log_loss(y[te],group_real[g][te])),
                            'sharpe_net_illustrative':sharpe((group_real[g][te]>=.5)*(ret[te]-cost))} for g in groups}
    family_only_scores={g:{'auc':float(roc_auc_score(y[te],group_only[g][te])),
                            'logloss':float(log_loss(y[te],group_only[g][te])),
                            'sharpe_net_illustrative':sharpe((group_only[g][te]>=.5)*(ret[te]-cost))} for g in groups}
    result['factors'][f]={'n_validation':len(te),'positive_rate':float(y[te].mean()),'scores':scores,'folds':selected,'family_permutation_importance_logloss':{g:float(np.mean(v)) for g,v in importance.items()},'family_shadow_screen':family_screen,'single_family_plus_vol_scores':family_model_scores,'single_family_only_scores':family_only_scores}
    print(f,scores,flush=True)
(R/'reanalisis_1963_familias.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
pd.DataFrame(predrows).to_csv(R/'reanalisis_1963_predicciones.csv',index=False)
pd.DataFrame(family_predrows).to_csv(R/'reanalisis_1963_predicciones_familias_individuales.csv',index=False)
pd.DataFrame(meta).to_csv(R/'reanalisis_1963_metadatos.csv',index=False)
# Diagnóstico descriptivo del periodo completo (no se usa para ajustar los modelos anteriores).
z,_=prepare(np.arange(len(X)),np.arange(len(X)))
def hac_t(x,y,lags=3):
    a=np.column_stack([np.ones(len(x)),x]);beta=np.linalg.lstsq(a,y,rcond=None)[0]
    u=y-a@beta;v=a*u[:,None];meat=v.T@v
    for k in range(1,lags+1):
        g=v[k:].T@v[:-k];meat+=(1-k/(lags+1))*(g+g.T)
    inv=np.linalg.inv(a.T@a);se=np.sqrt(max(0,(inv@meat@inv)[1,1]))
    return float(beta[1]/se) if se else None
for f in ('HML','Mom'):
    y=monthly[f].to_numpy(float);table={}
    for j,g in enumerate(groups):
        x=z[:,j];q=np.quantile(x,[1/3,2/3]);ter=[]
        for mask in (x<=q[0],(x>q[0])&(x<=q[1]),x>q[1]):
            r=y[mask];ter.append({'n':int(mask.sum()),'mean_return_pct':float(100*r.mean()),'sharpe_gross':float(np.sqrt(12)*r.mean()/r.std(ddof=1))})
        table[g]={'t_newey_west_lag3':hac_t(x,y),'terciles_in_sample':ter}
    result['factors'][f]['family_descriptive_in_sample']=table
(R/'reanalisis_1963_familias.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
