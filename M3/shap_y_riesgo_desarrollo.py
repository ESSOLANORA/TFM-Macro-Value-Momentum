"""SHAP interventional exacto con dos entradas y sensibilidades económicas de Mom."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler

P = Path(__file__).resolve().parent
R = P / 'resultados'
months = pd.period_range('1963-07', '2000-12', freq='M').astype(str)
meta = pd.read_csv(R/'reanalisis_1963_metadatos.csv')
raw = pd.read_csv(P/'datos/fred_md/2026-09-md.csv',skiprows=[1])
raw.index = pd.to_datetime(raw.pop('sasdate')).dt.to_period('M').astype(str)
raw = raw.loc[:months[-1]]
daily = pd.read_csv(P/'datos/factores_diarios/factores_diarios_comunes.csv')
daily = daily.loc[daily.month<=months[-1]].sort_values('date')
vol = daily.Mom.rolling(252,min_periods=126).std().groupby(daily.month).last().shift(2).reindex(months).to_numpy()
disp = pd.read_csv(R/'regimenes_industrias_senales_1963_2000.csv',index_col=0).loc[months,'dispersion'].to_numpy()

def family(group,anchor,n):
    series={}
    for m in meta[meta.family.eq(group)].itertuples():
        s=raw[m.series]
        if m.tcode in (4,5,6): s=np.log(s.where(s>0))
        if m.tcode in (2,3,5,6): s=s.diff()
        if m.tcode in (3,6): s=s.diff()
        if m.tcode==7: s=s.pct_change(fill_method=None).diff()
        series[m.series]=s.shift(m.release_lag_months).ffill().rolling(3,min_periods=1).mean()
    frame=pd.DataFrame(series).loc[months]
    train=frame.iloc[:n]
    frame=frame.loc[:,train.notna().mean()>=.8].fillna(train.median())
    train=frame.iloc[:n]
    frame=frame.clip(train.quantile(.01),train.quantile(.99),axis=1)
    z=StandardScaler().fit(frame.iloc[:n]).transform(frame)
    pc=PCA(n_components=1).fit(z[:n]).transform(z).ravel()
    corr=np.corrcoef(pc[:n],frame[anchor].iloc[:n])[0,1]
    return pc*np.sign(corr),abs(corr)

def shap_two(q,background,test):
    base=q(background).mean()
    vals=[]
    for a,b in test:
        qa=q(np.column_stack([np.full(len(background),a),background[:,1]])).mean()
        qb=q(np.column_stack([background[:,0],np.full(len(background),b)])).mean()
        pred=q(np.array([[a,b]]))[0]
        vals.append([(qa-base+pred-qb)/2,(qb-base+pred-qa)/2])
    phi=np.array(vals)
    assert np.allclose(base+phi.sum(axis=1),q(test),atol=1e-10)
    return base,phi

def sharpe(r): return np.sqrt(12)*r.mean()/r.std(ddof=1)
def mdd(r):
    nav=np.r_[1.,(1+r).cumprod()]
    return (nav/np.maximum.accumulate(nav)-1).min()

explain=[]; per_fold=[]; positions=[]
for f,file in [('HML','ff5_monthly.csv'),('Mom','mom_monthly.csv')]:
    folder=P.parent/'exploracion_datos_tfm/datos/factors/processed'
    ret=pd.read_csv(folder/file,index_col='date').loc[months,f]/100
    y=(ret.to_numpy()>.001).astype(int)
    recent=ret.rolling(12).sum().shift(2).to_numpy()
    for i,st in enumerate(range(150,391,60),1):
        n=st-1;t=slice(st,st+60)
        if f=='HML':
            a,ac=family('7_precios','CPIAUCSL',n)
            b,bc=family('2_empleo','PAYEMS',n)
        else:
            a,ac=recent,1.
            b,bc=family('5_dinero_credito','M2SL',n)
        x=np.column_stack([a,b]);x=np.where(np.isnan(x),np.nanmedian(x[:n],axis=0),x)
        x=StandardScaler().fit(x[:n]).transform(x)
        models={'Logistica':LogisticRegression(C=.1,max_iter=2000),
                'GBM':GradientBoostingClassifier(n_estimators=30,max_depth=2,max_leaf_nodes=3,min_samples_leaf=15,learning_rate=.05,random_state=17)}
        models['Logistica_interaccion']=LogisticRegression(C=.1,max_iter=2000)
        product=x[:,0]*x[:,1]
        product_center=product[:n].mean()
        product_scale=product[:n].std()
        for name,model in models.items():
            def design(v):
                if name!='Logistica_interaccion':return v
                cross=v.prod(axis=1)
                return np.column_stack([v,(cross-product_center)/product_scale])
            model.fit(design(x[:n]),y[:n]);q=lambda v:model.predict_proba(design(v))[:,1]
            base,phi=shap_two(q,x[:n],x[t]);pred=q(x[t])
            for j in range(2):
                v=x[t,j];ranks=pd.Series(v).rank(method='first').to_numpy()
                means=[phi[(ranks>20*k)&(ranks<=20*(k+1)),j].mean() for k in range(3)]
                per_fold.append((f,i,name,j,ac if j==0 else bc,roc_auc_score(y[t],pred),log_loss(y[t],pred),np.abs(phi[:,j]).mean(),spearmanr(v,phi[:,j]).statistic,*means))
            for k,month in enumerate(months[t]):
                explain.append((f,i,name,month,y[st+k],pred[k],base,*x[st+k],*phi[k]))
        if f=='Mom':
            # Hipótesis económica fija: atenuar el tamaño si la dispersión excede su mediana histórica.
            volpos=np.clip(np.nanmedian(vol[:n])/vol[t],0,1)
            attenuation=np.clip(np.nanmedian(disp[:n])/disp[t],0,1)
            for k,month in enumerate(months[t]):
                positions.append((month,i,ret.iloc[st+k],1.,volpos[k],volpos[k]*attenuation[k]))

d=pd.DataFrame(explain,columns='factor fold model month y p base x1 x2 phi1 phi2'.split())
d.to_csv(R/'shap_desarrollo_mensual.csv',index=False)
s=pd.DataFrame(per_fold,columns='factor fold model variable correl_ancla auc loss abs_shap rho tercil1 tercil2 tercil3'.split())
s.to_csv(R/'shap_desarrollo_bloques.csv',index=False)
for (f,model),g in d.groupby(['factor','model']):
    print(f,model,'AUC',roc_auc_score(g.y,g.p),'loss',log_loss(g.y,g.p))
print(s[s.model=='GBM'].round(3).to_string(index=False))
e=pd.DataFrame(positions,columns='month fold r constante vol vol_disp'.split())
stats=[]
for cost in [0,.001,.002]:
    nets={}
    for key in ['constante','vol','vol_disp']:
        net=e[key]*e.r-cost*e[key].diff().abs().fillna(0);nets[key]=net.to_numpy()
        if cost==.001:e[key+'_net']=net
    for key,ref in [('vol','constante'),('vol_disp','vol')]:
        a,b=nets[key],nets[ref];rng=np.random.default_rng(20261120)
        ix=(rng.integers(0,300,(4000,25,1))+np.arange(12))%300;ix=ix.reshape(4000,300)
        sr=lambda x:np.sqrt(12)*x.mean(1)/x.std(1,ddof=1)
        ci=np.quantile(sr(a[ix])-sr(b[ix]),[.025,.975])
        stats.append((key,ref,cost,sharpe(a),sharpe(b),*ci,mdd(a),mdd(b),a.mean()*12,b.mean()*12,*[sharpe(a[j:j+60])-sharpe(b[j:j+60]) for j in range(0,300,60)]))
e.to_csv(R/'riesgo_mom_desarrollo_mensual.csv',index=False)
ss=pd.DataFrame(stats,columns='regla ref coste sharpe sharpe_ref li ls dd dd_ref media_anual media_ref b1 b2 b3 b4 b5'.split())
ss.to_csv(R/'riesgo_mom_desarrollo_resumen.csv',index=False)
print(ss.round(3).to_string(index=False))

# Control temporal: rotar el multiplicador de dispersión dentro de cada bloque;
# misma exposición por volatilidad, calendario, distribución marginal y costes.
weights=e.vol_disp.to_numpy()/e.vol.to_numpy()
def net(w):return w*e.r.to_numpy()-.001*np.abs(np.diff(w,prepend=w[0]))
vol_weight=e.vol.to_numpy(); ref=sharpe(net(vol_weight))
rng=np.random.default_rng(205)
null=[]
for _ in range(1999):
    offsets=rng.integers(12,49,5)
    shifted=np.concatenate([np.roll(w,k) for w,k in zip(weights.reshape(5,60),offsets)])
    null.append(sharpe(net(vol_weight*shifted))-ref)
obs=sharpe(net(vol_weight*weights))-ref
record={'ganancia':obs,'p_sombras':(1+np.sum(np.asarray(null)>=obs))/2000,
        'exposicion_vol':vol_weight.mean(),'exposicion_combinada':e.vol_disp.mean(),
        'sharpe_exposicion_media_igualada':sharpe(net(vol_weight*e.vol_disp.mean()/vol_weight.mean()))}
for j in range(1,6):
    keep=e.fold.ne(j)
    record['omitir_'+str(j)]=sharpe(e.vol_disp_net[keep])-sharpe(e.vol_net[keep])
pd.Series(record).to_csv(R/'riesgo_mom_sensibilidades.csv')
print(record)
for block in [6,12,24]:
    ix=(rng.integers(0,300,(4000,int(np.ceil(300/block)),1))+np.arange(block))%300
    ix=ix.reshape(4000,-1)[:,:300]
    a=e.vol_disp_net.to_numpy()[ix]; b=e.vol_net.to_numpy()[ix]
    print('IC longitud',block,np.quantile(sr(a)-sr(b),[.025,.975]))
e['dispersion_alta']=weights<1-1e-9
e['vol_alta']=vol_weight<1-1e-9
state=e.groupby(['vol_alta','dispersion_alta']).r.agg(['size','mean','std','min'])
state.to_csv(R/'riesgo_mom_estados.csv')
print(state)

