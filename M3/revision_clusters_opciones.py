"""Diagnósticos de desarrollo. Las etiquetas terminan en diciembre de 2000."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import squareform
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'resultados'
src = ROOT.parent/'exploracion_datos_tfm/datos/factors/processed'
ret = pd.concat([pd.read_csv(src/file,index_col='date')[name] for file,name in
                 [('ff5_monthly.csv','HML'),('mom_monthly.csv','Mom')]],axis=1).loc['1963-07':'2000-12']
assert len(ret)==450 and ret.notna().all().all()
raw = pd.read_csv(ROOT/'datos/fred_md/2026-09-md.csv',skiprows=[1])
raw.index=pd.to_datetime(raw.pop('sasdate')).dt.to_period('M').astype(str)
raw=raw.loc[:'2000-12']
meta=pd.read_csv(OUT/'reanalisis_1963_metadatos.csv')

def logistic(x,y):
    a=np.column_stack([np.ones(len(x)),x])
    def obj(b):
        s=a@b
        return np.logaddexp(0,s).sum()-y@s+5*b[1:]@b[1:], a.T@(expit(s)-y)+np.r_[0.,10*b[1:]]
    fit=minimize(obj,np.zeros(a.shape[1]),jac=True,method='BFGS',tol=1e-6)
    assert np.max(abs(fit.jac))<1e-4
    return fit.x

def predict(x,b): return expit(b[0]+x@b[1:])
def loss(y,p): return -np.mean(y*np.log(p)+(1-y)*np.log1p(-p))
def auc(y,p):
    n=y.sum()
    return (rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def pc(z,cols,n):
    a=z[cols].to_numpy()
    v=np.linalg.svd(a[:n],full_matrices=False)[2][0]
    anchor=int(np.argmax(abs(v)))
    score=a@v*np.sign(v[anchor])
    return (score-score[:n].mean())/score[:n].std(),cols[anchor]

preds=[];details=[]
for f,family in [('HML','7_precios'),('Mom','5_dinero_credito')]:
    series={}
    for m in meta[meta.family.eq(family)].itertuples():
        s=raw[m.series]
        if m.tcode in [4,5,6]: s=np.log(s.where(s>0))
        if m.tcode in [2,3,5,6]: s=s.diff()
        if m.tcode in [3,6]: s=s.diff()
        if m.tcode==7: s=s.pct_change(fill_method=None).diff()
        series[m.series]=s.shift(m.release_lag_months).ffill().rolling(3,min_periods=1).mean()
    frame=pd.DataFrame(series).loc[ret.index]
    y=(ret[f]>.1).to_numpy()
    for start in range(150,391,60):
        n=start-1; test=slice(start,start+60)
        tr=frame.iloc[:n]
        a=frame.loc[:,tr.notna().mean()>=.8].fillna(tr.median())
        a=a.clip(a.iloc[:n].quantile(.01),a.iloc[:n].quantile(.99),axis=1)
        z=(a-a.iloc[:n].mean())/a.iloc[:n].std(ddof=0)
        z=z.dropna(axis=1)
        distance=(1-z.iloc[:n].corr().abs()).clip(lower=0).to_numpy()
        labels=cut_tree(linkage(squareform(distance,checks=False),method='average'),n_clusters=2).ravel()
        whole,_=pc(z,z.columns,n)
        clusters=[list(z.columns[labels==k]) for k in sorted(set(labels))]
        pcs=[pc(z,c,n) for c in clusters]
        for name,x in [('familia',whole[:,None]),('clusters',np.column_stack([v for v,_ in pcs]))]:
            b=logistic(x[:n],y[:n]);p=predict(x[test],b)
            for t,q in zip(ret.index[test],p): preds.append((f,name,start,t,bool(ret.at[t,f]>.1),q,ret.at[t,f]))
            if name=='clusters':
                for j,(cols,(_,anchor)) in enumerate(zip(clusters,pcs)):
                    changes=[]
                    for shift in range(12,49):
                        v=x[test].copy();v[:,j]=np.roll(v[:,j],shift)
                        changes.append(loss(y[test],predict(v,b))-loss(y[test],p))
                    details.append((f,ret.index[start],anchor,' '.join(cols),b[j+1],np.mean(changes)))
        # Fixed observable across folds for a comparable direction of effect
        key='CPIAUCSL' if f=='HML' else 'M2SL'
        xx=z[[key]].to_numpy()
        direction=logistic(xx[:n],y[:n])[1]
        slope=np.linalg.lstsq(np.column_stack([np.ones(60),xx[test]]),ret[f].to_numpy()[test],rcond=None)[0][1]
        details.append((f,ret.index[start],key,'fixed series / linear OOS slope in last column',direction,slope))

d=pd.DataFrame(preds,columns=['factor','model','fold','month','y','p','return_pct'])
d.to_csv(OUT/'revision_clusters_predicciones.csv',index=False)
pd.DataFrame(details,columns=['factor','inicio','ancla','series','coef_logit','delta_loss_o_pendiente']).to_csv(OUT/'revision_clusters_estabilidad.csv',index=False)
for k,g in d.groupby(['factor','model']):
    pos=(g.p>=.5).astype(int)
    r=pos*g.return_pct-.1*pos.diff().abs().fillna(0)
    print(k,auc(g.y,g.p),loss(g.y,g.p),np.sqrt(12)*r.mean()/r.std(),[round(auc(a.y,a.p),3) for _,a in g.groupby('fold')])

def hac(y,x,lag):
    a=np.column_stack([np.ones(len(y)),x]);b=np.linalg.lstsq(a,y,rcond=None)[0]
    v=a*(y-a@b)[:,None]; meat=v.T@v
    for k in range(1,lag+1):
        c=v[k:].T@v[:-k]; meat+=(1-k/(lag+1))*(c+c.T)
    inv=np.linalg.inv(a.T@a);se=np.sqrt((inv@meat@inv)[1,1])
    return b[1],b[1]-1.96*se,b[1]+1.96*se

ratio=pd.read_csv(ROOT/'datos/cboe_pcratioarchive.csv',encoding='latin1',skiprows=2,usecols=[0,1])
ratio.index=pd.to_datetime(ratio.iloc[:,0],format='%m/%d/%Y',errors='coerce').dt.to_period('M').astype(str)
ratio=ratio.loc[(ratio.index>='1995-10')&(ratio.index<='2000-12')].iloc[:,1].groupby(level=0).mean()
ratio=ratio.reindex(ret.index).shift(1).dropna()
rows=[]
for f in ret:
    for date in ['1973-05','1984-01']:
        post=np.asarray(ret.index>=date);v=ret[f].to_numpy()
        rows.append((f,date,len(v),int(post.sum()),v[~post].mean(),v[post].mean(),*hac(v,post,12)))
    x=(ratio-ratio.mean())/ratio.std(ddof=0)
    rows.append((f,'put/call t-1',len(x),None,None,None,*hac(ret[f].loc[x.index].to_numpy(),x.to_numpy(),3)))
o=pd.DataFrame(rows,columns=['factor','prueba','n','n_post','antes_pct','despues_pct','efecto_pp','li95','ls95'])
print(o.round(3).to_string(index=False));o.to_csv(OUT/'revision_opciones.csv',index=False)
