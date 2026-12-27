"""Diagnóstico descriptivo de primas antes/después de publicaciones 1993, 1997.

Solo utiliza etiquetas y predicciones <=2000. El corte 1993-04 se eligió por las
fechas de publicación, no optimizando la diferencia observada.
"""
import numpy as np
import pandas as pd
import io,zipfile
from pathlib import Path
from sklearn.metrics import roc_auc_score
P=Path(__file__).resolve().parent;R=P/'resultados';ROOT=P.parent
ff=pd.read_csv(ROOT/'exploracion_datos_tfm/datos/factors/processed/ff5_monthly.csv').set_index('date')
mom=pd.read_csv(ROOT/'exploracion_datos_tfm/datos/factors/processed/mom_monthly.csv').set_index('date')
with zipfile.ZipFile(P/'datos/french3_factors_2026.zip') as z:
    lines=z.read(z.namelist()[0]).decode('latin1').splitlines()
head=next(i for i,s in enumerate(lines) if s.strip().startswith(',Mkt-RF,SMB,HML,RF'))
records=[]
for s in lines[head+1:]:
    v=[x.strip() for x in s.split(',')]
    if len(v)!=5 or len(v[0])!=6 or not v[0].isdigit():break
    records.append(v)
ff3=pd.DataFrame(records,columns=['yyyymm','Mkt-RF','SMB','HML','RF']).set_index('yyyymm')
ff3.index=ff3.index.str[:4]+'-'+ff3.index.str[4:]
returns=pd.DataFrame({'HML_3f':pd.to_numeric(ff3.HML,errors='coerce'),
                      'HML_5f':ff.HML,'Mom':mom.Mom}).loc['1963-07':'2000-12']/100

def hac_dummy(r,months,cutoff,lags=12):
    y=np.asarray(r,float);d=np.array(months>=cutoff,dtype=float)
    X=np.column_stack([np.ones(len(y)),d]);beta=np.linalg.lstsq(X,y,rcond=None)[0]
    e=y-X@beta;u=X*e[:,None];meat=u.T@u
    for k in range(1,lags+1):
        gamma=u[k:].T@u[:-k]
        meat+=(1-k/(lags+1))*(gamma+gamma.T)
    cov=np.linalg.inv(X.T@X)@meat@np.linalg.inv(X.T@X)
    se=np.sqrt(cov[1,1]);return float(beta[1]),float(se),float(beta[1]/se)

out=[]
for f in ('HML_3f','HML_5f','Mom'):
    for cutoff in (['1992-07','1993-04'] if f.startswith('HML') else ['1993-04','1997-04']):
        r=returns[f];before=r[r.index<cutoff];after=r[r.index>=cutoff]
        beta,se,t=hac_dummy(r,r.index,cutoff)
        sh=lambda x:float(np.sqrt(12)*x.mean()/x.std(ddof=1))
        row={'factor':f,'cutoff':cutoff,'n_before':len(before),'n_after':len(after),
             'mean_before_pct':100*before.mean(),'mean_after_pct':100*after.mean(),
             'sharpe_before':sh(before),'sharpe_after':sh(after),
             'difference_after_minus_before_pct':100*beta,'nw_se_pct':100*se,'nw_t':t,
             'nw_ci95_low_pct':100*(beta-1.96*se),'nw_ci95_high_pct':100*(beta+1.96*se)}
        out.append(row);print(row,flush=True)
pd.DataFrame(out).to_csv(R/'publicacion_factores_primas_1963_2000.csv',index=False)

preds=[]
a=pd.read_csv(R/'reanalisis_1963_predicciones_familias_individuales.csv')
a=a[(a.factor=='HML')&(a.family=='7_precios')&(a.model=='family_only')]
preds.append(('HML','precios',a))
m=pd.read_csv(R/'variantes_finales_descubrimiento_predicciones.csv')
m=m[(m.factor=='Mom')&(m.model=='factor12')]
preds.append(('Mom','retorno reciente',m))
rows=[]
for f,model,d in preds:
    for cutoff in (['1992-07','1993-04'] if f=='HML' else ['1993-04']):
        for label,x in [('before',d[d.month<cutoff]),('after',d[d.month>=cutoff])]:
            rows.append({'factor':f,'model':model,'cutoff':cutoff,'subperiod':label,'n':len(x),
                         'auc':roc_auc_score(x.label,x.p),'positive_rate':x.label.mean()})
            print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(R/'publicacion_factores_auc_1976_2000.csv',index=False)
