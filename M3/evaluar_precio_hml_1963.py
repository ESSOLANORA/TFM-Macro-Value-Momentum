"""Auditoría exploratoria del modelo HML de precios + volatilidad."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss
P=Path(__file__).resolve().parent;R=P/'resultados'
single=pd.read_csv(R/'reanalisis_1963_predicciones_familias_individuales.csv')
base=pd.read_csv(R/'reanalisis_1963_predicciones.csv')
state=pd.read_csv(R/'estados_regimenes_1963.csv')
a=single[(single.factor=='HML')&(single.family=='7_precios')&(single.model=='family_plus_vol')].sort_values('month').reset_index(drop=True)
b=base[(base.factor=='HML')&(base.model=='frecuencia')].sort_values('month').reset_index(drop=True)
c=base[(base.factor=='HML')&(base.model=='logit_familias')].sort_values('month').reset_index(drop=True)
assert a.month.equals(b.month) and a.month.equals(c.month)
s=state[state.factor=='HML'].sort_values('month').reset_index(drop=True)
assert a.month.equals(s.month)
rows=[]
def sharp(x):return float(np.sqrt(12)*x.mean()/x.std(ddof=1)) if x.std(ddof=1)>0 else None
for fold in range(5):
    z=a.iloc[fold*60:(fold+1)*60];bb=b.iloc[fold*60:(fold+1)*60];cc=c.iloc[fold*60:(fold+1)*60]
    for name,x in [('precios_vol',z.p),('frecuencia',bb.p),('todas_familias',cc.p)]:
        rows.append({'period':f'{z.month.iloc[0]} a {z.month.iloc[-1]}','model':name,'n':len(z),
                     'auc':float(roc_auc_score(z.label,x)),'logloss':float(log_loss(z.label,x))})
for regime,g in s.groupby('vol_regime'):
    z=a.loc[g.index]
    rows.append({'period':f'vol_{regime}','model':'precios_vol','n':len(z),
                 'auc':float(roc_auc_score(z.label,z.p)),'logloss':float(log_loss(z.label,z.p))})
for cost in (0,.001,.002):
    pos=(a.p.to_numpy()>=.5).astype(float)
    ret=a['return'].to_numpy(float)
    rows.append({'period':f'coste_{cost:.3f}','model':'precios_vol','n':len(a),
                 'auc':float(roc_auc_score(a.label,a.p)),
                 'logloss':float(log_loss(a.label,a.p)),
                 'sharpe':sharp(pos*(ret-cost)),
                 'sharpe_constant':sharp(ret-cost),
                 'mean_monthly_diff':float(np.mean(pos*(ret-cost)-(ret-cost)))})
pd.DataFrame(rows).to_csv(R/'auditoria_precios_hml_1963.csv',index=False)
# Intervalos descriptivos con bloques circulares de 12 meses: misma muestra de selección.
rng=np.random.default_rng(17);y=a.label.to_numpy();p=a.p.to_numpy();p0=b.p.to_numpy()
loss=lambda prob:-(y*np.log(prob)+(1-y)*np.log1p(-prob))
gain=loss(p0)-loss(p);diff=(p>=.5)*(a['return'].to_numpy()-.001)-(a['return'].to_numpy()-.001)
samples=[]
for _ in range(3000):
    ix=np.concatenate([(np.arange(st,st+12)%len(y)) for st in rng.integers(0,len(y),size=25)])[:len(y)]
    samples.append((gain[ix].mean(),diff[ix].mean()))
samples=np.array(samples)
print(pd.DataFrame(rows).to_string(index=False))
print('logloss_gain_mean',gain.mean(),'bootstrap_95',np.quantile(samples[:,0],[.025,.975]))
print('monthly_strategy_diff_mean',diff.mean(),'bootstrap_95',np.quantile(samples[:,1],[.025,.975]))
