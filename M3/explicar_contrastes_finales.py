"""Descomposición descriptiva de las decisiones guardadas, sin ajustar modelos."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

R=Path(__file__).resolve().parent/'resultados'
d=pd.read_csv(R/'prueba_final_mom_meses.csv',index_col='mes')
d['recorte']=d.vol_peso-d.candidata
d['perdida_evitada']=d.recorte*(-d.r.clip(upper=0))
d['ganancia_cedida']=d.recorte*d.r.clip(lower=0)
d['coste_incremental']=.001*(d.candidata.diff().abs()-d.vol_peso.diff().abs()).fillna(0)
d['delta']=d.candidata_net-d.vol_peso_net
np.testing.assert_allclose(d.perdida_evitada-d.ganancia_cedida-d.coste_incremental,d.delta,atol=1e-12)
assert len(d)==308 and d.recorte.min()>=0
rows=[]
for key,g in [('Total',d),*d.groupby('origen')]:
    metrics=1200*g[['perdida_evitada','ganancia_cedida','coste_incremental','delta']].mean()
    rows.append(dict(periodo=key,n=len(g),n_recorte=int((g.recorte>0).sum()),**metrics,
                     vol_base=100*np.sqrt(12)*g.vol_peso_net.std(),vol_regla=100*np.sqrt(12)*g.candidata_net.std()))
mom=pd.DataFrame(rows)
mom.to_csv(R/'explicacion_mom_por_periodo.csv',index=False)
states=d.groupby([d.vol_peso.lt(1).rename('vol_alta'),d.recorte.gt(0).rename('disp_alta')]).r.agg(['size','mean','std'])
states.to_csv(R/'explicacion_mom_por_regimen.csv')
pred=pd.read_csv(R/'contraste_expansivo_2001_2026_predicciones.csv').query("factor=='HML'")
p=pred.pivot(index='month',columns='model',values='p')
h=pred.query("model=='prices_only'").set_index('month').sort_index()
h['p_ref']=p.frequency
assert len(h)==308 and list(h.index)==list(d.index)
def auc(y,s):
    pos=y.astype(bool);n=pos.sum()
    return ((rankdata(s)[pos].sum()-n*(n+1)/2)/(n*(len(y)-n))) if 0<n<len(y) else np.nan
def loss(y,p):return -y*np.log(p)-(1-y)*np.log1p(-p)
rng=np.random.default_rng(145)
rows=[]
for k,g in h.groupby(d.origen):
    y=g.label.to_numpy();score=g.p.to_numpy();ref=g.p_ref.to_numpy()
    ix=(rng.integers(0,len(y),(2000,(len(y)+11)//12,1))+np.arange(12))%len(y)
    ix=ix.reshape(2000,-1)[:,:len(y)]
    ci=np.nanquantile([auc(y[i],score[i]) for i in ix],[.025,.975])
    rows.append(dict(periodo=k,n=len(y),favorables=y.sum(),auc=auc(y,score),li=ci[0],ls=ci[1],
                     p_favorable=score[y==1].mean(),p_desfavorable=score[y==0].mean(),
                     perdida=loss(y,score).mean(),referencia=loss(y,ref).mean()))
hml=pd.DataFrame(rows)
hml.to_csv(R/'explicacion_hml_por_periodo.csv',index=False)
print(mom.round(3).to_string(index=False));print(states.round(4));print(hml.round(3).to_string(index=False))
for key in [d.delta.idxmax(),d.delta.idxmin()]:
    print(key,d.loc[key,['r','vol_peso','candidata','delta']].round(4).to_dict(), 'aporte resto anual pp',1200*d.drop(key).delta.mean())
