"""Intervalos descriptivos en bloques para ganancias de AUC en descubrimiento."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from pathlib import Path
R=Path(__file__).resolve().parent/'resultados'
cases=[('HML precios+empleo',R/'mejores_familias_con_regimenes_2026.csv','HML','prices','prices_employment_interaction'),
       ('Mom factor12+dinero',R/'mejores_familias_con_regimenes_2026.csv','Mom','factor12','factor12_money_interaction'),
       ('Mom factor12+dispersion',R/'nuevos_regimenes_dispersion_2026_predicciones.csv','Mom','M1','M2')]
rng=np.random.default_rng(20261120)
for title,path,f,base,alt in cases:
    d=pd.read_csv(path)
    if 'regime' in d.columns:d=d[d.regime=='dispersion']
    a=d[(d.factor==f)&(d.model==base)].sort_values('month').reset_index(drop=True)
    b=d[(d.factor==f)&(d.model==alt)].sort_values('month').reset_index(drop=True)
    assert (a.month==b.month).all() and len(a)==300
    gain=roc_auc_score(a.label,b.p)-roc_auc_score(a.label,a.p)
    sims=[]
    for _ in range(2000):
        starts=rng.integers(0,289,size=25)
        ix=np.concatenate([np.arange(j,j+12) for j in starts])
        if len(np.unique(a.label.iloc[ix]))<2:continue
        sims.append(roc_auc_score(a.label.iloc[ix],b.p.iloc[ix])-roc_auc_score(a.label.iloc[ix],a.p.iloc[ix]))
    print(title,'gain',round(gain,4),'CI95',np.round(np.quantile(sims,[.025,.975]),4),flush=True)
