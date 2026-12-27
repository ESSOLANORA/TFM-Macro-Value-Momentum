"""Sensibilidad de selección en el panel comparable de 300 meses, sin tocar el contraste."""
from pathlib import Path
from itertools import combinations
import json
import pandas as pd
import numpy as np
from scipy.stats import rankdata,norm,skew,kurtosis

R=Path(__file__).resolve().parent/'resultados'
base=pd.read_csv(R/'riesgo_mom_desarrollo_mensual.csv',index_col='month')
curves={k:base[k+'_net'] for k in ['constante','vol','vol_disp']}
files=['interacciones_regimen_guia_2026_predicciones','diferencial_credito_regimen_2026',
       'nuevos_regimenes_dispersion_2026_predicciones','mejores_familias_con_regimenes_2026',
       'variantes_finales_descubrimiento_predicciones','reanalisis_1963_predicciones',
       'reanalisis_1963_predicciones_familias_individuales','revision_clusters_predicciones','shap_desarrollo_mensual']
for file in files:
    d=pd.read_csv(R/(file+'.csv')).query("factor=='Mom'")
    for key,g in d.groupby([c for c in ['regime','family','model'] if c in d]):
        prob=g.set_index('month').p.sort_index()
        assert prob.index.equals(base.index)
        w=prob.ge(.5).astype(float)
        curves[file+'/'+'/'.join(key)]=w*base.r-.001*w.diff().abs().fillna(0)
panel=pd.DataFrame(curves)
panel=panel.loc[:,~panel.T.round(12).duplicated()]
panel.to_csv(R/'seleccion_mom_series_comparables.csv')
x=panel.to_numpy()
def sr(a):return np.divide(a.mean(0),a.std(0,ddof=1),out=np.zeros(a.shape[1]),where=a.std(0,ddof=1)>0)
bad=[]
for comb in combinations(range(10),5):
    train=np.isin(np.arange(300)//30,comb)
    si,so=sr(x[train]),sr(x[~train])
    best=np.isclose(si,si.max(),rtol=0,atol=1e-12)
    ranks=rankdata(so)/(len(so)+1)
    bad.append((ranks[best]<=.5).mean())
v=panel.vol_disp.to_numpy();s=v.mean()/v.std(ddof=1);n=x.shape[1]
threshold=sr(x).std(ddof=1)*((1-np.euler_gamma)*norm.ppf(1-1/n)+np.euler_gamma*norm.ppf(1-1/(n*np.e)))
dsr=norm.cdf((s-threshold)*np.sqrt(len(v)-1)/np.sqrt(1-skew(v)*s+(kurtosis(v,fisher=False)-1)*s*s/4))
result=dict(n_entradas=len(curves),n_distintas=n,n_particiones=len(bad),pbo=float(np.mean(bad)),dsr_candidata=float(dsr),umbral_sharpe_anual=float(threshold*np.sqrt(12)))
(R/'seleccion_mom_resumen.json').write_text(json.dumps(result,indent=2))
print(result)
