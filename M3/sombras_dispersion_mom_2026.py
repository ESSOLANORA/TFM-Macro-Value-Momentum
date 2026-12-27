"""Control de azar para incremento de dispersión industrial en Mom, 1976-2000."""
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from pathlib import Path

P=Path(__file__).resolve().parent;R=P/'resultados';ROOT=P.parent
mom=pd.read_csv(ROOT/'exploracion_datos_tfm/datos/factors/processed/mom_monthly.csv').set_index('date').loc['1963-07':'2000-12']
months=mom.index;ret=mom.Mom.to_numpy(float)/100;y=(ret>.001).astype(int)
base=pd.Series(ret).rolling(12,min_periods=12).sum().shift(2).to_numpy(float)
regime=pd.read_csv(R/'regimenes_industrias_senales_1963_2000.csv').set_index('yyyymm').reindex(months).dispersion.to_numpy(float)
real=pd.read_csv(R/'nuevos_regimenes_dispersion_2026_predicciones.csv')
real=real[(real.factor=='Mom')&(real.regime=='dispersion')]
q1=real[real.model=='M1'].sort_values('month').p.to_numpy()
q2=real[real.model=='M2'].sort_values('month').p.to_numpy()
gain=roc_auc_score(y[150:450],q2)-roc_auc_score(y[150:450],q1)
shifts=np.unique(np.linspace(24,450-24,200,dtype=int))
def model():return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
shadow=[]
for shift in shifts:
    shifted=np.roll(regime,int(shift));x=np.column_stack([base,shifted]);p=np.full(300,np.nan)
    for st in (150,210,270,330,390):
        tr=np.arange(st-1);te=np.arange(st,st+60)
        p[te-150]=model().fit(x[tr],y[tr]).predict_proba(x[te])[:,1]
    shadow.append(roc_auc_score(y[150:450],p)-roc_auc_score(y[150:450],q1))
result={'auc_gain':gain,'shadow_95':float(np.quantile(shadow,.95)),
        'empirical_p':float((1+sum(s>=gain for s in shadow))/(1+len(shadow))),
        'shadow_n':len(shadow)}
(R/'sombras_dispersion_mom_2026.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(result)
