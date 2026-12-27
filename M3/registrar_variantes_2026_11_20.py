"""Registro reproducible de variantes de desarrollo; incluye descartadas."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss
R=Path(__file__).resolve().parent/'resultados'
sources=['interacciones_regimen_guia_2026_predicciones.csv',
         'diferencial_credito_regimen_2026.csv',
         'nuevos_regimenes_dispersion_2026_predicciones.csv',
         'mejores_familias_con_regimenes_2026.csv',
         'valoracion_hml_desarrollo_2026_predicciones.csv']
out=[]
for filename in sources:
    d=pd.read_csv(R/filename)
    keys=[c for c in ('factor','regime','model') if c in d]
    for group,g in d.groupby(keys):
        if not isinstance(group,tuple):group=(group,)
        info=dict(zip(keys,group))
        g=g.sort_values('month')
        assert len(g)==300 and g.month.nunique()==300,(filename,info,len(g))
        pos=(g.p>=.5).astype(float)
        strategy=pos*g['return']-.001*pos.diff().abs().fillna(0)
        folds=[roc_auc_score(x.label,x.p) for _,x in g.groupby('fold_start' if 'fold_start' in g else 'fold')]
        out.append({'source':filename,'factor':info.get('factor','HML'),'regime':info.get('regime',''),
                    'model':info.get('model',''),'period':'1976-01/2000-12',
                    'n':len(g),'auc':roc_auc_score(g.label,g.p),'logloss':log_loss(g.label,g.p),
                    'sharpe_10bps_turnover':np.sqrt(12)*strategy.mean()/strategy.std(ddof=1),
                    'auc_fold_1':folds[0],'auc_fold_2':folds[1],'auc_fold_3':folds[2],
                    'auc_fold_4':folds[3],'auc_fold_5':folds[4]})
pd.DataFrame(out).to_csv(R/'registro_variantes_regimenes_2026_11_20.csv',index=False)
print('registered',len(out),'variants from',len(sources),'sources')
