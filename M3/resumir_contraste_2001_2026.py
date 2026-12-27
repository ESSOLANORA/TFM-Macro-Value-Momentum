"""Métricas por época y sensibilidad a costes por cambio de exposición."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score,log_loss
P=Path(__file__).resolve().parent;R=P/'resultados'
d=pd.read_csv(R/'contraste_vintages_2001_2026_predicciones.csv')
def sharpe(x):return float(np.sqrt(12)*x.mean()/x.std(ddof=1)) if x.std(ddof=1)>0 else None
rows=[]
for factor in ('HML','Mom'):
    z=d[d.factor==factor]
    for period,mask in [('2001-2026',np.ones(len(z),bool)),('2001-2010',z.month<'2011-01'),('2011-2020',(z.month>='2011-01')&(z.month<'2021-01')),('2021-2026',z.month>='2021-01')]:
        a=z[mask]
        for name,g in a.groupby('model'):
            g=g.sort_values('month');r=g['return'].to_numpy(float);y=g.label.to_numpy(int);p=g.p.to_numpy(float);pos=(p>=.5).astype(float)
            candidates={name:pos}
            if name=='frequency':candidates.update({'constant':np.ones(len(g)),'vol_scaled_cap1':g.vol_scaled_position_cap1.to_numpy(float)})
            for model,position in candidates.items():
                gross=position*r
                turn=np.abs(np.diff(position,prepend=position[0]))
                for bps in (0,5,10,20):
                    net=gross-bps/10000*turn
                    rows.append({'factor':factor,'period':period,'model':model,'cost_bps_per_position_change':bps,'n':len(g),
                                 'auc':float(roc_auc_score(y,p)) if model not in ('constant','vol_scaled_cap1') else None,
                                 'logloss':float(log_loss(y,p)) if model not in ('constant','vol_scaled_cap1') else None,
                                 'sharpe':sharpe(net),'mean_monthly_pct':float(100*net.mean()),
                                 'exposure':float(position.mean()),'position_change_sum':float(turn.sum())})
out=pd.DataFrame(rows);out.to_csv(R/'contraste_vintages_2001_2026_metricas.csv',index=False)
print(out[(out.period=='2001-2026')&(out.cost_bps_per_position_change==10)][['factor','model','auc','sharpe','mean_monthly_pct','exposure','position_change_sum']].to_string(index=False))
