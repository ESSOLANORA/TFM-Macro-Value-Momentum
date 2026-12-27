"""Volatilidad mensual realizada con 252 sesiones diarias anteriores a t-1."""
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;D=pd.read_csv(P/'datos/factores_diarios/factores_diarios_comunes.csv',parse_dates=['date']);panel=pd.read_csv(P/'resultados/panel_punto_en_tiempo.csv');rows=[]
for f in ('HML','Mom'):
 for m in sorted(panel[panel.factor==f].month):
  cutoff=(pd.Period(m,freq='M')-2).to_timestamp(how='end');q=D[D.date<=cutoff].tail(252);assert len(q)==252;v=float(q[f].to_numpy(float).std(ddof=1)*np.sqrt(21));rows.append({'factor':f,'month':m,'daily_window_end':str(q.date.iloc[-1].date()),'n_days':len(q),'realized_monthly_vol_pct':v})
result=pd.DataFrame(rows);result.to_csv(P/'resultados/volatilidad_diaria_tminus2.csv',index=False);print(result.groupby('factor').agg({'month':['min','max'],'realized_monthly_vol_pct':['min','max']}))
