"""Comprueba que recortar vintages futuros no altera predictores anteriores."""
from pathlib import Path
import numpy as np,pandas as pd
from analisis_pec3 import vintages,read_vintage,macro_row
P=Path(__file__).resolve().parent;R=P/'resultados';refs=vintages();cut=pd.Period('2006-12',freq='M');short={k:v for k,v in refs.items() if k<=cut};panel=pd.read_csv(R/'panel_punto_en_tiempo.csv');q=panel[(panel.factor=='HML')&(panel.month<='2006-12')]
for _,row in q.iterrows():
 key=pd.Period(row.snapshot,freq='M');assert key in short
 a=macro_row(read_vintage(refs[key]),key);b=macro_row(read_vintage(short[key]),key)
 for col in a:
  assert np.isclose(a[col],b[col],equal_nan=True)
  assert np.isclose(a[col],row[col],equal_nan=True)
print('anti-look-ahead: validado',len(q),'meses de HML y cuatro indicadores; recorte a 2006-12')
