"""Evaluación cerrada según PROTOCOLO_FINAL_MOM_DISPERSION.md."""
from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
R=P/'resultados'
mom=P.parent/'exploracion_datos_tfm/datos/factors/processed/mom_monthly.csv'
daily=P/'datos/factores_diarios/factores_diarios_comunes.csv'
industries=P/'datos/french49_industries.zip'
with zipfile.ZipFile(industries) as z:
    lines=z.read(z.namelist()[0]).decode('latin1').splitlines()
start=next(i for i,l in enumerate(lines) if 'Average Value Weighted Returns -- Monthly' in l)
rows=[]
for line in lines[start+2:]:
    parts=line.strip().split(',')
    if len(parts)!=50 or not parts[0].strip().isdigit():break
    rows.append(parts)
matrix=pd.DataFrame(rows).set_index(0).astype(float).replace([-99.99,-999],np.nan)/100
matrix.index=matrix.index.str.strip().str[:4]+'-'+matrix.index.str.strip().str[4:]
daily_returns=pd.read_csv(daily).sort_values('date')
monthly_returns=pd.read_csv(mom,index_col='date').Mom


def calculate_exposures(last_month):
    dates=pd.period_range('1963-07',last_month,freq='M').astype(str)
    sector_returns=matrix.loc[dates]
    assert sector_returns.notna().sum(axis=1).min()>=40
    disp=sector_returns.std(axis=1).shift(1).rolling(3,min_periods=1).mean()
    daily_history=daily_returns[daily_returns.month.between(dates[0],last_month)]
    vol=(
        daily_history.Mom.rolling(252,min_periods=126).std()
        .groupby(daily_history.month).last().shift(2).loc[dates]
    )
    data=pd.DataFrame({'r':monthly_returns.loc[dates]/100,'vol':vol,'disp':disp})
    for year in range(1976,min(2021,int(last_month[:4]))+1,5):
        start=dates.get_loc(f'{year}-01')
        test=dates[start:start+60+(8 if year==2021 else 0)]
        history=data.iloc[:start-1]
        vol_weight=(history.vol.median()/vol.loc[test]).clip(0,1)
        disp_weight=(history.disp.median()/disp.loc[test]).clip(0,1)
        data.loc[test,'vol_peso']=vol_weight
        data.loc[test,'candidata']=vol_weight*disp_weight
        data.loc[test,'origen']=year
    data['constante']=1.
    return data


data=calculate_exposures('2026-08')
checks=[]
for cutoff in ('1994-06','2000-12','2008-06','2023-06'):
    truncated=calculate_exposures(cutoff)
    pd.testing.assert_frame_equal(truncated,data.loc[:cutoff],check_exact=True)
    checks.append({'corte':cutoff,'filas_coincidentes':len(truncated),
                   'meses_con_posicion':int(truncated.candidata.notna().sum())})
pd.DataFrame(checks).to_csv(R/'mom_invarianza_temporal.csv',index=False)
dev=pd.read_csv(R/'riesgo_mom_desarrollo_mensual.csv',index_col='month')
np.testing.assert_allclose(data.loc[dev.index,['vol_peso','candidata']],dev[['vol','vol_disp']],atol=1e-9)
o=data.loc['2001-01':].copy()
assert len(o)==308 and o.notna().all().all()
def sr(x,axis=0):return np.sqrt(12)*x.mean(axis=axis)/x.std(axis=axis,ddof=1)
def summary(a):
    nav=np.r_[1,np.cumprod(1+a)]
    return [sr(a),12*a.mean(),np.sqrt(12)*a.std(ddof=1),(nav/np.maximum.accumulate(nav)-1).min()]
out=[]; ci=[]
for cost in [.001,0,.002]:
    for key in ['constante','vol_peso','candidata']:
        a=o[key]*o.r-cost*o[key].diff().abs().fillna(0)
        if cost==.001:o[key+'_net']=a
        for label,idx in [('total',o.index),*[(str(int(y)),g.index) for y,g in o.groupby('origen')]]:
            out.append((cost,key,label,len(idx),o.loc[idx,key].mean(),*summary(a.loc[idx])))
    for block in [6,12,24]:
        rng=np.random.default_rng(20261120);n=len(o)
        ix=(rng.integers(0,n,(4000,int(np.ceil(n/block)),1))+np.arange(block))%n
        ix=ix.reshape(4000,-1)[:,:n]
        net=lambda k:(o[k]*o.r-cost*o[k].diff().abs().fillna(0)).to_numpy()
        a,b=net('candidata'),net('vol_peso')
        ci.append((cost,block,sr(a)-sr(b),*np.quantile(sr(a[ix],1)-sr(b[ix],1),[.025,.975])))
scores=pd.DataFrame(out,columns='coste regla bloque n exposicion sharpe media_anual vol_anual caida_max'.split())
intervals=pd.DataFrame(ci,columns='coste longitud delta li ls'.split())
o.to_csv(R/'prueba_final_mom_meses.csv',index_label='mes')
scores.to_csv(R/'prueba_final_mom_metricas.csv',index=False)
intervals.to_csv(R/'prueba_final_mom_intervalos.csv',index=False)
protocol=P/'PROTOCOLO_FINAL_MOM_DISPERSION.md'
(R/'prueba_final_mom_huellas.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [protocol,Path(__file__),mom,daily,industries]},indent=2))
print(scores[scores.coste.eq(.001)].round(4).to_string(index=False))
print(intervals.round(4).to_string(index=False))
