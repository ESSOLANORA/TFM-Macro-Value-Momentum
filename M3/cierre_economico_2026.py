"""Comparaciones económicas pareadas y bootstrap por bloques de 12 meses."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent;R=P/'resultados';ROOT=P.parent
def sharpe(x):return float(np.sqrt(12)*np.mean(x)/np.std(x,ddof=1)) if np.std(x,ddof=1)>0 else None
def boot_sharpe_diff(a,b,seed=17,nboot=4000,block=12):
    rng=np.random.default_rng(seed);n=len(a);out=[]
    for _ in range(nboot):
        ix=np.concatenate([np.arange(s,s+block)%n for s in rng.integers(0,n,size=(n+block-1)//block)])[:n]
        out.append(sharpe(a[ix])-sharpe(b[ix]))
    return np.quantile(out,[.025,.975]).tolist()
mom=pd.read_csv(ROOT/'exploracion_datos_tfm/datos/factors/processed/mom_monthly.csv').set_index('date')
daily=pd.read_csv(P/'datos/factores_diarios/factores_diarios_comunes.csv').sort_values('date')
v=pd.DataFrame({'month':daily.month,'vol':daily.Mom.rolling(252,min_periods=126).std()*np.sqrt(21)}).groupby('month').vol.last().shift(2)
months=pd.period_range('1963-07','2000-12',freq='M').astype(str)
rv=mom.loc[months,'Mom'].to_numpy(float)/100;vv=v.reindex(months).to_numpy(float)
pos=np.full(450,np.nan)
for st in (150,210,270,330,390):
    med=np.nanmedian(vv[:st-1]);pos[st:st+60]=np.clip(med/np.maximum(vv[st:st+60],1e-6),0,1)
dev_r=rv[150:];dev_pos=pos[150:]
later=pd.read_csv(R/'contraste_expansivo_2001_2026_predicciones.csv')
later=later[(later.factor=='Mom')&(later.model=='frequency')].sort_values('month')
late_r=later['return'].to_numpy(float);late_pos=later.vol_scaled_position_cap1.to_numpy(float)
report={}
for label,ret,position in [('1976-2000',dev_r,dev_pos),('2001-2026',late_r,late_pos),('1976-2026',np.r_[dev_r,late_r],np.r_[dev_pos,late_pos])]:
    turnover=np.abs(np.diff(position,prepend=position[0]))
    entry={'n':len(ret),'mean_exposure':float(position.mean()),'position_change_sum':float(turnover.sum()),'constant_gross_sharpe':sharpe(ret)}
    for bps in (0,5,10,20):
        net=position*ret-bps/10000*turnover
        entry[f'volscaled_sharpe_{bps}bps_turnover']=sharpe(net)
        if bps==10:
            entry['sharpe_gain_10bps']=entry[f'volscaled_sharpe_{bps}bps_turnover']-entry['constant_gross_sharpe']
            entry['sharpe_gain_bootstrap_95']=boot_sharpe_diff(net,ret)
            entry['mean_monthly_return_constant_pct']=float(100*np.mean(ret))
            entry['mean_monthly_return_volscaled_pct']=float(100*np.mean(net))
    report[label]=entry
(R/'cierre_economico_2026.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(report,indent=2,ensure_ascii=False))
