"""Cribado univariante NW con control Holm y sombras circulares, 1999-2010."""
import json,math
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;R=P/'resultados';macro=pd.read_csv(R/'fred_md_candidatos_todos_descubrimiento.csv');pool=pd.read_csv(R/'fred_md_candidatos_descubrimiento.csv');cols=[x for x in pool if x!='month'];panel=pd.read_csv(R/'panel_punto_en_tiempo.csv')
def hac_t(x,y,lags=3):
 ok=np.isfinite(x)&np.isfinite(y);x=np.asarray(x[ok],float);y=np.asarray(y[ok],float);n=len(y)
 if n<60 or np.std(x)==0:return None
 x=(x-x.mean())/x.std();a=np.column_stack([np.ones(n),x]);beta=np.linalg.lstsq(a,y,rcond=None)[0];u=y-a@beta;z=a*u[:,None];meat=z.T@z
 for k in range(1,lags+1):
  g=z[k:].T@z[:-k];meat+=(1-k/(lags+1))*(g+g.T)
 inv=np.linalg.inv(a.T@a);se=np.sqrt(max(0,(inv@meat@inv)[1,1]));return (float(beta[1]/se) if se else None,int(n))
report={'period':'1999-10 to 2010-12','n_candidates':len(cols),'hac_lags':3,'correction':'Holm, two-sided normal approximation','factors':{}}
for f in ('HML','Mom'):
 y=panel[(panel.factor==f)&(panel.month<'2011-01')].sort_values('month').outcome.to_numpy(float);items=[]
 for c in cols:
  t,n=hac_t(pool[c].to_numpy(float),y)
  if t is not None:items.append({'series':c,'t_nw':t,'n':n,'p':math.erfc(abs(t)/math.sqrt(2))})
 order=sorted(range(len(items)),key=lambda i:items[i]['p']);adjusted=0
 for rank,i in enumerate(order):
  adjusted=max(adjusted,min(1,items[i]['p']*(len(items)-rank)));items[i]['p_holm']=adjusted
 items.sort(key=lambda z:abs(z['t_nw']),reverse=True);top=items[0];x=pool[top['series']].to_numpy(float);shadow=[]
 for lag in range(24,len(x)-23):
  v=hac_t(np.roll(x,lag),y)
  if v:shadow.append(abs(v[0]))
 pshadow=(1+sum(v>=abs(top['t_nw']) for v in shadow))/(len(shadow)+1)
 max_shadow=[]
 for lag in range(24,len(x)-23):
  shifted=np.roll(pool[cols].to_numpy(float),lag,axis=0)
  ts=[hac_t(shifted[:,j],y) for j in range(len(cols))]
  max_shadow.append(max(abs(v[0]) for v in ts if v))
 p_global=(1+sum(v>=abs(top['t_nw']) for v in max_shadow))/(len(max_shadow)+1)
 report['factors'][f]={'max_shadow_p_familywise':p_global,'max_shadow_abs_t':max_shadow,'n_raw_p_below_005':sum(z['p']<.05 for z in items),'n_holm_below_005':sum(z['p_holm']<.05 for z in items),'top':top,'top_shadow_p':pshadow,'top_shadow_n':len(shadow),'ranked':items};print(f,top,'raw',report['factors'][f]['n_raw_p_below_005'],'holm',report['factors'][f]['n_holm_below_005'],'shadow',pshadow,'global_shadow',p_global,flush=True)
(R/'cribado_newey_west_2b.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
