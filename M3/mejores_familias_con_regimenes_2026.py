"""Familias macro mejor clasificadas junto a señales previas, solo desarrollo."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss
import reanalisis_1963_familias as b

signals=pd.read_csv(b.R/'regimenes_industrias_senales_1963_2000.csv').set_index('yyyymm').reindex(b.months)
disp=signals.dispersion.to_numpy(float)
rows=[]
for f in ('HML','Mom'):
    ret=b.monthly[f].to_numpy(float);y=(ret>.001).astype(int)
    recent=b.monthly[f].rolling(12,min_periods=12).sum().shift(2).to_numpy(float)
    vol=b.vol[f].shift(2).to_numpy(float)
    for st in b.starts:
        tr=np.arange(st-1);te=np.arange(st,st+60)
        z,_=b.prepare(tr,te)
        prices=z[:,b.groups.index('7_precios')]
        employment=z[:,b.groups.index('2_empleo')]
        stock=z[:,b.groups.index('8_bolsa')]
        money=z[:,b.groups.index('5_dinero_credito')]
        if f=='HML':
            models={'prices':prices[:,None],
                    'prices_employment':np.column_stack([prices,employment]),
                    'prices_employment_interaction':np.column_stack([prices,employment,prices*employment]),
                    'prices_stock':np.column_stack([prices,stock]),
                    'prices_stock_interaction':np.column_stack([prices,stock,prices*stock])}
        else:
            models={'factor12':recent[:,None],
                    'factor12_money':np.column_stack([recent,money]),
                    'factor12_money_interaction':np.column_stack([recent,money,recent*money]),
                    'factor12_vol_dispersion':np.column_stack([recent,vol,disp]),
                    'factor12_vol_dispersion_interaction':np.column_stack([recent,vol,disp,recent*disp])}
        for name,a in models.items():
            model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
            p=model.fit(a[tr],y[tr]).predict_proba(a[te])[:,1]
            for i,q in zip(te,p):rows.append((f,name,st,b.months[i],q,y[i],ret[i]))
d=pd.DataFrame(rows,columns=['factor','model','fold_start','month','p','label','return'])
d.to_csv(b.R/'mejores_familias_con_regimenes_2026.csv',index=False)
for (f,name),g in d.groupby(['factor','model']):
    g=g.sort_values('month');pos=(g.p>=.5).astype(float)
    strat=pos*g['return']-.001*pos.diff().abs().fillna(0)
    sharpe=float(np.sqrt(12)*strat.mean()/strat.std(ddof=1))
    foldauc=[roc_auc_score(x.label,x.p) for _,x in g.groupby('fold_start')]
    print(f,name,'auc',round(roc_auc_score(g.label,g.p),4),
          'loss',round(log_loss(g.label,g.p),4),'sharpe',round(sharpe,3),
          'folds',[round(x,3) for x in foldauc],flush=True)
