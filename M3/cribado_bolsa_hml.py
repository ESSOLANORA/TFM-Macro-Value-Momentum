"""Compara el componente de bolsa y sus series en el desarrollo de HML."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

M3 = Path(__file__).resolve().parent
RESULTS = M3 / 'resultados'
MONTHS = pd.period_range('1963-07', '2000-12', freq='M').astype(str)
STARTS = (150, 210, 270, 330, 390)
STOCK = '8_bolsa'
PRICES = '7_precios'


def load_inputs():
    raw = pd.read_csv(M3/'datos/fred_md/2026-09-md.csv', skiprows=[1])
    raw.index = pd.to_datetime(raw.pop('sasdate')).dt.to_period('M').astype(str)
    raw = raw.loc[:MONTHS[-1]]
    meta = pd.read_csv(RESULTS/'reanalisis_1963_metadatos.csv')
    meta = meta[meta.family.isin([PRICES, STOCK])]
    series = {}
    for row in meta.itertuples():
        s = raw[row.series]
        if row.tcode in (4, 5, 6):
            s = np.log(s.where(s > 0))
        if row.tcode in (2, 3, 5, 6):
            s = s.diff()
        if row.tcode in (3, 6):
            s = s.diff()
        if row.tcode == 7:
            s = s.pct_change(fill_method=None).diff()
        series[row.series] = s.shift(row.release_lag_months).ffill().rolling(3, min_periods=1).mean()
    return pd.DataFrame(series).loc[MONTHS], meta


def component(frame, end):
    pca = PCA(n_components=1).fit(frame[:end])
    return pca.transform(frame).ravel()


def fit_predict(data, y, start):
    end = start-1
    data = StandardScaler().fit(data[:end]).transform(data)
    model = LogisticRegression(C=.1, max_iter=2000).fit(data[:end], y[:end])
    return model.predict_proba(data[start:start+60])[:, 1]


def main():
    table, meta = load_inputs()
    ret = pd.read_csv(M3.parent/'exploracion_datos_tfm/datos/factors/processed/ff5_monthly.csv', index_col='date').loc[MONTHS, 'HML']/100
    y = (ret.to_numpy() > .001).astype(int)
    pred, coverage = [], []
    for start in STARTS:
        end = start-1
        train = table.iloc[:end]
        cov = train.notna().mean()
        for series in meta.loc[meta.family.eq(STOCK), 'series']:
            coverage.append((MONTHS[start], series, cov[series]))
        fields = cov[cov >= .8].index
        x = table[fields].fillna(train[fields].median())
        x = x.clip(x.iloc[:end].quantile(.01), x.iloc[:end].quantile(.99), axis=1)
        z = pd.DataFrame(StandardScaler().fit(x.iloc[:end]).transform(x), columns=fields)
        groups = meta.set_index('series').loc[fields, 'family']
        price = component(z.loc[:, groups.eq(PRICES)].to_numpy(), end)
        stock = component(z.loc[:, groups.eq(STOCK)].to_numpy(), end)
        inputs = {'precios': price[:, None], 'bolsa': stock[:, None],
                  'precios + bolsa': np.column_stack([price,stock])}
        for col in groups[groups.eq(STOCK)].index:
            inputs[col] = z[[col]].to_numpy()
            inputs['precios + '+col] = np.column_stack([price, z[col]])
        for name, a in inputs.items():
            for idx, prob in zip(range(start,start+60), fit_predict(a, y, start)):
                pred.append((name, MONTHS[idx], MONTHS[start], y[idx], prob, ret.iloc[idx]))
    d = pd.DataFrame(pred, columns=['modelo','mes','bloque','y','p','ret'])
    cv = pd.DataFrame(coverage, columns=['bloque','serie','cobertura'])
    cv.to_csv(RESULTS/'cribado_bolsa_hml_cobertura.csv', index=False)
    d.to_csv(RESULTS/'cribado_bolsa_hml_predicciones.csv', index=False)
    base = d[d.modelo.eq('precios')]
    rows = []
    rng = np.random.default_rng(42)
    ix = ((rng.integers(0, 60, (2000,5,5,1)) + np.arange(12)) % 60
          + np.arange(5)[None,:,None,None]*60).reshape(2000,300)
    base_auc = np.array([roc_auc_score(base.y.to_numpy()[i],base.p.to_numpy()[i]) for i in ix])
    for name,g in d.groupby('modelo', sort=False):
        if len(g)!=300:
            continue
        position = g.p.ge(.5).astype(float)
        net = position*g.ret - .001*position.diff().abs().fillna(0)
        aucs = np.array([roc_auc_score(b.y,b.p) for _,b in g.groupby('bloque')])
        reference = np.array([roc_auc_score(b.y,b.p) for _,b in base.groupby('bloque')])
        changes = np.array([roc_auc_score(g.y.to_numpy()[i],g.p.to_numpy()[i]) for i in ix])-base_auc
        rows.append((name,roc_auc_score(g.y,g.p),log_loss(g.y,g.p),
                     np.sqrt(12)*net.mean()/net.std(),sum(aucs>reference+1e-12),
                     *aucs,*np.quantile(changes,[.025,.975])))
    results = pd.DataFrame(rows,columns=['modelo','auc','logloss','sharpe','mejora_bloques',
                                        'b1','b2','b3','b4','b5','delta_auc_li95','delta_auc_ls95'])
    results.to_csv(RESULTS/'cribado_bolsa_hml_metricas.csv',index=False)
    print(results.round(4).to_string(index=False))
    print(cv.pivot(index='serie',columns='bloque',values='cobertura').round(3))


if __name__ == '__main__':
    main()
