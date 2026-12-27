"""Selección CPCV solo en 1999-2010; no lee retornos de la reserva.

Cinco bloques cronológicos, dos bloques de prueba por partición (10
combinaciones), un mes de purga y tres meses de embargo. Criterio: log-loss.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
INFILE = HERE / 'resultados' / 'eventos_triple_barrera.csv'
OUT = HERE / 'resultados' / 'seleccion_integrada.json'
FEATURES = ['unemployment', 'inflation_yoy', 'fedfunds', 'credit_spread', 'factor_vol12']


def model(name):
    if name == 'logistica':
        return make_pipeline(ColumnTransformer([('macro_pca', make_pipeline(StandardScaler(), PCA(n_components=2)), [0, 1, 2, 3]), ('vol', StandardScaler(), [4])]), LogisticRegression(C=1, max_iter=500, random_state=17))
    if name == 'ebm':
        return ExplainableBoostingClassifier(interactions=2, max_rounds=100,
                outer_bags=1, validation_size=0, min_samples_leaf=5,
                n_jobs=1, random_state=17)
    if name == 'lightgbm':
        return LGBMClassifier(n_estimators=50, num_leaves=3, max_depth=2,
                min_child_samples=15, learning_rate=0.05, verbosity=-1,
                n_jobs=1, random_state=17)
    raise ValueError(name)


def folds(n):
    blocks = np.array_split(np.arange(n), 5)
    for pair in itertools.combinations(range(5), 2):
        test = np.concatenate([blocks[k] for k in pair])
        excluded = set(test.tolist())
        for k in pair:
            left, right = int(blocks[k][0]), int(blocks[k][-1])
            excluded.update(range(max(0, left - 1), min(n, right + 5)))
        train = np.array([i for i in range(n) if i not in excluded], dtype=int)
        if len(train) < 40:
            raise ValueError('Entrenamiento CPCV insuficiente')
        yield pair, train, test


def main():
    if OUT.exists():
        raise FileExistsError('La selección de descubrimiento ya existe; conserva el registro original.')
    panel = pd.read_csv(INFILE)
    report = {'periodo': '1999-10 a 2010-12', 'bloques': 5,
              'bloques_test_por_split': 2, 'splits': 10,
              'purga_meses': 1, 'embargo_meses': 3,
              'criterio': 'log_loss_media; empate <=0.01 favorece modelo sencillo',
              'logistica': 'cuatro indicadores macro estandarizados, PCA2, volatilidad separada, L2 C=1',
              'factores': {}}
    for factor in ('HML', 'Mom'):
        data = panel[(panel.factor == factor) & (panel.month < '2011-01')].sort_values('month')
        x = data[FEATURES].to_numpy(float)
        y = data.label.to_numpy(int)
        assert len(data) == 135
        results = {}
        for name in ('frecuencia', 'logistica', 'ebm', 'lightgbm'):
            scores = []
            for pair, train, test in folds(len(data)):
                if name == 'frecuencia':
                    p = np.repeat(y[train].mean(), len(test))
                else:
                    estimator = model(name)
                    estimator.fit(x[train], y[train])
                    p = estimator.predict_proba(x[test])[:, 1]
                p = np.clip(p, 1e-6, 1 - 1e-6)
                scores.append({'test_bloques': list(pair), 'n_train': len(train),
                               'n_test': len(test),
                               'log_loss': float(log_loss(y[test], p, labels=[0, 1])),
                               'brier': float(brier_score_loss(y[test], p))})
                print(f'{factor} {name} {pair} logloss={scores[-1]["log_loss"]:.3f}', flush=True)
            results[name] = {'log_loss_media': float(np.mean([s['log_loss'] for s in scores])),
                             'brier_medio': float(np.mean([s['brier'] for s in scores])),
                             'folds': scores}
        best = min(results, key=lambda name: results[name]['log_loss_media'])
        if results['logistica']['log_loss_media'] <= results[best]['log_loss_media'] + 0.01:
            best = 'logistica'
        report['factores'][factor] = {'modelos': results, 'seleccion': best,
                                     'n_descubrimiento': len(data),
                                     'tasa_positiva': float(y.mean())}
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({f: {'seleccion': v['seleccion'],
                          'log_loss': {m: round(x['log_loss_media'], 4) for m, x in v['modelos'].items()}}
                      for f, v in report['factores'].items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()
