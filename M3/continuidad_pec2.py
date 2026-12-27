"""Análisis principal de M3 según los objetivos específicos de PEC2.

Variables macro históricas -> PCA dentro de cada entrenamiento -> logística
regularizada por factor -> decisión mensual. La evaluación 2011-2026 es
exploratoria porque ese periodo ya se consultó en iteraciones anteriores.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
OUT = HERE / 'resultados'
PANEL = OUT / 'panel_punto_en_tiempo.csv'
MACRO = ['unemployment', 'inflation_yoy', 'fedfunds', 'credit_spread']
START = pd.Period('2011-01', freq='M')


def model():
    return make_pipeline(StandardScaler(), PCA(n_components=2),
                         LogisticRegression(C=1, max_iter=500, random_state=17))


def score(returns, positions):
    x = np.asarray(returns, float) * np.asarray(positions, float)
    return {'n': len(x), 'exposicion': float(np.mean(positions)),
            'media_mensual_pct': float(x.mean() * 100),
            'volatilidad_mensual_pct': float(x.std(ddof=1) * 100),
            'sharpe': float(np.sqrt(12) * x.mean() / x.std(ddof=1))}


def main():
    result_file = OUT / 'continuidad_pec2_resultados.json'
    if result_file.exists():
        raise FileExistsError('El análisis de continuidad ya se ejecutó; se conserva la salida.')
    panel = pd.read_csv(PANEL)
    results = {'design': 'PEC2: 4 variables macro -> 2 PCA -> logística L2 por factor',
               'test_status': 'exploratorio: 2011-2026 consultado antes',
               'factors': {}}
    predictions = []
    for factor in ('HML', 'Mom'):
        data = panel[panel.factor == factor].sort_values('month').copy()
        data['period'] = pd.PeriodIndex(data.month, freq='M')
        discovery = data[data.period < START]
        x = discovery[MACRO].to_numpy(float)
        y = (discovery.outcome.to_numpy(float) > 0).astype(int)
        # Tres pruebas de avance temporal; PCA y escala se ajustan en cada fold.
        folds = [(60, 85), (85, 110), (110, 135)]
        validation = []
        for end_train, end_test in folds:
            fit = model().fit(x[:end_train], y[:end_train])
            p = fit.predict_proba(x[end_train:end_test])[:, 1]
            baseline = np.repeat(y[:end_train].mean(), len(p))
            validation.append({
                'train': end_train, 'test': end_test - end_train,
                'pca_log_loss': float(log_loss(y[end_train:end_test], p, labels=[0, 1])),
                'frequency_log_loss': float(log_loss(y[end_train:end_test], baseline, labels=[0, 1])),
            })
        rows = []
        for _, current in data[data.period >= START].iterrows():
            month = current.period
            train = data[data.period <= month - 2]
            xx = train[MACRO].to_numpy(float)
            yy = (train.outcome.to_numpy(float) > 0).astype(int)
            fit = model().fit(xx, yy)
            prob = float(fit.predict_proba(current[MACRO].to_numpy(float).reshape(1, -1))[0, 1])
            rows.append({'factor': factor, 'month': str(month), 'probability': prob,
                         'position': int(prob >= 0.5), 'return': float(current.outcome),
                         'label': int(current.outcome > 0), 'n_train': len(train)})
        pred = pd.DataFrame(rows)
        predictions.append(pred)
        returns = pred['return'].to_numpy(float)
        results['factors'][factor] = {
            'discovery_walkforward': validation,
            'discovery_mean_pca_log_loss': float(np.mean([r['pca_log_loss'] for r in validation])),
            'discovery_mean_frequency_log_loss': float(np.mean([r['frequency_log_loss'] for r in validation])),
            'test_log_loss': float(log_loss(pred.label, pred.probability, labels=[0, 1])),
            'test_brier': float(brier_score_loss(pred.label, pred.probability)),
            'constant': score(returns, np.ones(len(pred))),
            'filtered': score(returns, pred.position),
        }
    pd.concat(predictions).to_csv(OUT / 'continuidad_pec2_predicciones.csv', index=False)
    result_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
