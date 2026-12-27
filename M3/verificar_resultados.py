"""Comprobaciones independientes de fechas, eventos y cifras publicadas."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE / 'resultados'
events = pd.read_csv(R / 'eventos_triple_barrera.csv')
pred = pd.read_csv(R / 'predicciones_triple_final.csv')
selection = json.loads((R / 'seleccion_descubrimiento.json').read_text(encoding='utf-8'))
report = json.loads((R / 'evaluacion_triple_final.json').read_text(encoding='utf-8'))
daily = pd.read_csv(HERE / 'datos/factores_diarios/factores_diarios_comunes.csv', parse_dates=['date'])
daily['month'] = daily.date.dt.to_period('M').astype(str)

assert len(events) == 646 and len(pred) == 376
assert events.groupby('factor').size().to_dict() == {'HML': 323, 'Mom': 323}
assert pred.groupby('factor').size().to_dict() == {'HML': 188, 'Mom': 188}
assert events[['month', 'factor']].duplicated().sum() == 0
assert all(d.n == 2 for d in pd.PeriodIndex(events.month, freq='M') - pd.PeriodIndex(events.snapshot, freq='M'))
assert (pd.to_datetime(events.first_day) <= pd.to_datetime(events.exit_day)).all()
assert (pd.to_datetime(events.exit_day) <= pd.to_datetime(events.last_day)).all()
assert (events.label == (events.return_event > 0).astype(int)).all()
assert (pred.n_entrenamiento >= 60).all()
assert all(selection['factores'][f]['seleccion'] == 'frecuencia' for f in ('HML', 'Mom'))

for factor in ('HML', 'Mom'):
    for row in events[events.factor == factor].itertuples():
        path = daily[daily.month == row.month]
        cumulative = path[factor].to_numpy(float).cumsum() / 100
        upper = np.flatnonzero(cumulative >= row.barrier_half_sigma)
        lower = np.flatnonzero(cumulative <= -row.barrier_half_sigma)
        first = min(int(upper[0]) if len(upper) else len(path),
                    int(lower[0]) if len(lower) else len(path), len(path)-1)
        assert str(path.date.iloc[first].date()) == row.exit_day
        assert np.isclose(cumulative[first], row.return_event)
        assert np.isclose(cumulative[-1], row.return_full_month)
    q = pred[pred.factor == factor]
    result = report['factores'][factor]
    assert np.isclose(q.return_full_month.mean() * 100, result['factor_mes_completo']['media_mensual_pct'])
    assert np.isclose((q.return_event * q.exposicion).mean() * 100,
                      result['barrera_filtrada']['media_mensual_pct'])

print('Verificación superada: 646 eventos, 376 predicciones, fechas y primera barrera, métricas y selección.')
