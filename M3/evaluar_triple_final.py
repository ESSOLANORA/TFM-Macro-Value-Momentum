"""Evaluación final del experimento diario, tras selección en descubrimiento."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

HERE = Path(__file__).resolve().parent
OUTDIR = HERE / 'resultados'
START = pd.Period('2011-01', freq='M')


def stats(x, exposure):
    x = np.asarray(x, float)
    exposure = np.asarray(exposure, float)
    used = x * exposure
    changes = np.abs(np.diff(np.r_[0, exposure]))
    net = used - changes * 0.001
    def sharpe(values):
        sd = values.std(ddof=1)
        return float(np.sqrt(12) * values.mean() / sd) if sd > 0 else None
    equity = np.cumsum(used)
    drawdown = equity - np.maximum.accumulate(np.r_[0, equity])[1:]
    return {'meses': len(x), 'exposicion_media': float(exposure.mean()),
            'media_mensual_pct': float(100 * used.mean()),
            'volatilidad_mensual_pct': float(100 * used.std(ddof=1)),
            'sharpe_bruto': sharpe(used),
            'sharpe_10pb_por_cambio': sharpe(net),
            'cambios_exposicion': int(changes.sum()),
            'drawdown_aditivo_maximo_pct': float(100 * drawdown.min())}


def block_ci(a, b, seed=41, replicates=2000, block=12):
    """IC descriptivo de la diferencia de Sharpe con bootstrap circular por bloques."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    n = len(a)
    delta = []
    for _ in range(replicates):
        starts = rng.integers(0, n, size=int(np.ceil(n / block)))
        indices = np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]
        sa = stats(a[indices], np.ones(n))['sharpe_bruto']
        sb = stats(b[indices], np.ones(n))['sharpe_bruto']
        if sa is not None and sb is not None:
            delta.append(sa - sb)
    return [float(v) for v in np.quantile(delta, [0.025, 0.975])]


def main():
    output = OUTDIR / 'evaluacion_triple_final.json'
    if output.exists():
        raise FileExistsError('La evaluación final ya existe; no se vuelve a consultar la reserva.')
    selected = json.loads((OUTDIR / 'seleccion_descubrimiento.json').read_text(encoding='utf-8'))
    events = pd.read_csv(OUTDIR / 'eventos_triple_barrera.csv')
    report = {'periodo': '2011-01 a 2026-08', 'metodo': 'origen creciente; frecuencia positiva hasta t-2',
              'criterio_seleccion': 'CPCV en descubrimiento 1999-10 a 2010-12, menor log-loss',
              'advertencia': 'Reserva consultada anteriormente en el experimento mensual; confirmación estricta no independiente.',
              'factores': {}}
    all_predictions = []
    for factor in ('HML', 'Mom'):
        if selected['factores'][factor]['seleccion'] != 'frecuencia':
            raise ValueError('Este evaluador corresponde exclusivamente a la referencia de frecuencia seleccionada.')
        frame = events[events.factor == factor].sort_values('month').copy()
        frame['period'] = pd.PeriodIndex(frame.month, freq='M')
        rows = []
        for _, row in frame[frame.period >= START].iterrows():
            training = frame[frame.period <= row.period - 2]
            if len(training) < 60:
                raise ValueError('Insuficientes etiquetas conocidas')
            probability = float(training.label.mean())
            rows.append({'factor': factor, 'month': row.month, 'probabilidad': probability,
                         'etiqueta': int(row.label), 'exposicion': int(probability >= 0.5),
                         'return_event': float(row.return_event),
                         'return_full_month': float(row.return_full_month),
                         'exit_type': row.exit_type, 'n_entrenamiento': len(training)})
        pred = pd.DataFrame(rows)
        all_predictions.append(pred)
        report['factores'][factor] = {
            'modelo_seleccionado': 'frecuencia',
            'log_loss': float(log_loss(pred.etiqueta, pred.probabilidad, labels=[0, 1])),
            'brier': float(brier_score_loss(pred.etiqueta, pred.probabilidad)),
            'salidas': pred.exit_type.value_counts().to_dict(),
            'factor_mes_completo': stats(pred.return_full_month, np.ones(len(pred))),
            'barrera_siempre': stats(pred.return_event, np.ones(len(pred))),
            'barrera_filtrada': stats(pred.return_event, pred.exposicion),
            'ic95_sharpe_barrera_menos_mes_completo': block_ci(pred.return_event, pred.return_full_month),
        }
    pd.concat(all_predictions).to_csv(OUTDIR / 'predicciones_triple_final.csv', index=False)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
