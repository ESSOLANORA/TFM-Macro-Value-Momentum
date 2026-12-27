"""Prototipo reproducible de la sublínea 2.B con vintages FRED-MD.

Especificación fijada antes de evaluar 2011-2026. El archivo de resultados
se genera una sola vez; no se buscan hiperparámetros sobre la reserva.
"""
import io
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / 'datos' / 'fred_md'
OUT = Path(__file__).resolve().parent / 'resultados'
OUT.mkdir(exist_ok=True)
START_TEST = pd.Period('2011-01', freq='M')
FEATURES = ['unemployment', 'inflation_yoy', 'fedfunds', 'credit_spread', 'factor_vol12']


def vintages():
    result = {}
    for path in sorted(DATA.glob('*.zip')):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                match = re.search(r'(\d{4})[-_]?(?:m)?(\d{2})\.csv$', name, re.I)
                if match:
                    key = pd.Period(f'{match.group(1)}-{match.group(2)}', freq='M')
                    result[key] = (path, name)
    for path in sorted(DATA.glob('*.csv')):
        match = re.search(r'(\d{4}-\d{2})(?:-md)?\.csv$', path.name, re.I)
        if match:
            result[pd.Period(match.group(1), freq='M')] = (path, None)
    return result


def read_vintage(ref):
    path, member = ref
    if member:
        with zipfile.ZipFile(path) as archive:
            raw = archive.read(member)
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    else:
        df = pd.read_csv(path, low_memory=False)
    df = df[df['sasdate'].astype(str).str.match(r'^\d{1,2}/\d{1,2}/\d{4}$')].copy()
    df['period'] = pd.to_datetime(df['sasdate'], format='%m/%d/%Y', errors='coerce').dt.to_period('M')
    df = df.dropna(subset=['period']).set_index('period')
    for col in ['UNRATE', 'CPIAUCSL', 'FEDFUNDS', 'BAA', 'AAA']:
        if col not in df:
            raise ValueError(f'{path.name}: falta {col}')
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def macro_row(df, snapshot):
    # Ninguna observación posterior al mes de la instantánea se usa.
    df = df.loc[df.index <= snapshot]
    values = {}
    for col, key in [('UNRATE', 'unemployment'), ('FEDFUNDS', 'fedfunds')]:
        s = df[col].dropna()
        values[key] = float(s.iloc[-1]) if len(s) else np.nan
    prices = df['CPIAUCSL'].dropna()
    if len(prices) and prices.index[-1] - 12 in prices.index:
        values['inflation_yoy'] = float(100 * (prices.iloc[-1] / prices.loc[prices.index[-1] - 12] - 1))
    else:
        values['inflation_yoy'] = np.nan
    credit = (df['BAA'] - df['AAA']).dropna()
    values['credit_spread'] = float(credit.iloc[-1]) if len(credit) else np.nan
    return values


def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1 / (1 + np.exp(-z))


def fit_logit(x, y):
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1
    z = (x - mu) / sd
    z = np.column_stack([np.ones(len(z)), z])
    beta = np.zeros(z.shape[1])
    penalty = np.diag([0] + [1] * (z.shape[1] - 1))
    for _ in range(50):
        p = sigmoid(z @ beta)
        gradient = z.T @ (p - y) + penalty @ beta
        weight = np.maximum(p * (1 - p), 1e-8)
        hessian = z.T @ (z * weight[:, None]) + penalty
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta, mu, sd


def metrics(returns, positions):
    returns = np.asarray(returns, float)
    positions = np.asarray(positions, float)
    traded = positions * returns
    turnover = np.abs(np.diff(np.r_[0, positions])).sum()
    net10 = traded - 0.001 * np.abs(np.diff(np.r_[0, positions]))
    def sharpe(x):
        sd = np.std(x, ddof=1)
        return float(np.mean(x) / sd * np.sqrt(12)) if sd > 0 else None
    return {
        'n_meses': int(len(returns)),
        'exposicion_media': round(float(positions.mean()), 4),
        'media_mensual_pct': round(float(traded.mean() * 100), 4),
        'volatilidad_mensual_pct': round(float(np.std(traded, ddof=1) * 100), 4),
        'sharpe_bruto': round(sharpe(traded), 4) if sharpe(traded) is not None else None,
        'sharpe_con_10pb_por_cambio': round(sharpe(net10), 4) if sharpe(net10) is not None else None,
        'cambios_exposicion': int(turnover),
    }


def main():
    refs = vintages()
    ff = pd.read_csv(ROOT / 'exploracion_datos_tfm/datos/factors/processed/ff5_monthly.csv')
    mom = pd.read_csv(ROOT / 'exploracion_datos_tfm/datos/factors/processed/mom_monthly.csv')
    factors = ff[['date', 'HML']].merge(mom[['date', 'Mom']], on='date', validate='one_to_one')
    factors['period'] = pd.PeriodIndex(factors['date'], freq='M')
    factors = factors.set_index('period').sort_index()
    first = pd.Period('1999-10', freq='M')
    last = factors.index.max()
    rows = []
    missing = []
    for month in pd.period_range(first, last, freq='M'):
        snapshot = month - 2  # vintage m publicada después de m; margen de un mes adicional
        if snapshot not in refs:
            missing.append(str(snapshot))
            continue
        macro = macro_row(read_vintage(refs[snapshot]), snapshot)
        for factor in ['HML', 'Mom']:
            # La serie publicada del factor puede tener retraso; excluir t-1.
            history = factors.loc[factors.index <= month - 2, factor].tail(12)
            if len(history) != 12:
                continue
            row = dict(month=str(month), snapshot=str(snapshot), factor=factor,
                       factor_vol12=float(history.std()), outcome=float(factors.loc[month, factor] / 100))
            row.update(macro)
            rows.append(row)
    panel = pd.DataFrame(rows)
    if missing:
        raise ValueError(f'Faltan {len(missing)} vintages; primeros: {missing[:8]}')
    if panel[FEATURES].isna().any().any():
        raise ValueError('Hay predictores ausentes; documentar y resolver antes de evaluar')
    if (OUT / 'evaluacion_reserva.json').exists():
        raise FileExistsError('La reserva ya se evaluó: no volver a ejecutarla ni optimizar la regla con ella.')

    panel.to_csv(OUT / 'panel_punto_en_tiempo.csv', index=False)
    report = {'configuracion': {'reserva_desde': str(START_TEST), 'vintage_retraso_meses': 2,
              'predictores': FEATURES, 'etiqueta': 'rendimiento_factor_mes_actual_positivo',
              'modelo': 'logit L2 penalizacion 1, ajuste creciente', 'umbral': 0.5,
              'historial_minimo_meses': 60, 'retraso_etiqueta_meses': 1,
              'coste_sensibilidad_pb_por_cambio': 10},
              'cobertura': {'vintages': len(refs), 'panel_filas': len(panel),
                            'primer_mes': panel.month.min(), 'ultimo_mes': panel.month.max()},
              'factores': {}}
    predictions = []
    for factor in ['HML', 'Mom']:
        part = panel[panel.factor == factor].copy().reset_index(drop=True)
        part['period'] = pd.PeriodIndex(part.month, freq='M')
        for _, current in part.iterrows():
            month = current['period']
            if month < START_TEST:
                continue
            # En t se conocen prudentemente etiquetas hasta t-2.
            train = part[part.period <= month - 2]
            if len(train) < 60:
                raise ValueError('Historial de entrenamiento insuficiente')
            x = train[FEATURES].to_numpy(float)
            y = (train.outcome.to_numpy(float) > 0).astype(float)
            beta, mu, sd = fit_logit(x, y)
            xnew = current[FEATURES].to_numpy(float)
            prob = float(sigmoid(np.r_[1, (xnew - mu) / sd] @ beta))
            predictions.append({'factor': factor, 'month': str(month), 'snapshot': current.snapshot,
                                'probabilidad': prob, 'exposicion': int(prob >= 0.5),
                                'retorno_factor': float(current.outcome), 'n_entrenamiento': len(train)})
        pred = [p for p in predictions if p['factor'] == factor]
        returns = [p['retorno_factor'] for p in pred]
        selected = [p['exposicion'] for p in pred]
        report['factores'][factor] = {
            'constante': metrics(returns, np.ones(len(returns))),
            'filtrado': metrics(returns, selected),
        }
    pd.DataFrame(predictions).to_csv(OUT / 'predicciones_reserva.csv', index=False)
    (OUT / 'evaluacion_reserva.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
