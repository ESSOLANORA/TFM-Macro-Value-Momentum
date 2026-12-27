"""Construye eventos mensuales de triple barrera con factores diarios.

No ejecuta modelos ni mira la reserva. Los factores son diferenciales diarios
académicos; se acumulan como P&L por unidad fija de nocional, sin componer.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DAILY = HERE / 'datos' / 'factores_diarios' / 'factores_diarios_comunes.csv'
MACRO = HERE / 'resultados' / 'panel_punto_en_tiempo.csv'
OUT = HERE / 'resultados' / 'eventos_triple_barrera.csv'


def make_events():
    daily = pd.read_csv(DAILY, parse_dates=['date'])
    daily['month'] = daily.date.dt.to_period('M').astype(str)
    macro = pd.read_csv(MACRO)
    rows = []
    for factor in ('HML', 'Mom'):
        month_group = {month: part for month, part in daily.groupby('month', sort=True)}
        month_sum = daily.groupby('month')[factor].sum() / 100
        for _, reference in macro[macro.factor == factor].iterrows():
            month = reference.month
            period = pd.Period(month, freq='M')
            history_months = [str(period - i) for i in range(13, 1, -1)]
            if any(m not in month_sum for m in history_months) or month not in month_group:
                continue
            sigma = float(month_sum.loc[history_months].std(ddof=1))
            if not np.isfinite(sigma) or sigma <= 0:
                continue
            path = month_group[month]
            path_returns = path[factor].to_numpy(float) / 100
            cumulative = np.cumsum(path_returns)
            upper, lower = 0.5 * sigma, -0.5 * sigma
            upper_hits = np.flatnonzero(cumulative >= upper)
            lower_hits = np.flatnonzero(cumulative <= lower)
            end_idx = len(cumulative) - 1
            first_upper = int(upper_hits[0]) if len(upper_hits) else end_idx + 1
            first_lower = int(lower_hits[0]) if len(lower_hits) else end_idx + 1
            exit_idx = min(first_upper, first_lower, end_idx)
            event_type = ('beneficio' if exit_idx == first_upper else
                          'perdida' if exit_idx == first_lower else 'tiempo')
            event_return = float(cumulative[exit_idx])
            rows.append({
                'month': month, 'snapshot': reference.snapshot, 'factor': factor,
                'unemployment': reference.unemployment,
                'inflation_yoy': reference.inflation_yoy,
                'fedfunds': reference.fedfunds,
                'credit_spread': reference.credit_spread,
                'factor_vol12': sigma * 100,
                'barrier_half_sigma': upper,
                'first_day': str(path.date.iloc[0].date()),
                'exit_day': str(path.date.iloc[exit_idx].date()),
                'last_day': str(path.date.iloc[-1].date()),
                'exit_type': event_type,
                'label': int(event_return > 0),
                'return_event': event_return,
                'return_full_month': float(cumulative[-1]),
            })
    events = pd.DataFrame(rows).sort_values(['factor', 'month'])
    assert len(events) == 646
    assert events[['unemployment', 'inflation_yoy', 'fedfunds', 'credit_spread', 'factor_vol12']].notna().all().all()
    assert (pd.to_datetime(events.first_day) <= pd.to_datetime(events.exit_day)).all()
    assert (pd.to_datetime(events.exit_day) <= pd.to_datetime(events.last_day)).all()
    events.to_csv(OUT, index=False)
    return events


if __name__ == '__main__':
    result = make_events()
    discovery = result[result.month < '2011-01']
    print('Eventos:', len(result), 'descubrimiento:', len(discovery))
    print(discovery.groupby(['factor', 'exit_type']).size())
