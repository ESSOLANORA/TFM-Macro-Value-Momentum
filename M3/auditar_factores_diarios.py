"""Compara series diarias oficiales con las mensuales sin mezclarlas."""
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

def read_daily(filename, column):
    with zipfile.ZipFile(HERE / 'datos' / 'factores_diarios' / filename) as z:
        lines = z.read(z.namelist()[0]).decode('latin1').splitlines()
    header = next(i for i, line in enumerate(lines) if line.strip().startswith(',') and column in line.split(','))
    body = []
    for line in lines[header + 1:]:
        first = line.split(',', 1)[0].strip()
        if len(first) != 8 or not first.isdigit():
            break
        body.append(line)
    frame = pd.read_csv(io.StringIO('date' + lines[header] + '\n' + '\n'.join(body)))
    frame = frame[['date', column]]
    frame['date'] = pd.to_datetime(frame['date'].astype(str), format='%Y%m%d')
    frame[column] = pd.to_numeric(frame[column], errors='coerce')
    frame = frame[frame[column] > -90].copy()
    return frame

ff = read_daily('ff5_daily.zip', 'HML')
mom = read_daily('mom_daily.zip', 'Mom')
joint = ff.merge(mom, on='date', validate='one_to_one').sort_values('date')
joint['month'] = joint.date.dt.to_period('M').astype(str)
joint.to_csv(HERE / 'datos' / 'factores_diarios' / 'factores_diarios_comunes.csv', index=False)
monthly_daily = joint.groupby('month')[['HML', 'Mom']].sum()
base = ROOT / 'exploracion_datos_tfm' / 'datos' / 'factors' / 'processed'
monthly = pd.read_csv(base / 'ff5_monthly.csv')[['date','HML']].merge(
    pd.read_csv(base / 'mom_monthly.csv')[['date','Mom']], on='date').set_index('date')
compare = monthly.join(monthly_daily, how='inner', lsuffix='_mensual', rsuffix='_suma_diaria')
report = {'n_dias': len(joint), 'primer_dia': str(joint.date.min().date()),
          'ultimo_dia': str(joint.date.max().date()), 'meses_comparados': len(compare)}
for factor in ['HML', 'Mom']:
    difference = compare[f'{factor}_mensual'] - compare[f'{factor}_suma_diaria']
    report[factor] = {'diferencia_absoluta_mediana_puntos_pct': float(difference.abs().median()),
                      'diferencia_absoluta_maxima_puntos_pct': float(difference.abs().max()),
                      'correlacion': float(compare[f'{factor}_mensual'].corr(compare[f'{factor}_suma_diaria']))}
(HERE / 'auditoria_diaria.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(report, indent=2, ensure_ascii=False))
