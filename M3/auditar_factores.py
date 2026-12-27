"""Auditoría descriptiva reproducible; no entrena ni evalúa el metamodelo."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'exploracion_datos_tfm' / 'datos' / 'factors' / 'processed'
ff = pd.read_csv(BASE / 'ff5_monthly.csv')
mom = pd.read_csv(BASE / 'mom_monthly.csv')
df = ff[['date', 'HML']].merge(mom[['date', 'Mom']], on='date', validate='one_to_one')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')
assert df['date'].is_unique and df[['HML', 'Mom']].notna().all().all()

def summary(part):
    return {
        'n_meses': len(part),
        'inicio': part['date'].min().strftime('%Y-%m'),
        'fin': part['date'].max().strftime('%Y-%m'),
        'HML_media_porcentual_mensual': round(float(part.HML.mean()), 4),
        'HML_desviacion_porcentual_mensual': round(float(part.HML.std()), 4),
        'Mom_media_porcentual_mensual': round(float(part.Mom.mean()), 4),
        'Mom_desviacion_porcentual_mensual': round(float(part.Mom.std()), 4),
    }

report = {
    'factor_comun': summary(df),
    'ventana_vintages_desde_1999_08': summary(df[df.date >= '1999-08-01']),
    'descubrimiento_candidato_1999_08_a_2010_12': summary(df[(df.date >= '1999-08-01') & (df.date < '2011-01-01')]),
    'reserva_candidata_desde_2011_01': summary(df[df.date >= '2011-01-01']),
    'nota': 'Descriptivo. No demuestra capacidad predictiva ni mejora de Sharpe. Los cortes son candidatos sujetos a cobertura y disponibilidad real de los vintages.'
}
out = Path(__file__).with_name('auditoria_factores.json')
out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(report, indent=2, ensure_ascii=False))
