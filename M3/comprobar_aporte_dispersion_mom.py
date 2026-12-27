"""Compara el aporte de la dispersión a la predicción y a la exposición de Mom."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'resultados'
DELIVERY = ROOT.parent / 'Entrega_TFM'


def shadow_test():
    returns = pd.read_csv(
        ROOT.parent / 'exploracion_datos_tfm/datos/factors/processed/mom_monthly.csv',
        index_col='date',
    ).loc['1963-07':'2000-12', 'Mom'] / 100
    labels = returns.gt(.001).to_numpy()
    recent = returns.rolling(12).sum().shift(2).to_numpy()
    dispersion = pd.read_csv(
        RESULTS / 'regimenes_industrias_senales_1963_2000.csv', index_col='yyyymm'
    ).dispersion.reindex(returns.index).to_numpy()
    daily = pd.read_csv(ROOT / 'datos/factores_diarios/factores_diarios_comunes.csv')
    daily = daily[daily.month.between('1963-07', '2000-12')].sort_values('date')
    volatility = (
        (daily.Mom.rolling(252, min_periods=126).std() * np.sqrt(21))
        .groupby(daily.month).last().reindex(returns.index).shift(2).to_numpy()
    )
    starts = (150, 210, 270, 330, 390)

    def auc(*columns):
        features = np.column_stack(columns)
        predictions = []
        for start in starts:
            train = slice(0, start - 1)
            test = slice(start, start + 60)
            model = make_pipeline(
                SimpleImputer(strategy='median'), StandardScaler(),
                LogisticRegression(C=.1, max_iter=2000),
            )
            model.fit(features[train], labels[train])
            predictions.extend(model.predict_proba(features[test])[:, 1])
        return roc_auc_score(labels[150:], predictions)

    shifts = np.unique(np.linspace(24, len(returns) - 24, 200, dtype=int))
    summary = {}
    distributions = {}
    for name, base in [('retorno', (recent,)), ('retorno_y_volatilidad', (recent, volatility))]:
        reference = auc(*base)
        augmented = auc(*base, dispersion)
        gain = augmented - reference
        shadow = np.array([auc(*base, np.roll(dispersion, shift)) - reference for shift in shifts])
        distributions[name] = shadow
        summary[name] = dict(
            auc_base=reference, auc_con_dispersion=augmented, diferencia_auc=gain,
            percentil_95=float(np.quantile(shadow, .95)),
            sombras_iguales_o_superiores=int(np.sum(shadow >= gain)),
            total_sombras=len(shifts),
        )
    np.testing.assert_allclose(
        [summary['retorno_y_volatilidad']['auc_base'], summary['retorno_y_volatilidad']['auc_con_dispersion']],
        [.6096834622220088, .6065613141841587], atol=1e-10,
    )
    previous = json.loads((RESULTS / 'sombras_dispersion_mom_2026.json').read_text(encoding='utf-8'))
    np.testing.assert_allclose(
        [summary['retorno']['diferencia_auc'], summary['retorno']['percentil_95']],
        [previous['auc_gain'], previous['shadow_95']], atol=1e-10,
    )
    (RESULTS / 'sombras_dispersion_mom_con_volatilidad.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8'
    )
    print(json.dumps(summary, indent=2))
    pd.DataFrame(distributions, index=shifts).to_csv(
        RESULTS / 'mom_auc_por_sombra_circular.csv', index_label='desplazamiento_meses'
    )
    plot_shadows(summary, distributions)


def plot_shadows(summary, distributions):
    image = Image.new('RGB', (1600, 900), 'white')
    draw = ImageDraw.Draw(image)
    dark, muted, blue, orange = '#173448', '#455C6C', '#226199', '#A04D1C'

    def label(x, y, value, size=25, color=dark, bold=False, anchor='la'):
        font = ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf', size)
        draw.text((x, y), value, font=font, fill=color, anchor=anchor)

    def signed(value):
        return f'{value:+.4f}'.replace('.', ',').replace('-', '−')

    label(55, 33, 'Mom · la dispersión frente a las sombras circulares', 49, bold=True)
    label(57, 107, '200 copias desplazadas por comparación · cinco bloques de 1976 a 2000', 29, muted)
    pooled = np.concatenate(list(distributions.values()))
    step = .002
    bounds = np.arange(
        np.floor(pooled.min()/step)*step, np.ceil(pooled.max()/step)*step + step/2, step
    )
    counts = {name: np.histogram(values, bins=bounds)[0] for name, values in distributions.items()}
    max_count = max(int(values.max()) for values in counts.values())
    top, bottom = 315, 625
    for left, (name, title) in zip(
        (104, 895), [('retorno', 'Base: retorno reciente'), ('retorno_y_volatilidad', 'Base: retorno reciente y volatilidad')]
    ):
        right = left + 640

        def px(value):
            return left + (right-left)*(value-bounds[0])/(bounds[-1]-bounds[0])

        def py(count):
            return bottom - (bottom-top)*count/(max_count+3)

        result = summary[name]
        label(left, 198, title, 30, bold=True)
        label(left, 248, f"Real {signed(result['diferencia_auc'])}", 24, blue, True)
        label(left+290, 248, f"Percentil 95 {signed(result['percentil_95'])}", 24, orange, True)
        for count in range(0, max_count+1, 10):
            y = py(count)
            draw.line((left,y,right,y), fill='#D6E0E6', width=2)
            label(left-12, y, str(count), 19, muted, anchor='rm')
        for a,b,count in zip(bounds[:-1], bounds[1:], counts[name]):
            if count:
                draw.rectangle((px(a)+1,py(count),px(b)-1,bottom), fill='#C5D5DF')
        zero = px(0)
        draw.line((zero, top, zero, bottom), fill='#8498A6', width=2)
        actual = px(result['diferencia_auc'])
        draw.line((actual,top,actual,bottom), fill=blue, width=5)
        threshold = px(result['percentil_95'])
        for y in range(top,bottom,17):
            draw.line((threshold,y,threshold,min(y+10,bottom)), fill=orange, width=4)
        for tick in np.arange(np.ceil(bounds[0]/.01)*.01,bounds[-1]+1e-8,.01):
            label(px(tick), bottom+27, f'{tick:.2f}'.replace('.', ',').replace('-', '−'), 20, muted, anchor='mm')
        label((left+right)/2, 693, 'Cambio en AUC al añadir dispersión', 24, bold=True, anchor='mm')
        label(left, 730, f"{result['sombras_iguales_o_superiores']} de 200 sombras igualaron o superaron el dato real.", 22, muted)
    label(57, 798, 'Las barras cuentan cuántas sombras dieron cada cambio de AUC. A la derecha de cero, el AUC mejora.', 24, muted)
    label(57, 841, 'En ambas comparaciones, el resultado real quedó por debajo del percentil 95.', 26, bold=True)
    DELIVERY.mkdir(exist_ok=True)
    image.save(DELIVERY / 'Mom_sombras_circulares_dispersion.png')


def plot_return_difference():
    dev = pd.read_csv(RESULTS / 'riesgo_mom_desarrollo_mensual.csv', index_col='month')
    later = pd.read_csv(RESULTS / 'prueba_final_mom_meses.csv', index_col='mes')
    names = ['solo_volatilidad', 'volatilidad_y_dispersion']
    exposures = pd.concat([
        dev[['vol', 'vol_disp']].set_axis(names, axis=1),
        later[['vol_peso', 'candidata']].set_axis(names, axis=1),
    ])
    months = pd.period_range('1976-01', '2026-08', freq='M')
    assert exposures.index.tolist() == months.astype(str).tolist()
    monthly_returns = pd.concat([dev.r, later.r])
    net = exposures.mul(monthly_returns, axis=0) - .001 * exposures.diff().abs().fillna(0)
    difference = 100 * (net[names[1]] - net[names[0]])
    cumulative = difference.cumsum()
    years = months.year
    print('Desarrollo:', difference.iloc[:300].sum(), 'Posterior:', difference.iloc[300:].sum())
    print('Enero 2001:', difference.loc['2001-01'], 'Total:', cumulative.iloc[-1])
    print('Mayores aportes mensuales:', difference.nlargest(5).to_dict())
    print('Menores aportes mensuales:', difference.nsmallest(5).to_dict())
    boundaries = [0, 60, 120, 180, 240, 300, 360, 420, 480, 540, 608]
    blocks = [difference.iloc[a:b].sum() for a, b in zip(boundaries, boundaries[1:])]
    print('Aportes por bloque:', blocks)
    net.assign(diferencia_pp=difference, diferencia_acumulada_pp=cumulative).to_csv(
        RESULTS / 'mom_diferencia_rentabilidad_mensual.csv', index_label='mes'
    )

    image = Image.new('RGB', (1700, 1115), 'white')
    draw = ImageDraw.Draw(image)
    ink, muted, green, orange = '#173448', '#455C6C', '#007660', '#9E511D'

    def label(x, y, value, size=25, color=ink, bold=False, anchor='la'):
        font = ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf', size)
        draw.text((x, y), value, font=font, fill=color, anchor=anchor)

    def signed(value):
        return f'{value:+.1f}'.replace('.', ',').replace('-', '−')

    label(52, 33, 'Mom · ¿cuándo aportó el recorte por dispersión?', 49, bold=True)
    label(54, 100, 'Volatilidad y dispersión menos solo volatilidad · enero de 1976 a agosto de 2026', 29, muted)
    label(54, 167, 'Suma acumulada de las diferencias mensuales netas (puntos porcentuales)', 30, bold=True)
    left, right, top, bottom = 130, 1630, 268, 626

    def px(i):
        return left + (right-left)*i/len(months)

    low = 5 * np.floor(min(0, cumulative.min()) / 5)
    high = 5 * np.ceil(max(0, cumulative.max()) / 5)

    def py(value):
        return bottom - (bottom-top)*(value-low)/(high-low)

    split = px(300)
    draw.rectangle((left, top, split, bottom), fill='#EEF5F8')
    draw.rectangle((split, top, right, bottom), fill='#FCF5EA')
    label((left+split)/2, 234, 'Desarrollo · 1976–2000', 25, '#28649B', True, 'mm')
    label((split+right)/2, 234, 'Contraste exploratorio · 2001–ago. 2026', 25, orange, True, 'mm')
    for tick in np.arange(low, high+1, 5):
        draw.line((left, py(tick), right, py(tick)), fill='#A3B5BF' if tick == 0 else '#CDD8DE', width=2)
        label(left-12, py(tick), f'{tick:.0f}', 22, muted, anchor='rm')
    draw.line((split, top, split, bottom), fill='#758896', width=2)
    draw.line([(px(i), py(v)) for i, v in enumerate([0, *cumulative])], fill=green, width=5)
    for i, year in zip(boundaries[::2], [1976, 1986, 1996, 2006, 2016, 'ago. 2026']):
        label(px(i), 652, str(year), 22, muted, anchor='mm')
    label(54, 702, 'Aporte neto de cada bloque (puntos porcentuales)', 30, bold=True)
    bar_zero = 852
    bar_scale = 76 / max(abs(v) for v in blocks)
    draw.line((left, bar_zero, right, bar_zero), fill='#A3B5BF', width=2)
    for i, value in enumerate(blocks):
        x = (px(boundaries[i])+px(boundaries[i+1])) / 2
        y = bar_zero - bar_scale*value
        color = green if value >= 0 else orange
        draw.rectangle((x-27, min(y, bar_zero), x+27, max(y, bar_zero)), fill=color)
        label(x, y-18 if value >= 0 else y+18, signed(value), 21, color, True, 'mm')
        label(x, 969, f'{years[boundaries[i]]}–{str(years[boundaries[i+1]-1])[-2:]}', 21, muted, anchor='mm')
    label(54, 1019, 'Cada punto suma la diferencia mensual desde enero de 1976. Un tramo ascendente favorece al recorte.', 24, muted)
    label(54, 1060, 'Coste simulado de 0,1 % por cada cambio completo de posición. Diferencias sumadas, sin capitalización.', 24, muted)
    DELIVERY.mkdir(exist_ok=True)
    image.save(DELIVERY / 'Mom_diferencia_acumulada_dispersion.png')


if __name__ == '__main__':
    plot_return_difference()
    shadow_test()
