"""Contrasta las métricas por bloque a partir de las tablas públicas."""
from pathlib import Path
import csv

BASE = Path(__file__).resolve().parent / "M3" / "resultados"


def leer(nombre):
    with (BASE / nombre).open(encoding="utf-8-sig", newline="") as fichero:
        return list(csv.DictReader(fichero))


def main():
    hml = leer("explicacion_hml_por_periodo.csv")
    mom = leer("prueba_final_mom_metricas.csv")
    reglas = ("vol_peso", "candidata")
    series = [{r["bloque"]: r for r in mom if r["regla"] == regla
               and float(r["coste"]) == 0.001} for regla in reglas]
    base, ajuste = series
    bloques = sorted(set(base) - {"total"})
    if len(bloques) != 5 or set(ajuste) != set(base):
        raise ValueError("Faltan bloques comparables")
    for tabla in series:
        if sum(int(tabla[b]["n"]) for b in bloques) != int(tabla["total"]["n"]) or int(tabla["total"]["n"]) != 308:
            raise ValueError("Calendario de Mom incompleto")
    if sum(int(r["n"]) for r in hml) != 308:
        raise ValueError("Calendario de HML incompleto")
    for r in hml:
        print("HML desde", int(float(r["periodo"])), "AUC", round(float(r["auc"]), 3))
    for nombre, tabla in zip(reglas, series):
        t = tabla["total"]
        print(nombre, "volatilidad anual", format(float(t["vol_anual"]), ".2%"),
              "Sharpe", round(float(t["sharpe"]), 3))
    print("Bloques con menor volatilidad", sum(float(ajuste[b]["vol_anual"]) < float(base[b]["vol_anual"]) for b in bloques))
    print("Bloques con mayor retorno medio", sum(float(ajuste[b]["media_anual"]) > float(base[b]["media_anual"]) for b in bloques))


if __name__ == "__main__":
    main()
