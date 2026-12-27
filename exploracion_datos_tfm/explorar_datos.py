"""Inventaría y resume ficheros locales de series financieras y macroeconómicas.

Solo lee las fuentes; guarda tablas de resumen en resultados/ y no altera los datos.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover - instrucciones de entorno
    raise SystemExit(
        "Falta pandas. Instala las dependencias con: python -m pip install -r requirements.txt"
    ) from exc


SUPPORTED = {".parquet", ".csv", ".xlsx", ".xls"}


def parse_date_column(frame: pd.DataFrame) -> tuple[str | None, pd.Series | None]:
    """Detecta una columna temporal conocida o prueba con la primera columna."""
    if frame.empty or len(frame.columns) == 0:
        return None, None
    known = {"date", "timestamp", "month", "observation_date", "fecha", "time"}
    candidates = [c for c in frame.columns if str(c).strip().lower() in known]
    if not candidates:
        candidates = [frame.columns[0]]
    for column in candidates:
        values = frame[column]
        raw = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
        eight_digits = raw.str.fullmatch(r"\d{8}", na=False)
        six_digits = raw.str.fullmatch(r"\d{6}", na=False)
        needed = max(2, int(len(values) * 0.5))
        # Evita que pandas interprete enteros YYYYMM como nanosegundos desde 1970.
        if eight_digits.sum() >= needed:
            parsed = pd.to_datetime(raw.where(eight_digits), format="%Y%m%d", errors="coerce")
        elif six_digits.sum() >= needed:
            parsed = pd.to_datetime(raw.where(six_digits), format="%Y%m", errors="coerce")
        else:
            parsed = pd.to_datetime(values, errors="coerce")
        if parsed.notna().sum() >= max(2, int(len(values) * 0.5)):
            return str(column), parsed
    return None, None


def approximate_frequency(dates: pd.Series | None) -> str:
    if dates is None:
        return "no detectada"
    clean = pd.Series(dates.dropna().unique()).sort_values()
    if len(clean) < 3:
        return "insuficientes fechas"
    gaps = clean.diff().dropna().dt.total_seconds() / 86400
    median_days = float(gaps.median())
    if median_days <= 2:
        return "diaria (aprox.)"
    if median_days <= 10:
        return "semanal (aprox.)"
    if median_days <= 45:
        return "mensual (aprox.)"
    if median_days <= 130:
        return "trimestral (aprox.)"
    return f"otra (mediana {median_days:.0f} días)"


def read_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False, na_values=["."])
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Formato no admitido: {suffix}")


def discover_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)


def inspect_file(path: Path, origin: str) -> tuple[dict, list[dict]]:
    frame = read_file(path)
    date_name, dates = parse_date_column(frame)
    start = dates.min() if dates is not None else pd.NaT
    end = dates.max() if dates is not None else pd.NaT
    missing_pct = float(frame.isna().to_numpy().sum() / max(1, frame.size) * 100)
    inventory = {
        "origen": origin,
        "archivo": str(path),
        "filas": int(frame.shape[0]),
        "columnas": int(frame.shape[1]),
        "columna_fecha": date_name or "",
        "fecha_inicial": start.strftime("%Y-%m-%d") if pd.notna(start) else "",
        "fecha_final": end.strftime("%Y-%m-%d") if pd.notna(end) else "",
        "frecuencia_aproximada": approximate_frequency(dates),
        "ausentes_pct_archivo": round(missing_pct, 2),
        "variables": ", ".join(map(str, frame.columns)),
    }
    series = []
    for column in frame.columns:
        values = frame[column]
        numeric = pd.to_numeric(values, errors="coerce")
        if str(column) == date_name:
            continue
        valid = numeric.notna()
        value_dates = dates.loc[valid] if dates is not None else pd.Series([], dtype="datetime64[ns]")
        first_date = value_dates.min() if len(value_dates) else pd.NaT
        last_date = value_dates.max() if len(value_dates) else pd.NaT
        observed = numeric.loc[valid]
        first_values = observed.head(3).tolist()
        last_values = observed.tail(3).tolist()
        series.append({
            "origen": origin,
            "archivo": str(path),
            "variable": str(column),
            "tipo": str(values.dtype),
            "observaciones": int(valid.sum()),
            "ausentes_pct": round(float(values.isna().mean() * 100), 2),
            "fecha_inicial": first_date.strftime("%Y-%m-%d") if pd.notna(first_date) else "",
            "fecha_final": last_date.strftime("%Y-%m-%d") if pd.notna(last_date) else "",
            "minimo": float(observed.min()) if len(observed) else "",
            "maximo": float(observed.max()) if len(observed) else "",
            "media": float(observed.mean()) if len(observed) else "",
            "desv_std": float(observed.std()) if len(observed) > 1 else "",
            "fecha_ultimo_valor": last_date.strftime("%Y-%m-%d") if pd.notna(last_date) else "",
            "ultimo_valor": float(observed.iloc[-1]) if len(observed) else "",
            "primeras_3_observaciones": json.dumps(first_values, ensure_ascii=False),
            "ultimas_3_observaciones": json.dumps(last_values, ensure_ascii=False),
        })
    return inventory, series


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=Path, default=base / "datos" / "factors")
    parser.add_argument("--macro", type=Path, default=base / "datos" / "macro")
    parser.add_argument("--out", type=Path, default=base / "resultados")
    args = parser.parse_args()

    all_files = [(p, "factores") for p in discover_files(args.factors)]
    all_files += [(p, "macro") for p in discover_files(args.macro)]
    zip_notes = []
    for folder, origin in ((args.factors, "factores"), (args.macro, "macro")):
        if folder.exists():
            for archive in sorted(folder.rglob("*.zip")):
                try:
                    with zipfile.ZipFile(archive) as zf:
                        members = [n for n in zf.namelist() if not n.endswith("/")]
                    zip_notes.append({"origen": origin, "archivo": str(archive), "miembros": len(members)})
                except zipfile.BadZipFile:
                    zip_notes.append({"origen": origin, "archivo": str(archive), "error": "ZIP no válido"})

    inventories, variables, errors = [], [], []
    for path, origin in all_files:
        try:
            record, series = inspect_file(path, origin)
            inventories.append(record)
            variables.extend(series)
        except Exception as exc:  # el informe debe conservar el resto de archivos
            errors.append({"archivo": str(path), "error": f"{type(exc).__name__}: {exc}"})

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inventories).to_csv(args.out / "inventario_archivos.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(variables).to_csv(args.out / "resumen_variables.csv", index=False, encoding="utf-8-sig")
    macro_rows = [item for item in variables if item["origen"] == "macro"]
    factors_rows = [item for item in variables if item["origen"] == "factores"]
    (args.out / "resumen_observaciones.json").write_text(
        json.dumps({"factores": factors_rows, "macro": macro_rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = ["# Exploración de datos del TFM", "", "## Resultado", ""]
    if not all_files:
        report.append("No se encontraron ficheros CSV, Parquet o Excel en las rutas indicadas. Descarga los datos y vuelve a ejecutar el programa.")
    else:
        report.append(f"Se inspeccionaron {len(inventories)} archivos legibles; se detectaron {len(variables)} columnas y {len(errors)} errores de lectura.")
    report += ["", "## Rutas examinadas", "", f"- Factores: `{args.factors}`", f"- Macro: `{args.macro}`", "", "## Archivos", ""]
    if inventories:
        report += ["| Origen | Archivo | Filas × columnas | Periodo | Frecuencia aproximada | Ausentes |", "|---|---|---:|---|---|---:|"]
        for item in inventories:
            period = f"{item['fecha_inicial']} – {item['fecha_final']}" if item["fecha_inicial"] else "sin fecha detectada"
            report.append(f"| {item['origen']} | `{Path(item['archivo']).name}` | {item['filas']} × {item['columnas']} | {period} | {item['frecuencia_aproximada']} | {item['ausentes_pct_archivo']} % |")
    report += ["", "## Valores reales por serie", "", "Mínimo, máximo, media y último valor describen la muestra descargada; no son resultados del TFM.", "", "| Origen | Serie | N | Desde | Hasta | Mín. | Máx. | Media | Última fecha | Último valor |", "|---|---|---:|---|---|---:|---:|---:|---|---:|"]
    for item in factors_rows + macro_rows:
        fmt = lambda value: f"{value:.4f}" if isinstance(value, (int, float)) else value
        report.append(f"| {item['origen']} | {item['variable']} | {item['observaciones']} | {item['fecha_inicial']} | {item['fecha_final']} | {fmt(item['minimo'])} | {fmt(item['maximo'])} | {fmt(item['media'])} | {item['fecha_ultimo_valor']} | {fmt(item['ultimo_valor'])} |")
    if zip_notes:
        report += ["", "## Archivos ZIP", ""]
        report.extend(f"- `{Path(item['archivo']).name}`: {item.get('miembros', 0)} archivos internos (no extraídos)." for item in zip_notes)
    if errors:
        report += ["", "## Errores de lectura", ""]
        report.extend(f"- `{item['archivo']}`: {item['error']}" for item in errors)
    report += ["", "Los informes CSV contienen el detalle por archivo y variable. La frecuencia es una aproximación calculada a partir de las fechas presentes; debe contrastarse con la documentación de cada serie.", ""]
    (args.out / "informe_exploracion.md").write_text("\n".join(report), encoding="utf-8")
    summary = {"archivos_legibles": len(inventories), "variables": len(variables), "errores": errors, "zip": zip_notes}
    (args.out / "resumen.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(report))
    print(f"\nInformes guardados en: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
