"""Extrae de los ZIP descargados la tabla mensual y crea CSV limpios locales."""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
RAW = BASE / "datos" / "factors" / "raw"
OUT = BASE / "datos" / "factors" / "processed"
OUT.mkdir(parents=True, exist_ok=True)


def extract_monthly(zip_path: Path, header_match: str, out_name: str) -> dict:
    with zipfile.ZipFile(zip_path) as archive:
        member = next(name for name in archive.namelist() if name.lower().endswith(".csv"))
        text = archive.read(member).decode("latin-1")
    lines = text.splitlines()
    header_index = next(i for i, line in enumerate(lines) if header_match.lower() in line.lower())
    reader = csv.reader(lines[header_index:])
    header = next(reader)
    header = [column.strip() for column in header]
    if not header[0]:
        header[0] = "date"
    else:
        header[0] = "date"
    output_rows = []
    for row in reader:
        if not row or not re.fullmatch(r"\d{6}", row[0].strip()):
            if output_rows:
                break  # termina la tabla mensual al llegar a la sección anual
            continue
        month = row[0].strip()
        values = []
        for raw in row[1:len(header)]:
            value = raw.strip()
            if not value or value in {"-99.99", "-999"}:
                values.append("")
            else:
                values.append(f"{float(value):.6g}")
        output_rows.append([f"{month[:4]}-{month[4:6]}", *values])
    output_path = OUT / out_name
    with output_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(output_rows)
    missing_by_column = {
        column: sum(1 for row in output_rows if row[i] == "")
        for i, column in enumerate(header)
    }
    return {
        "source_zip": str(zip_path.relative_to(BASE)),
        "source_member": member,
        "output_csv": str(output_path.relative_to(BASE)),
        "rows": len(output_rows),
        "columns": header,
        "first_month": output_rows[0][0] if output_rows else None,
        "last_month": output_rows[-1][0] if output_rows else None,
        "missing_by_column": missing_by_column,
        "units": "porcentaje mensual (puntos porcentuales), según los ficheros originales",
    }


results = []
results.append(extract_monthly(RAW / "ff5_monthly.zip", "Mkt-RF", "ff5_monthly.csv"))
results.append(extract_monthly(RAW / "mom_monthly.zip", ",Mom", "mom_monthly.csv"))
(OUT / "inventario_factores.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

lines = ["# Descarga e inspección de factores", "", "Datos mensuales descargados de la biblioteca de Kenneth French el 7 de octubre de 2026.", "", "Los valores se conservan en puntos porcentuales. `HML` representa value y `Mom` momentum; momentum se descarga como serie independiente de FF5.", ""]
for item in results:
    lines += [
        f"## {Path(item['output_csv']).name}",
        "",
        f"- Archivo de origen: `{item['source_zip']}` / `{item['source_member']}`",
        f"- Observaciones mensuales: {item['rows']}",
        f"- Periodo: {item['first_month']} a {item['last_month']}",
        f"- Columnas: {', '.join(item['columns'])}",
        f"- Ausentes por columna: {item['missing_by_column']}",
        "",
        "Primeras tres observaciones:",
        "",
        "```csv",
    ]
    with (BASE / item["output_csv"]).open(encoding="utf-8-sig", newline="") as stream:
        lines.extend([",".join(row) for row in list(csv.reader(stream))[:4]])
    lines += ["```", ""]
(OUT / "informe_factores.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
