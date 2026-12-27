"""Descarga las series macro configuradas usando la descarga CSV pública de FRED.

No utiliza clave API. Son las observaciones más recientes, sujetas a revisiones;
no son vintages históricos de ALFRED.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE = Path(__file__).resolve().parent
OUT = BASE / "datos" / "macro" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

SERIES = {
    "daily": ["DFF", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10", "DGS20", "DGS30", "T10Y2Y", "VIXCLS"],
    "weekly": ["ICSA", "WALCL"],
    "monthly": ["CPIAUCSL", "CPILFESL", "PCEPI", "UNRATE", "PAYEMS", "CIVPART", "INDPRO", "M2SL"],
    "quarterly": ["GDP", "GDPC1"],
}

metadata = []
curl = shutil.which("curl.exe") or shutil.which("curl")
for frequency, symbols in SERIES.items():
    for symbol in symbols:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={symbol}"
        request = Request(url, headers={"User-Agent": "TFM-data-exploration/1.0", "Accept": "text/csv"})
        try:
            last_modified = ""
            if curl:
                result = subprocess.run(
                    [curl, "-fsSL", "--max-time", "60", "-o", str(OUT / f"{symbol}.csv"), url],
                    capture_output=True, text=True, check=False,
                )
                if result.returncode:
                    raise RuntimeError(result.stderr.strip() or f"curl terminó con código {result.returncode}")
                payload = (OUT / f"{symbol}.csv").read_bytes()
            else:
                with urlopen(request, timeout=45) as response:
                    payload = response.read()
                    last_modified = response.headers.get("Last-Modified", "")
            decoded = payload.decode("utf-8-sig")
            rows = list(csv.reader(io.StringIO(decoded)))
            if not rows or len(rows[0]) < 2:
                raise ValueError("respuesta CSV vacía o sin columna de datos")
            data = [row for row in rows[1:] if row and row[0] and len(row) > 1]
            valid = [row for row in data if row[1].strip() not in {"", "."}]
            if not valid:
                raise ValueError("la serie no contiene observaciones numéricas")
            path = OUT / f"{symbol}.csv"
            path.write_bytes(payload)
            metadata.append({
                "symbol": symbol,
                "frequency_config": frequency,
                "observations_nonmissing": len(valid),
                "observations_blank_or_dot": len(data) - len(valid),
                "first_date": valid[0][0],
                "last_date": valid[-1][0],
                "last_modified": last_modified,
                "url": url,
                "file": str(path.relative_to(BASE)),
                "status": "ok",
            })
            print(f"{symbol:10} {frequency:9} {len(valid):5} obs  {valid[0][0]} a {valid[-1][0]}", flush=True)
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            metadata.append({"symbol": symbol, "frequency_config": frequency, "url": url, "status": "error", "error": str(exc)})
            print(f"{symbol:10} ERROR: {exc}", flush=True)
        time.sleep(0.15)

stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
manifest = {"retrieved_utc": stamp, "source": "FRED public graph CSV", "vintage_note": "Current revised observations, not ALFRED real-time vintages", "series": metadata}
(OUT / "manifest_fred.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
ok = sum(item.get("status") == "ok" for item in metadata)
print(f"\nDescargadas correctamente: {ok}/{len(metadata)}. Carpeta: {OUT}")
if ok == 0:
    raise SystemExit(1)
