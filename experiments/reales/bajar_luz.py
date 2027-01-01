"""Baja los precios y la demanda de electricidad para el mundo de la batería y comprueba su suma. Los datos no van al repositorio.

    python -I experiments/reales/bajar_luz.py bajar [carpeta]        # AEMO, cinco regiones, 1999 a 2025, y Elec2; retoma por región
    python -I experiments/reales/bajar_luz.py comprobar [carpeta]    # sha256 de cada cinta contra luz_sumas.json

AEMO (precio en dólares australianos por MWh y demanda en MW): «Aggregated price and demand data», Australian Energy Market Operator,
https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data
  Permiso: AEMO deja usar su material para cualquier fin si se lo cita con exactitud como autor
  (https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions). Cita: «Fuente: AEMO, Aggregated price and demand data».
  Hasta septiembre de 2021 el precio de cada media hora es el que se pagaba. Desde octubre de 2021 se paga cada cinco minutos: acá se promedian
  los seis, que es como se formaba el de media hora.
Elec2 (Nueva Gales del Sur, 7/5/1996 a 5/12/1998; M. Harries 1999, Splice-2 comparative evaluation: electricity pricing, UNSW; Gama et al. 2004):
  https://maxhalford.github.io/files/datasets/electricity.zip, la misma que OpenML 151 (dominio público según su ficha). Viene normalizada entre 0 y 1
  con el mínimo y el máximo de toda la serie, futuro incluido, y sin decir cuáles: no hay cómo volver a dinero.

Cada cinta: t0 (minutos desde 1970 del final de la primera media hora), precio y demanda en float32, sin huecos: lo que falta repite lo anterior y se cuenta.
"""
import csv
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

BASE = "https://www.aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{}{:02d}_{}1.csv"
ELEC2 = "https://maxhalford.github.io/files/datasets/electricity.zip"
REGIONES = {"NSW": 1999, "QLD": 1999, "VIC": 1999, "SA": 1999, "TAS": 2006}        # la primera desde la que hay años enteros
HASTA = 2025
SUMAS = Path(__file__).with_name("luz_sumas.json")


def traer(url: str) -> bytes:
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=90) as r:
                return r.read()
        except OSError:
            if k == 4:
                raise


def mes(region: str, a: int, m: int) -> list[tuple[int, float, float]]:
    out = []
    for f in csv.DictReader(io.StringIO(traer(BASE.format(a, m, region)).decode())):
        t = datetime.strptime(f["SETTLEMENTDATE"][:16], "%Y/%m/%d %H:%M")
        out.append((int((t - datetime(1970, 1, 1)).total_seconds() // 60), float(f["RRP"]), float(f["TOTALDEMAND"])))
    return out


def region(r: str) -> dict:
    with ThreadPoolExecutor(5) as p:
        filas = sorted({f[0]: f for x in p.map(lambda q: mes(r, *q), [(a, m) for a in range(REGIONES[r], HASTA + 1) for m in range(1, 13)]) for f in x}.values())
    t = np.array([f[0] for f in filas])
    v = np.array([f[1:] for f in filas])
    k = -(-t // 30)                               # la media hora en que termina
    k0, n = int(k[0]), int(k[-1] - k[0] + 1)
    s, c = np.zeros((n, 2)), np.zeros(n)
    np.add.at(s, k - k0, v)
    np.add.at(c, k - k0, 1)
    falta = c == 0
    x = s / np.maximum(c, 1)[:, None]
    for i in np.flatnonzero(falta):
        x[i] = x[i - 1]
    return dict(t0=np.int64(k0 * 30), precio=x[:, 0].astype(np.float32), demanda=x[:, 1].astype(np.float32), faltan=np.int64(falta.sum()))


def elec2() -> dict:
    with zipfile.ZipFile(io.BytesIO(traer(ELEC2))) as z:
        f = list(csv.DictReader(io.StringIO(z.read("electricity.csv").decode())))
    t0 = int((datetime(1996, 5, 7, 0, 30) - datetime(1970, 1, 1)).total_seconds() // 60)
    return dict(t0=np.int64(t0), precio=np.array([float(x["nswprice"]) for x in f], np.float32), demanda=np.array([float(x["nswdemand"]) for x in f], np.float32),
                faltan=np.int64(0))


def suma(c) -> str:
    return hashlib.sha256(np.int64(c["t0"]).tobytes() + c["precio"].tobytes() + c["demanda"].tobytes()).hexdigest()


if __name__ == "__main__":
    que, D = sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else "/home/claude/datos/luz")
    D.mkdir(parents=True, exist_ok=True)
    espera = json.loads(SUMAS.read_text()) if SUMAS.exists() else {}
    for r in [*REGIONES, "ELEC2"]:
        f = D / f"{r}.npz"
        if que == "bajar" and not f.exists():
            np.savez_compressed(f, **(elec2() if r == "ELEC2" else region(r)))
        with np.load(f) as z:
            c = {k: z[k] for k in z.files}
        s = suma(c)
        if r in espera and espera[r]["sha256"] != s:
            sys.exit(f"{r}: la suma no es la esperada ({s})")
        espera.setdefault(r, {"sha256": s, "medias_horas": len(c["precio"]), "faltan": int(c["faltan"])})
        print(r, espera[r], "precio mín, mediana, media, máx:", *np.round([c["precio"].min(), np.median(c["precio"]), c["precio"].mean(), c["precio"].max()], 3), flush=True)
    if que == "bajar":
        SUMAS.write_text(json.dumps(espera, indent=1))
