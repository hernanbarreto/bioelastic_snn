"""Baja MetroPT-3 (el compresor de un tren del metro de Oporto), comprueba su suma y lo resume cada 10 minutos. Los datos no van al repositorio.

    python -I experiments/reales/bajar_compresor.py [zip ya bajado]

N. Davari, B. Veloso, R. Ribeiro y J. Gama (2021). MetroPT-3 Dataset. UCI Machine Learning Repository, doi:10.24432/C5VW3R. Licencia CC BY 4.0: se puede
usar y transformar citándolo. 1 516 948 filas, una cada 10 segundos, del 1/2 al 1/9/2020, 15 sensores. Las cuatro fallas, del informe del taller publicado en la ficha.

Cada ventana de 10 minutos: cuántas filas trae, la media de cada sensor, la menor presión del panel (TP3) y cuántas veces arrancó en carga (COMP pasa de 1
a 0). Queda en /home/claude/datos/compresor.npz. Nada mira adelante: cada ventana se resume con sus propias filas.
"""
import csv
import hashlib
import io
import sys
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
SHA = "aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a"
SAL = Path("/home/claude/datos/compresor.npz")
SENSORES = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current", "COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch",
            "Oil_level", "Caudal_impulses"]
T0 = datetime(2020, 2, 1)

if __name__ == "__main__":
    f = Path(sys.argv[1]) if len(sys.argv) > 1 else SAL.with_name("metropt3.zip")
    if not f.exists():
        with urllib.request.urlopen(URL, timeout=600) as r, open(f, "wb") as g:
            while b := r.read(1 << 20):
                g.write(b)
    h = hashlib.sha256()
    with open(f, "rb") as g:
        while b := g.read(1 << 20):
            h.update(b)
    if h.hexdigest() != SHA:
        sys.exit(f"la suma no es la esperada: {h.hexdigest()}")
    with zipfile.ZipFile(f) as z, z.open("MetroPT3(AirCompressor).csv") as g:
        L = csv.reader(io.TextIOWrapper(g))
        cab = next(L)
        i = [cab.index(s) for s in SENSORES]
        N = 214 * 144
        n, S, minimo, arranca, antes, t_ant = np.zeros(N), np.zeros((N, 15)), np.full(N, np.inf), np.zeros(N), 1.0, None
        for q in L:
            t = (datetime.fromisoformat(q[1]) - T0).total_seconds()
            k, v = int(t // 600), [float(q[j]) for j in i]
            n[k] += 1
            S[k] += v
            minimo[k] = min(minimo[k], v[1])
            arranca[k] += antes == 1.0 and v[7] == 0.0
            antes = v[7]
    u = int(np.flatnonzero(n)[-1]) + 1
    M = S[:u] / np.maximum(n[:u], 1)[:, None]
    np.savez_compressed(SAL, filas=n[:u].astype(np.int16), media=M.astype(np.float32), tp3_min=np.where(n[:u] > 0, minimo[:u], 0).astype(np.float32), arranques=arranca[:u].astype(np.int16))
    print(u, "ventanas,", int((n[:u] > 0).sum()), "con datos,", int(n.sum()), "filas")
