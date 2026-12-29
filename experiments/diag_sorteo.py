"""Diagnóstico, sin tocar la red: la misma red congelada al final de la vida, con el mismo azar repartido en el tiempo de otra forma. ¿Se cae menos?

    BIOELASTIC_NUCLEO=1 python experiments/diag_sorteo.py carro|acrobot|montana|atrapar desde hasta
"""
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ["BIOELASTIC_SORTEOS"] = "1"
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402
import numpy as np  # noqa: E402

from bioelastic.mundo import nucleo  # noqa: E402

NOMBRE = {"0": "en cada paso (hoy)", "2": "igual 2 pasos", "4": "igual 4 pasos", "8": "igual 8 pasos", "-1": "el opuesto cada dos", "-2": "repartido"}
m, V = sys.argv[1], []
for s in range(int(sys.argv[2]), int(sys.argv[3])):
    r = nucleo.vida(m, s, J.L.JUEGOS[m][0], cerebro=J.X.con_cuerpo({}, m), examen=J.L.EXAMEN[m])
    V.append({k: float(np.mean(J.L.aciertos(m, e, r["cfg"]) or [0])) for k, e in r["sorteos"].items()} | {k + "r": float(np.mean([x[2] for x in e["episodios"]] or [np.nan])) for k, e in r["sorteos"].items()})
print(m, len(V), "vidas, congeladas")
for k, n in NOMBRE.items():
    x, y = (np.array([v[k + q] - v["0" + q] for v in V]) for q in ("", "r"))
    e = lambda z: 2.28 * np.nanstd(z, ddof=1) / len(z) ** 0.5  # noqa: E731
    print(f"  {n:22s} logra {np.mean([v[k] for v in V]):.3f} ({x.mean():+.3f} ± {e(x):.3f}); retorno {np.nanmean([v[k + 'r'] for v in V]):.1f} ({np.nanmean(y):+.1f} ± {e(y):.1f}); vidas sin un fallo {sum(v[k] == 1 for v in V)}")
