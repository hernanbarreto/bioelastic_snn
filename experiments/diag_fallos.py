"""Diagnóstico: de los fallos después de dominar, cuántos son del azar con que la red elige. No cambia la red.

Al empezar cada intento, una copia congelada juega ese mismo intento eligiendo siempre lo que prefiere. El fallo es del azar si la copia lo logra. Y lo
que la red puede notar por sí sola: si en ese intento hizo algún acto que no era el preferido.

    BIOELASTIC_NUCLEO=1 python experiments/diag_fallos.py atrapar 127000 127040
"""
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ["BIOELASTIC_FALLOS"] = "1"
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import json  # noqa: E402

import exp_conjunta as J  # noqa: E402
import numpy as np  # noqa: E402

from bioelastic.mundo import nucleo  # noqa: E402

m, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
T, racha = J.L.JUEGOS[m][:2]
F, iguales = [], 0
for s in range(a, b):
    r = nucleo.vida(m, s, T, cerebro=J.X.con_cuerpo({}, m))
    v = json.loads((J.N.RAIZ / "results" / "conjunta" / "escalon1" / m / "hr" / f"s{s}.json").read_text())
    ok = np.array(J.L.aciertos(m, r, r["cfg"]), bool)
    fin = np.array([e[1] for e in r["episodios"]])
    iguales += abs(J.L.dominio(list(ok), list(fin), T, racha)["domina"] - v["domina"]) < 1
    G = r["fallos"][:len(ok)]
    copia = {"episodios": [g[0] if g[0] is not None else [0, 0, -1e9, 0, False] for g in G]}
    bien = np.array(J.L.aciertos(m, copia, r["cfg"]), bool)
    no = np.array([g[1] for g in G])
    d = fin > v["domina"]
    u = fin > 0.8 * T
    F.append([[(~ok & z).sum(), (~ok & bien & z).sum(), (~ok & (no > 0) & z).sum(), (ok & (no > 0) & z).sum(), (ok & z).sum(), (~bien & z).sum(), z.sum(), no[z].sum()] for z in (d, u)])
F = np.array(F, float).sum(0)
print(m, b - a, "vidas; mismo dominio que lo publicado:", iguales)
for n, x in zip(("después de dominar", "último quinto"), F):
    print(f"  {n}: {x[6]:.0f} intentos, falla {100 * x[0] / x[6]:.1f} %; la copia que elige siempre lo preferido falla {100 * x[5] / x[6]:.1f} %")
    print(f"     de los fallos, la copia lo habría logrado: {100 * x[1] / max(x[0], 1):.0f} %; con algún acto no preferido: {100 * x[2] / max(x[0], 1):.0f} %")
    print(f"     de los aciertos, con algún acto no preferido: {100 * x[3] / max(x[4], 1):.0f} %; actos no preferidos por intento {x[7] / x[6]:.1f}")
