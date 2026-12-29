"""Diseño: ¿examinarse también en deuda? MountainCar con un rival un poco más rápido (exp_rival.py), en vidas ya leídas; guarda cada vida en results/pobre/.

    BIOELASTIC_NUCLEO=1 python experiments/diag_pobre.py montana|acrobot carpeta desde hasta brazo,...      carpeta: las vidas ya leídas, de donde sale el rival de cada una
"""
import json
import sys
from pathlib import Path

import diag_cuerpo as C  # noqa: I001
import exp_rival as R
import numpy as np

from bioelastic.mundo import nucleo as N

X, SAL = R.X, C.V.X.RAIZ / "results" / "pobre"
j, de, a, b, B = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(",")
M, CORTO = R.MITAD[j], {"montana": 130, "acrobot": 90}[j]
T = {}
for s in range(a, b):
    p = json.loads((de / f"s{s}.json").read_text())["rivales"][-1][1]
    for c in B:
        f = SAL / f"{j}_rival" / c / f"s{s}.json"
        if not f.exists():
            r = N.vida(j, s, 2 * M, cerebro=X.con_cuerpo(dict(X.CONDICIONES[f"cu_{c}"]), j), cfg=R.CFG[j](rivales=((0, 0), (M, p))))
            R.EN._guardar(f, {"rival": p, "ep": [[e[0], e[3], int(e[4])] for e in r["episodios"]], "suf": r["suficiencia"]["cambios"], "E": r["E_final"], "ramas": [e[:2] for e in r["ramas"]]})
        r = json.loads(f.read_text())
        E = np.array(r["ep"])
        z = [E[(E[:, 0] >= x) & (E[:, 0] < x + M // 5)] for x in range(M, 2 * M, M // 5)]
        T[c, s] = [float(((q[:, 1] < p) & (q[:, 2] == 1)).mean()) if len(q) else np.nan for q in z]
        print(s, c, "rival", p, "le gana, por quinto de la segunda mitad", np.round(T[c, s], 2).tolist(), flush=True)
for c in B:
    print(f"{c:12s} le gana al rival", np.nanmean([T[c, s] for s in range(a, b)], 0).round(3).tolist(), "| último quinto por vida", [round(T[c, s][-1], 2) for s in range(a, b)])
