"""Diagnóstico: qué destraba a la red con horizonte y repaso en Acrobot, y qué le hace en W4. Diseño (79500 en adelante) y W4 ya leídas (92000); no decide.
    python experiments/diag_trabadas.py acrobot|w4 brazo,brazo vidas"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402
import numpy as np  # noqa: E402

from bioelastic.mundo import nucleo  # noqa: E402

HR = {**J.X.CONDICIONES["v05_sep"], **J.C["piezas"]["horizonte"], **J.C["piezas"]["repaso"]}
P = {"logro": {"prisa": 2.0}}
B = {"v05": J.X.CONDICIONES["v05"], "hr": HR, "varia3": {**HR, "varia": 3.0}, "prisa": {**HR, **P}, "las_dos": {**HR, "varia": 3.0, **P}, "ensaya": {**HR, "ramas": {**HR["ramas"], "ensaya": 3.0}}}
m, n = sys.argv[1], int(sys.argv[3])
for b in sys.argv[2].split(","):
    V = []
    for s in range(*((79500, 79500 + n) if m == "acrobot" else (92000, 92000 + n))):
        f = J.N.RAIZ / "results" / "largo" / "trabadas" / m / b / f"s{s}.json"
        if not f.exists():
            k = J.X.con_cuerpo(B[b], m)
            if m == "w4":
                r = J.N.vida_w4(k, s)
                d = {"vida": r["vida"], "murio": r["murio"]}
            else:
                r = nucleo.vida(m, s, 200_000, cerebro=k)
                L = [e for e in r["episodios"]]
                d = {"retorno": float(np.mean([e[2] for e in L[-100:]])), "llegan_antes": int(sum(e[2] > -120 for e in L if e[1] < 30_000)), "primera": next((e[1] for e in L if e[4]), None)}
            J.N.XF._guardar(f, d)
        V.append(json.loads(f.read_text()))
    if m == "w4":
        v = np.array([x["vida"] for x in V])
        print(f"{b:8s} W4: mueren {sum(v < 30_000)} de {n}, antes de 10 000 {sum(v < 10_000)}, vida {v.mean():.0f}", flush=True)
    else:
        v = np.array([x["retorno"] for x in V])
        print(f"{b:8s} trabadas {sum(v < -130)} de {n}, media {v.mean():.1f}, mediana {np.median(v):.1f}, décimo peor {np.percentile(v, 10):.0f}, no llegan {sum(v <= -499)}", flush=True)
