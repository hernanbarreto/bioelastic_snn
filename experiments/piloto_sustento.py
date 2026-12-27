"""Piloto corto de la forma corregida: busca un error grueso y nada más (sustento_medicion.json, piloto)."""
import json
import os

import numpy as np

os.environ["PIEZA"] = "sil"
import exp_progreso as P  # noqa: E402
from bioelastic.mundo.cerebro import SUENO_DEFECTO  # noqa: E402

N, d = P.C._necesidad(), {}
P.preparar("sus")
N.CONDICIONES["sus"] = (*N.CONDICIONES["vm"][:2], dict(N.CONDICIONES["vm"][2], sueno=dict(SUENO_DEFECTO), **P.VERSIONES["sus"]))
R = []
for s in range(470, 480):
    c = {}

    def ver(t, ag, m):
        if t in (4000, 8000):
            c[t] = ag.red.cuenta["necesidad_explorar"]
        c["fin"], c["t"] = ag.red.cuenta["necesidad_explorar"], t

    r = N.vida("sus", s, N.diseno(), observador=ver)
    R.append({"vida": r["vida"], "despues": (c["fin"] - c.get(4000, 0)) / max(c["t"] - 4000, 1), "crianza": c.get(4000, 0) / 4000})
    print("w4", s, {k: round(v, 5) for k, v in R[-1].items()}, flush=True)
d["w4"] = R
for mundo, sem in (("montana", range(470, 474)), ("acrobot", range(470, 472))):
    d[mundo] = []
    for s in sem:
        P.preparar("sus")
        r = P.C.vida_juego(mundo, "sus", s, P.C.criterios()["mundos"][mundo]["pasos_vida"])
        d[mundo].append(P.tras_la_primera(r) | {"final": P.C.metricas(mundo, r)["final"]})
        print(mundo, s, d[mundo][-1], flush=True)
bien = (all(x["primera"] for m in ("montana", "acrobot") for x in d[m]) and np.mean([x["despues"] for x in R]) < 0.024)
d["error_grueso"] = not bien
print("error grueso:", not bien, "necesidad después del destete", np.mean([x["despues"] for x in R]))
P.C._guardar(P.SALIDA / "piloto_sustento.json", d)
