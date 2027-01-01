"""Diseño: por qué Pong empieza peor la primera vez. Atrapar, su espejo y los primeros 1 500 pasos de Pong, con cada pieza sola y juntas; vidas ya leídas. Guarda en results/nuevo/.

    BIOELASTIC_NUCLEO=1 python experiments/diag_nuevo.py desde hasta brazo,...
"""
import json
import sys

import diag_cuerpo as C  # noqa: I001
import numpy as np

V, M = C.V, "nuevo"
con = lambda b, **k: {**V.X.CONDICIONES[b], "ramas": dict(V.X.CONDICIONES[b]["ramas"], **k)}  # noqa: E731
V.X.CONDICIONES.update(cu_Qr={**V.X.CONDICIONES["cu_base"], "reparte_sabe": True}, cu_MS2=con("cu_base", mapas=True, termina=True))


def guion() -> dict:
    K = C.vuelven()
    K["desafios"]["pong corto"] = {**K["desafios"]["pong' mudo"], "tope": 1500, "quedarse": 0}
    K["guiones"][M] = {**K["guiones"][C.VUELVEN], "fases": ["atrapar mudo", "atrapar espejo mudo", "pong corto"], "examen": 10}
    return K


S, B = range(int(sys.argv[1]), int(sys.argv[2])), sys.argv[3].split(",")
C.PROPIOS[M] = guion
SAL = V.X.RAIZ / "results"
C.correr(M, S, [f"cu_{b}" for b in B], SAL)
R = {b: [json.loads((SAL / M / f"cu_{b}" / f"s{s}.json").read_text()) for s in S] for b in B}
f = lambda r, a, b: np.mean([int(q) for q in r["fases"][2]["intentos"][a:b]])  # noqa: E731
for b in B:
    t = [sum(p["pasos"] for p in r["fases"][:2]) - 4000 for r in R[b]]
    d = np.array([f(r, 0, 10) - f(z, 0, 10) for r, z in zip(R[b], R[B[0]])])
    ac = np.mean([sum(e[1] == "actos" and u <= e[0] < u + 400 for e in r["ramas"]) for r, u in zip(R[b], t)])
    print(f"{b:8s} primeros 10 {np.mean([f(r, 0, 10) for r in R[b]]):.3f} ({d.mean():+.3f} ± {2.24 * d.std(ddof=1) / len(d) ** .5:.3f})  de a 5:", [round(float(np.mean([f(r, i, i + 5) for r in R[b]])), 2) for i in range(0, 30, 5)], f"cambios de mapa en 400 pasos {ac:.2f}")
