"""Diseño: qué piezas frenan los primeros 40 de Pong nuevo. Las tres primeras fases del orden original, en las 200 vidas ya leídas (380200 a 380399); guarda en results/nuevo40/.

    BIOELASTIC_NUCLEO=1 python experiments/diag_nuevo40.py desde hasta brazo,...      base, QMSAVC y QMSAVCD salen de results/cuerpo/familia_espejo_viva
"""
import json
import sys

import diag_cuerpo as C  # noqa: I001
import numpy as np

V = C.V
K0 = V.X.CONDICIONES
T = K0["cu_QMSAVCD"]
ram = lambda **k: {**T, "ramas": dict(T["ramas"], **k)}  # noqa: E731
suf = lambda **k: {**T, "suficiencia": dict(T["suficiencia"], **k)}  # noqa: E731
K0.update(cu_sin_antes=suf(mejorando=False, ya=False), cu_sin_mapa=ram(mapas=False, termina=False), cu_sin_termina=ram(termina=False), cu_sin_mapas=ram(mapas=False), cu_sin_vieron=ram(vieron=False),
          cu_sin_reparte={**T, "reparte_sabe": False}, cu_sin_examen={**T, "suficiencia": K0["cu_base"]["suficiencia"], "reparte_sabe": False}, cu_sin_ya=suf(ya=False))


def guion() -> dict:
    K = C.vuelven()
    K["desafios"]["pong corto"] = {**K["desafios"]["pong' mudo"], "tope": 2500, "quedarse": 0}
    K["guiones"]["nuevo40"] = {**K["guiones"][C.VUELVEN], "fases": ["atrapar mudo", "atrapar espejo mudo", "pong corto"], "examen": 10}
    return K


S, B = range(int(sys.argv[1]), int(sys.argv[2])), sys.argv[3].split(",")
SAL, YA = V.X.RAIZ / "results", ("base", "QMSAVC", "QMSAVCD")
C.PROPIOS["nuevo40"] = guion
C.correr("nuevo40", S, [f"cu_{b}" for b in B], SAL)
R = {}
for b in (*YA, *B):
    d = SAL / ("cuerpo/familia_espejo_viva" if b in YA else "nuevo40") / f"cu_{b}"
    R[b] = [[int(q) for q in json.loads((d / f"s{s}.json").read_text())["fases"][2]["intentos"][:40]] for s in S]
N = [min(len(R[b][i]) for b in R) for i in range(len(S))]                     # Pong se corta a los 2 500 pasos: en cada vida, los intentos que tienen todas
m = lambda b, n: np.array([np.mean(R[b][i][:min(n, N[i])]) for i in range(len(S))])  # noqa: E731
print("intentos comparados, mediana", np.median(N), "mínimo", min(N))
for b in R:
    o = []
    for n in (10, 40):
        for c in ("base", "QMSAVCD"):
            e = m(b, n) - m(c, n)
            o.append(f"{n} contra {c} {e.mean():+.3f} ± {2.25 * e.std(ddof=1) / len(e) ** .5:.3f}")
    print(f"{b:12s} {m(b, 40).mean():.3f} | " + " | ".join(o))
