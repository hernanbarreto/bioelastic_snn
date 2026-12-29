"""Tres preguntas de la revisión del README con la 0.6.0, sobre las mismas vidas publicadas (results/version06/revision).
  buscar    la vida y, al final, una copia congelada en intentos nuevos, con su azar y eligiendo siempre el acto preferido.
  calle     acierto en los primeros 40 intentos de cada fase de Pong con cruce, para saber cuánto estorba la regla nueva al llegar.
  breakout  un programa que ve lo mismo que la red (ladrillos por columna, dirección de la pelota en ese paso) y simula los rebotes:
            la escala del juego, no una red. 30 semillas, hasta 10 episodios o 40 000 pasos cada una; el episodio cortado suma sus
            ladrillos, así que el valor es ladrillos por pelota perdida.
Uso: BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 python3 experiments/diag_revision060.py buscar calle breakout
"""
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]
SAL = RAIZ / "results" / "version06" / "revision"


def buscar() -> dict:
    from bioelastic.mundo import nucleo
    R = {}
    for s in range(140200, 140300):
        r = nucleo.vida("buscar", s, 50_000, examen=9_000)
        R[s] = {k: float(np.mean([e[2] > 0 for e in r["examen"][q]["episodios"]])) for k, q in (("con_azar", "azar"), ("preferido", "mejor"))}
        R[s]["viva"] = float(np.mean([e[2] > 0 for e in r["episodios"] if e[1] > 40_000]))
    return R


def calle() -> dict:
    import exp_conjunta as J
    K = J.guiones("calle")
    J.X.CONDICIONES["revision"] = J.X.con_cuerpo(J.brazo("hr"), "calle")
    return {s: [[f["nombre"], float(np.mean([int(c) for c in f["primeros"][:40]]))] for f in J.X.vivir_motor("calle", "revision", s, K)["fases"]]
            for s in range(127300, 127400)}


def breakout() -> dict:
    from bioelastic.mundo import breakout as B
    R = {}
    for s in range(150300, 150330):
        m, a = B.MundoBreakout(B.ConfigBreakout(), s), B.AgenteSeguidor()
        o, lad, fin, n = m.observar(), 0, 0, 0
        while fin < 10 and n < 40_000:
            muro = np.zeros((10, 10))
            for c in range(10):
                muro[1:1 + int(o.columnas[c]), c] = 1
            o = m.paso(a._ir(B.columna_llegada(o.bx, o.by, B.direccion_sin_memoria(o), muro), o.pos))
            lad, fin, n = lad + o.ladrillos, fin + int(o.fin), n + 1
        R[s] = {"ladrillos": int(lad), "perdidas": fin, "pasos": n, "por_perdida": lad / max(1, fin)}
    return R


def ic(v) -> str:
    v = np.asarray(v, float)
    m = v[np.random.default_rng(1).integers(0, len(v), (20_000, len(v)))].mean(1)
    return f"{v.mean():.4f} [{np.percentile(m, 2.5):.4f}, {np.percentile(m, 97.5):.4f}] n={len(v)}"


if __name__ == "__main__":
    SAL.mkdir(parents=True, exist_ok=True)
    for q in sys.argv[1:]:
        R = {"buscar": buscar, "calle": calle, "breakout": breakout}[q]()
        (SAL / f"{q}.json").write_text(json.dumps(R))
        V = list(R.values())
        if q == "calle":
            for i in range(len(V[0])):
                print(q, V[0][i][0], ic([v[i][1] for v in V]))
        else:
            for k in V[0]:
                print(q, k, ic([v[k] for v in V]))
        if q == "buscar":
            print("copias sin ningún fallo:", sum(v["preferido"] == 1 for v in V))
