"""¿Por qué llega a la cima y no se queda? (README, El silencio de la vida). Descriptivo, MountainCar, semillas 450 a 459.
En la vida de cada condición, por ventanas de 10 000 pasos: fracción de episodios que llegan, el sesgo expresado, la
necesidad N S y el valor de lo desconocido. Y cada 20 000 pasos una copia de la red y del mundo sigue 10 episodios con el
sesgo en cero: cuánto llega el actor de la vida solo. Las copias no tocan la vida.

    PIEZA=sil python experiments/diag_quedarse.py COND[,COND] A-B
"""
from __future__ import annotations

import copy
import json
import sys

import numpy as np

import exp_progreso as P

C, SALIDA, T, V, K = P.C, P.SALIDA / "diagnostico_quedarse", 100000, 10000, 20000


def solo(ag, m, o) -> float:
    """La copia sin sesgo: 10 episodios completos."""
    ag, m = copy.deepcopy((ag, m))
    ag.red.W_x[:] = 0.0
    ag.red.w_exp = 0.0
    while not o.nuevo:
        o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
    n = len(m.episodios)
    while len(m.episodios) < n + 10:
        o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
    return float(np.mean([bool(e[4]) for e in m.episodios[n:]]))


def vida(cond: str, s: int) -> dict:
    P.preparar(cond)
    mod, Cfg, Mundo = C.JUEGOS["montana"]
    m = Mundo(Cfg(), s)
    ag = C.AgenteCerebro(mod.Interfaz, s, cond)
    c = ag.red.cuenta
    o, reg, actor, ant = m.observar(), [], [], None
    for t in range(1, T + 1):
        o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
        if t % V == 0:
            x = np.array([c["sesgo_explorar"], c["necesidad_explorar"], c["valor_desconocido"], c.get("silencio", 0.0)])
            reg.append(((x - (0 if ant is None else ant)) / V).tolist())
            ant = x
        if t % K == 0:
            actor.append(solo(ag, m, o))
    E = m.episodios
    fin = np.array([e[1] for e in E])
    X = np.array([bool(e[4]) for e in E])
    from exp_bateria import compactar
    r = {"juego": "montana", "ep": compactar(E), "pasos": T, "spikes_por_paso": 0.0}
    mt = C.metricas("montana", r)
    return {"cumple": mt["llega"], "final": mt["final"], "exitos": int(X.sum()), **P.tras_la_primera(r),
            "exitos_hasta_criterio": int(X[fin <= mt["pasos_hasta"]].sum()) if mt["llega"] else None,
            "llegan": [float(X[(fin > a) & (fin <= a + V)].mean()) for a in range(0, T, V)], "ventanas": reg, "actor_solo": actor}


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # diagnóstico cerrado: su «default» es el de entonces, sin sueño (README 6.26)
    conds, sem = sys.argv[1].split(","), C._rango(sys.argv[2])
    for s in sem:
        for c in conds:
            f = SALIDA / c / f"s{s}.json"
            if not f.exists():
                C._guardar(f, vida(c, s))
                print(c, s, flush=True)
    for c in conds:
        R = [json.loads((SALIDA / c / f"s{s}.json").read_text()) for s in sem]
        q = lambda k: np.round(np.mean([r[k] for r in R], 0), 2).tolist()  # noqa: E731
        W = np.mean([r["ventanas"] for r in R], 0).T
        print(f"\n{c}: cumplen {sum(r['cumple'] for r in R)} de {len(R)}; final {np.mean([r['final'] for r in R]):.1f}; éxitos "
              f"{[r['exitos'] for r in R]}; hasta el criterio {[r['exitos_hasta_criterio'] for r in R]}")
        print("  llegan por ventana ", q("llegan"), "\n  actor de la vida solo", q("actor_solo"))
        print("  sesgo", W[0].round(2).tolist(), "\n  necesidad", W[1].round(2).tolist(), "\n  V desconocido", W[2].round(3).tolist(),
              "\n  silencio", W[3].round(2).tolist())
