"""Diagnóstico descriptivo de las dos fallas de la maestría de Pong (README 6.19.1), antes de diseñar
(semillas piloto 100+, fuera de toda medición).

Falla A: ¿de dónde salen los errores de una política ya aprendida? Desde el paso T0 de una vida del
default, la misma red sigue T1 pasos en cuatro copias: todo vivo, el actor-crítico congelado, la corteza
congelada y todo congelado. Mismo mundo (copia exacta) en las cuatro.

Falla B: la temperatura de la política, la valencia, la energía y la tasa de golpe por ventana a lo
largo de la vida del default.

    python experiments/diag_regulacion.py fallas 100-103 [T0] [T1]
"""
from __future__ import annotations

import copy
import json
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from bioelastic.mundo.pong import AgentePong, ConfigPong, MundoPong  # noqa: E402

SALIDA = RAIZ / "results" / "regulacion" / "diagnostico"


def correr(ag, m, pasos, serie=2500):
    o = m.observar()
    g = e = 0
    vent = []
    vg = ve = 0
    temps = []
    for t in range(pasos):
        a = ag.paso(o)
        temps.append(ag.emo.temperatura())
        o = m.paso(a, float(ag.spikes), float(ag.sinapsis))
        g += int(o.golpe)
        e += int(o.error)
        vg += int(o.golpe)
        ve += int(o.error)
        if (t + 1) % serie == 0:
            vent.append([m.t, vg, ve, round(float(np.mean(temps)), 3), round(ag.emo.v, 4), round(float(o.E), 3)])
            vg = ve = 0
            temps = []
    return {"golpes": g, "errores": e, "tasa": g / max(g + e, 1), "ventanas": vent}


def fallas(semillas, T0=100_000, T1=30_000):
    SALIDA.mkdir(parents=True, exist_ok=True)
    cfg = ConfigPong()
    for s in semillas:
        f = SALIDA / f"fallas_s{s}.json"
        if f.exists():
            continue
        t0 = time.process_time()
        ag = AgentePong(cfg, s)
        m = MundoPong(cfg, s)
        vida = correr(ag, m, T0)
        out = {"semilla": s, "T0": T0, "T1": T1, "vida": vida}
        for nombre in ("vivo", "actor_congelado", "corteza_congelada", "todo_congelado"):
            a2, m2 = copy.deepcopy(ag), copy.deepcopy(m)
            if nombre in ("actor_congelado", "todo_congelado"):
                a2.red.aprender = lambda delta, ganancia: None
            if nombre in ("corteza_congelada", "todo_congelado"):
                a2.red.capas = []
            out[nombre] = correr(a2, m2, T1)
        out["cpu_s"] = time.process_time() - t0
        f.write_text(json.dumps(out))
        print(s, {k: round(out[k]["tasa"], 4) for k in ("vivo", "actor_congelado", "corteza_congelada", "todo_congelado")},
              "errores", {k: out[k]["errores"] for k in ("vivo", "actor_congelado", "corteza_congelada", "todo_congelado")},
              "cpu %.0f" % out["cpu_s"], flush=True)


def _rango(x):
    a, _, b = x.partition("-")
    return list(range(int(a), int(b or a) + 1))


if __name__ == "__main__":
    if sys.argv[1] == "fallas":
        fallas(_rango(sys.argv[2]), *(int(x) for x in sys.argv[3:5]))
