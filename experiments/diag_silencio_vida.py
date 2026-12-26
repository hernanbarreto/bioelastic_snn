"""¿Se distingue el mundo donde hace falta explorar por el silencio del error de TD de la vida? (README, Explorar en la
elección, forma siguiente). Descriptivo: 10 vidas del default por mundo, semillas 290 a 299, 10 000 pasos; |delta| medio
por ventana. Lo que se necesita: que MountainCar quede debajo de los demás desde temprano, vida por vida."""
from __future__ import annotations

import sys

import numpy as np

import exp_progreso as P
from bioelastic.mundo.cerebro import CerebroTasas

C, V = P.C, (0, 1000, 2000, 4000, 10000)


def delta(mundo: str, s: int) -> list[float]:
    d = []
    apr = P._aprender

    def aprender(self, x, g):
        d.append(abs(float(x)))
        apr(self, x, g)

    CerebroTasas.aprender = aprender
    if mundo == "pong8":
        cfg = C.cfg_pong("pong8", 10**9)
        C.PG.jugar(C.PG.AgentePong(cfg, s, "default"), cfg, s, V[-1], serie=2500)
    elif mundo == "w4":
        N = C._necesidad()
        N.vida("vm", s, N.diseno())
    else:
        C.vida_juego(mundo, "default", s, V[-1])
    CerebroTasas.aprender = apr
    d = np.array(d[:V[-1]])
    return [float(d[a:b].mean()) for a, b in zip(V, V[1:])]


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    f = P.SALIDA / "diagnostico_silencio.json"
    out = {}
    for m in ("montana", "carro", "pong8", "breakout", "w4"):
        out[m] = [delta(m, s) for s in range(290, 300)]
        x = np.array(out[m])
        print(m, "media", x.mean(0).round(4), "mínimo", x.min(0).round(4), "máximo", x.max(0).round(4), flush=True)
    C._guardar(f, {"ventanas": V, "delta_abs": out})
