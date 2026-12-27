"""El silencio S y la necesidad N_exp S en vidas del default (README, El silencio de la vida). Regla fijada antes de leerlo en
`silencio_criterios.json`. La definición es la del cerebro; acá se calcula aparte, sin cambiar la vida.

    PIEZA=sil python experiments/diag_silencio_S.py
"""
from __future__ import annotations

import numpy as np

import exp_progreso as P
from bioelastic.mundo.cerebro import CerebroTasas

C, PASOS = P.C, {"montana": 30000, "carro": 50000, "pong8": 50000, "breakout": 50000, "w4": 30000}
V = (0, 500, 2000, 10000, 60000)


def leer(mundo: str, s: int) -> list:
    x = []
    res0 = CerebroTasas._resultado

    def resultado(self, simbolo, valido, necesidad, E=None):
        d = None if self._E_prev is None or E is None else E - self._E_prev
        res0(self, simbolo, valido, necesidad, E)
        if d is not None:
            self.potencia += self.a_bal * (d * d - self.potencia)
            S = self.balance ** 2 / self.potencia if self.potencia > 0 else 0.0
            x.append((S, S * float(np.clip(-self.tau * self.balance / self.g.E_eq, 0.0, 1.0))))

    CerebroTasas._resultado = resultado
    try:
        if mundo == "pong8":
            cfg = C.cfg_pong("pong8", 10**9)
            C.PG.jugar(C.PG.AgentePong(cfg, s, "default"), cfg, s, PASOS[mundo], serie=2500)
        elif mundo == "w4":
            N = C._necesidad()
            N.vida("vm", s, N.diseno())
        else:
            C.vida_juego(mundo, "default", s, PASOS[mundo])
    finally:
        CerebroTasas._resultado = res0
    x = np.array(x)
    return [[float(v) for v in x[a:b].mean(0)] if len(x) > a else None for a, b in zip(V, V[1:])] + [[float(v) for v in x[2000:].mean(0)]]


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # lectura cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    f = P.SALIDA / "diagnostico_silencio_S.json"
    out = {}
    for m in PASOS:
        out[m] = [leer(m, s) for s in range(440, 450)]
        for i, n in enumerate([f"{a}-{b}" for a, b in zip(V, V[1:])] + ["desde 2000"]):
            z = np.array([v[i] for v in out[m] if v[i] is not None])
            print(f"{m:9s}{n:12s} S {z[:, 0].mean():.3f} [{z[:, 0].min():.3f}, {z[:, 0].max():.3f}]   N S {z[:, 1].mean():.3f}"
                  f" [{z[:, 1].min():.3f}, {z[:, 1].max():.3f}]", flush=True)
        C._guardar(f, out)
