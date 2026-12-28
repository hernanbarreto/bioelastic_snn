"""Cómo se forma el marco propio en una vida sin símbolo: la coordenada de cada sitio (README 6.39). diag_marco.py <semilla> '<cerebro>' juego:desde:pasos ..."""
import ast
import sys

import exp_transferencia as T
import numpy as np

from bioelastic.mundo import desafios as D
from bioelastic.mundo.pong import base_anterior

base_anterior("0.3.0")      # medido contra ese default (README 6.37)

s = int(sys.argv[1])
T.X.PG.VERSIONES["diag"] = ast.literal_eval(sys.argv[2])
ag = D.agente(s, "diag", "comun")
E = 0.5
for k, x in enumerate(sys.argv[3:]):
    j, desde, pasos = x.split(":")
    desde, pasos = int(desde), int(pasos)
    m = D.MundoDesafios([dict(juego=j, desde=desde, pasos=pasos, mudo=True)], s + 100_000 * (k + 1), "comun", E)
    o = m.observar()
    n = 8 if j == "pong" else 9
    while not m.fin:
        o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
        if m.t in (250, 500, 1000, 2000, 4000, 8000, 16000, pasos):
            I = [r for _, r in m.fase["intentos"]][-40:]
            w = ag.red.w_marco
            print(x, m.t, "acierto", round(float(np.mean(I)), 2) if I else "-", "sitios", w[desde:desde + n].round(2), "resto", w[desde + n:desde + (16 if j == "pong" else 14)].round(2),
                  "| actor en el marco", (ag.red.W_a.w[:, -3:] * ag.red.k_marco).round(1).tolist() if m.t == pasos else "")
    E = o.E
