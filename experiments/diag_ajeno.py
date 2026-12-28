"""Quién manda en el marco: qué parte de los pasos gana una línea del blanco y no una del cuerpo, y cómo queda su coordenada (README 6.39).
diag_ajeno.py <semilla> '<cerebro>' juego:desde:pasos ...  En los dos juegos se ve la paleta y no hay símbolo."""
import ast
import sys

import exp_transferencia as T
import numpy as np

from bioelastic.mundo import desafios as D
from bioelastic.mundo.pong import base_anterior

base_anterior("0.3.0")      # medido contra ese default (README 6.39)

s = int(sys.argv[1])
T.X.PG.VERSIONES["diag"] = ast.literal_eval(sys.argv[2])
ag, E = D.agente(s, "diag", "comun"), 0.5
for k, x in enumerate(sys.argv[3:]):
    j, desde, pasos = x.split(":")
    desde, pasos = int(desde), int(pasos)
    m = D.MundoDesafios([dict(juego=j, desde=desde, pasos=pasos, mudo=True, con_cuerpo=j == "pong")], s + 100_000 * (k + 1), "comun", E)
    o, n, G, ult = m.observar(), 9 if j == "atrapar" else 8, [], 0
    while not m.fin:
        o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
        g = (ag.red._gana_marco or 0) - desde
        if j == "pong" and not m.j.o.bola:
            G.append(3)
            continue
        G.append(0 if 0 <= g < n else 1 if j == "pong" and n <= g < 16 else 2)
        if m.t % 100 == 0 and m.t in (200, 500, 1000, 2000, 4000, 8000, pasos):
            c, r = np.bincount(G[ult:], minlength=4) / len(G[ult:]), ag.red
            u = r.ajeno / np.maximum(r.cambia, 1e-12)
            fin = desde + (14 if j == "atrapar" else 21)
            print(x, m.t, "manda: blanco %.2f, blanco anterior %.2f, cuerpo %.2f, sin pelota %.2f" % tuple(c), "| coordenada", r.w_marco[desde:desde + n].round(1), "cuerpo", r.w_marco[fin - 5:fin].round(1),
                  "| ajeno", u[desde:desde + n].round(2), u[fin - 5:fin].round(2), "| acierto", round(float(np.mean([v for _, v in m.fase["intentos"]][-40:] or [0])), 2))
            ult = len(G)
    E = o.E
