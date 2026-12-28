"""Qué hace una red trabada en atrapar: acierto por columna, probabilidad del acto correcto y cuánto llega a cambiar (README 6.39)."""
import sys

import exp_transferencia as T
import numpy as np

from bioelastic.mundo import desafios as D
from bioelastic.mundo.pong import base_anterior

base_anterior("0.3.0")      # medido contra ese default (README 6.37)

s, pasos = int(sys.argv[1]), int(sys.argv[2])
kw = eval(sys.argv[3]) if len(sys.argv) > 3 else {}
T.X.PG.VERSIONES["diag"] = kw
ag = D.agente(s, "diag", "comun")
d = dict(T.criterios()["desafios"]["atrapar"], nombre="atrapar", tope=pasos, racha=10**9)
m = D.MundoDesafios([d], s + 200_000, "comun", 0.5)
o = m.observar()
V = []
while not m.fin:
    a = ag.paso(o)
    q = m.j.o
    bien = 1 + int(np.sign(q.col - q.paleta))
    V.append([m.t, q.col, q.paleta, q.fila, a, bien, ag.red.pi[bien], ag.emo.temperatura(), 0, 0])
    antes = ag.red.valor
    o = m.paso(a, ag.spikes, ag.sinapsis)
    V[-1][8] = o.intento
V = np.array(V, float)
for t0 in range(0, pasos, max(1, pasos // 6)):
    W = V[(V[:, 0] >= t0) & (V[:, 0] < t0 + pasos // 6)]
    F = W[W[:, 8] >= 0]
    print(f"desde {t0}: acierto {np.mean(F[:, 8]):.2f}; por columna", [round(float(F[F[:, 1] == c, 8].mean()), 2) for c in range(5)],
          "T", round(float(W[:, 7].mean()), 2), "V", round(ag.emo.V if hasattr(ag.emo, 'V') else 0, 2))
W = V[V[:, 0] > pasos * 5 / 6]
print("últimos: probabilidad media del acto correcto por (columna, paleta)")
for c in range(5):
    print(c, [f"{W[(W[:, 1] == c) & (W[:, 2] == p), 6].mean():.3f} ({int(((W[:, 1] == c) & (W[:, 2] == p)).sum())})" if ((W[:, 1] == c) & (W[:, 2] == p)).any() else "-" for p in range(5)])
lg = np.abs(ag.red.W_a.w)
print("|W| actor: ojo", lg[:, :64].max().round(2), "copia", lg[:, 64:67].max().round(2), "hambre y sesgo", lg[:, 67:69].max().round(2), "ocultas", lg[:, 69:].max().round(2))
