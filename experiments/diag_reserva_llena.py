"""Con la reserva casi llena, ¿tardar más se siente mejor? Acrobot y MountainCar, la 0.6.0, sin rival.

    BIOELASTIC_NUCLEO=1 python experiments/diag_reserva_llena.py juego a b

Criterio, escrito antes de correr (2026-12-29; semillas 424000 a 424019 y 424050 a 424069). Por vida, desde que se da por sabida, entre las llegadas:
  cobro      correlación entre cuántos pasos tardó y la recompensa del paso en que cobra;
  suma       lo mismo con la suma de todas las recompensas del intento, donde ya entra lo que costó cada paso;
  descontada lo mismo con esa suma descontada desde la salida, con el descuento que la red usa para ese intervalo: es lo que el aprendizaje compara.
«Al revés» es solo si la descontada da positiva, con el IC del 97.5 % entre vidas entero por encima de 0. Si el cobro da positivo y la descontada no, la señal del cobro crece con la
demora pero el conjunto todavía prefiere llegar antes; entonces lo que se informa es cuánto: la diferencia de retorno descontado entre el cuarto más rápido y el más lento, contra la misma
diferencia si el premio se sintiera entero.
"""
import sys

import exp_rival as R  # noqa: I001
import numpy as np

from bioelastic.mundo.genoma import Genoma
from bioelastic.mundo.senales import Homeostasis

j, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
g = Genoma.defecto().valores()
H = Homeostasis(g)
D = np.vectorize(lambda e: H.D(float(e), 0.0, 0.0))
c = R.X.con_cuerpo(dict(R.X.CONDICIONES["hr"]), j)
T, premio = {"acrobot": 120_000, "montana": 100_000}[j], 0.3
F = []
for s in range(a, b):
    r = R.N.vida(j, s, T, cerebro=c, cfg=R.CFG[j](), registrar=True)
    E = np.array([0.5] + [x[3] for x in r["registro"]])
    d = D(E)
    rec = g.g_recompensa * np.minimum(d[:-1] - d[1:], d[:-1])
    desde = next((t for t, q in r["suficiencia"]["cambios"] if q), T)
    ep = [e for e in r["episodios"] if e[4] and e[0] >= desde]
    if len(ep) < 40:
        print(j, s, "sin llegadas suficientes")
        continue
    L = np.array([e[3] for e in ep], float)
    gam = max(g.gamma, 1 - 1 / min(max(c["horizonte"] * L.mean(), 1.0), 1000.0))
    cob, suma, desc, llena = [], [], [], []
    for e in ep:
        x = rec[e[0]:e[1]]
        p = gam ** np.arange(len(x))
        y = x.copy()
        y[-1] = g.g_recompensa * H.D(g.E_eq - premio, 0.0, 0.0)
        cob.append(x[-1]), suma.append(x.sum()), desc.append((p * x).sum()), llena.append((p * y).sum())
    co = lambda v: float(np.corrcoef(L, v)[0, 1])  # noqa: E731
    q = np.argsort(L)
    k = len(q) // 4
    dif = lambda v: float(np.mean(np.array(v)[q[:k]]) - np.mean(np.array(v)[q[-k:]]))  # noqa: E731
    F.append([co(cob), co(suma), co(desc), dif(desc), dif(llena), float(np.median([E[e[1] - 1] for e in ep])), L.mean()])
    print(j, s, "cobro %+.2f suma %+.2f descontada %+.2f | rápido menos lento: %+.3f, entero %+.3f | reserva al cobrar %.2f tarda %.0f" % tuple(F[-1]), flush=True)
F = np.array(F)
for i, n in enumerate(("cobro", "suma", "descontada", "rápido menos lento", "rápido menos lento con el premio entero")):
    x = R.X.ic(F[:, i])
    print(f"{j} {n}: {F[:, i].mean():+.3f} [{x[0]:+.3f}, {x[1]:+.3f}], n {len(F)}, positivas {(F[:, i] > 0).sum()}")
