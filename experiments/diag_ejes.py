"""El marco con varios ejes en `buscar`: cuánto acierta, quién manda y si pasa a otras líneas (README 6.39). diag_ejes.py <semillas a-b> '<cerebro>' ejes:desde:pasos ..."""
import ast
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from bioelastic.mundo import buscar as B
from bioelastic.mundo import pong as PG
from bioelastic.mundo.juegos import AgenteCerebro

a, b = map(int, sys.argv[1].split("-"))
PG.base_anterior("0.3.0")      # medido contra ese default (README 6.39)
PG.VERSIONES["diag"] = {"sueno": None, **ast.literal_eval(sys.argv[2])}


def vivir(ag, m, pasos):
    o, G = m.observar(), []
    while m.t < pasos:
        o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
        if ag.red.ejes is not None:
            G.append([0 <= (q or 0) - m.desde - e * B.LINEAS_EJE < 2 * B.L - 1 for e, q in enumerate(ag.red.ejes.manda)])
    return [v for _, v in m.intentos], np.array(G, float)


for s in range(a, b):
    ag, E = AgenteCerebro(B.Interfaz, s, "diag"), 0.5
    for k, x in enumerate(sys.argv[3:]):
        e, desde, pasos = x.split(":")
        m = B.MundoBuscar(s + 1000 * (k + 1), tuple(int(c) for c in e), int(desde), E0=E)
        I, G = vivir(ag, m, int(pasos))
        E = m.E
        t = [round(float(np.mean(I[i:i + 100])), 2) for i in list(range(0, min(400, len(I)), 100)) + list(range(400, len(I), 400))]
        print(s, x, "acierto por tramos", t, "| manda el blanco", [G[i:i + 1000].mean(0).round(2).tolist() for i in (0, len(G) - 1000)] if len(G) else "-", flush=True)
        if ag.red.ejes is not None and s == a:
            r, i = ag.red, int(desde)
            print("   coordenada del blanco", r.ejes.W[i:i + 9, 0].round(1), "cuerpo", r.ejes.W[i + 9:i + 14, 0].round(1), "| actor en el eje 0 por acto", (r.W_a.w[:, r.n_rasgos:r.n_rasgos + 3] * r.k_marco).round(1).tolist(),
                  "| actor en las líneas del blanco", (3 * r.W_a.w[1:3, i:i + 9]).round(1).tolist())
