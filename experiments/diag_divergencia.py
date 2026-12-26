"""¿Diverge la corteza en alguna celda del factorial? (descriptivo, semillas piloto). Cada 10 000 pasos: la norma y el
máximo de los pesos por capa, la entrada máxima de las sigmoides sobre percepciones de la vida (exp desborda en
float32 cuando pasa de 88), la fracción de unidades clavadas (desvío de su tasa menor que 0.01 en las últimas 200
percepciones) y el acierto al anticipar.

    python experiments/diag_divergencia.py JUEGO semillas [celdas]
"""
from __future__ import annotations

import json
import sys

import numpy as np

import exp_bateria as XB
import exp_factorial as XF

CADA = 10000


def vida(juego: str, celda: str, s: int) -> list:
    J = XB.JUEGOS[juego]
    pasos = XB._criterios()[juego]["pasos_vida"]
    m, ag = J["mundo"](J["cfg"](), s), XB.fabrica(juego, XF.version(celda), s)
    red, r = ag.red, ag.red.red
    o, X, filas, ok, n = m.observar(), [], [], 0, 0
    for t in range(1, pasos + 1):
        sim = J["mod"].simbolo(o)
        if sim >= 0 and red._x_prev is not None:
            ok, n = ok + int(np.argmax(red.pred) == sim), n + 1
        a = ag.paso(o)
        if (t - 1) % CADA >= CADA - 200:
            X.append(red._x_prev)
        o = m.paso(a, float(ag.spikes), float(ag.sinapsis))
        if t % CADA == 0:
            e, z_max, clav = np.stack(X).T.astype(float), [], []
            for l in range(1, r.L + 1):
                z = r.gain * (r.W[l] @ e + r.b[l][:, None]) - 2.0
                z_max.append(round(float(np.abs(z).max()), 1))
                e = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
                clav.append(round(float((e.std(1) < 0.01).mean()), 2))
            filas.append({"t": t, "norma": [round(float(np.linalg.norm(r.W[l])), 1) for l in range(1, r.L + 1)],
                          "sesgo_max": [round(float(np.abs(r.b[l]).max()), 1) for l in range(1, r.L + 1)],
                          "z_max": z_max, "clavadas": clav, "anticipa": round(ok / max(n, 1), 3)})
            X, ok, n = [], 0, 0
    return filas


if __name__ == "__main__":
    juego = sys.argv[1]
    d = XF.SALIDA / "divergencia" / juego
    for s in XB._rango(sys.argv[2]):
        for c in (sys.argv[3].split(",") if len(sys.argv) > 3 else XF.CELDAS):
            f = d / c / f"s{s}.json"
            if not f.exists():
                XF._guardar(f, vida(juego, c, s))
            F = json.loads(f.read_text())
            print(juego, c, s, flush=True)
            for k in (0, len(F) // 4, len(F) // 2, len(F) - 1):
                print("   ", F[k])
