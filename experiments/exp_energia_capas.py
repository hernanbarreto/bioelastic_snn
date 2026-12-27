"""¿Qué parte de los spikes por inferencia de la forma hace falta? (README 6.37; criterios en capas_energia_criterios.json)

  python experiments/exp_energia_capas.py piloto | medir | veredicto
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bancos_capas import flujo  # noqa: E402
from exp_capas import SAL, _cache, _rango, condiciones, ic  # noqa: E402
from pila_capas import Pila, reflejar  # noqa: E402

C = json.loads((Path(__file__).resolve().parent / "capas_energia_criterios.json").read_text())


def correr(banco, red, costo, sem):
    T = json.loads((SAL / "tasas.json").read_text())
    capas, kw = condiciones(banco)[red]
    f = flujo(banco, sem, C["muestras"])
    p = Pila(f.entrada, capas, f.clases, sem, "h3c", T[f"{banco}/{red}"]["eta"], costo=costo, **kw)
    ok = None
    if os.environ.get("BIOELASTIC_NUCLEO") == "1":
        from bioelastic.dendritas import nucleo_capas
        if not p.con_costo or getattr(nucleo_capas, "TIENE_COSTO", False):
            ok = nucleo_capas.vivir(p, f).astype(float)
    if ok is None:
        ok = np.array([p.aprender(X, y)[:, 0] for X, y in f.lotes(1)], float)
    X = f.X[:, f.examen:]
    Z, o, spk, _ = p.codigos(X)
    reflejar(p)([z.mean(1) for z in Z])
    _, o2, esp, _ = p.codigos(X)
    assert np.abs(o - o2).max() < 1e-3                       # el espejo no cambia lo que calcula
    n = len(ok) // 5
    return [dict(semilla=int(s), costo=costo, final=float(ok[-n:, j].mean()), examen=float((o[j].argmax(1) == f.y[j, f.examen:]).mean()),
                 spikes=float(spk[j]), espejo=float(esp[j])) for j, s in enumerate(sem)]


def m(R, k):
    return float(np.mean([r[k] for r in R]))


def elegir(b, r):
    P = {c: _cache(f"energia/piloto/{b}_{r}_{c:g}.json", lambda c=c: correr(b, r, c, _rango(C["piloto"]["semillas"]))) for c in C["costos"]}
    sirven = [c for c in P if m(P[c], "final") >= m(P[0], "final") - 0.01]
    return min(sirven, key=lambda c: m(P[c], "espejo")), P


def main(q):
    for b in C["bancos"]:
        for r in C["redes"]:
            c, P = elegir(b, r)
            if q == "piloto":
                print(b, r, "elige", c, {k: (round(m(v, "final"), 3), round(m(v, "spikes")), round(m(v, "espejo"))) for k, v in P.items()}, flush=True)
                continue
            S, D = _rango(C["medicion"]["semillas"]), {}
            for x in {0, c}:
                for i in range(0, len(S), 5):
                    g = S[i:i + 5]
                    D.setdefault(x, []).extend(_cache(f"energia/med/{b}_{r}_{x:g}_{g[0]}_{g[-1]}.json", lambda: correr(b, r, x, g)))
            if q == "veredicto":
                d, lo, hi = ic(np.array([x["final"] - y["final"] for x, y in zip(D[c], D[0])]), C["confianza"]) if c else (0.0, 0.0, 0.0)
                print(f"{b} {r}: costo {c:g}, final {m(D[0], 'final'):.3f} -> {m(D[c], 'final'):.3f} ({d:+.4f} [{lo:+.4f}, {hi:+.4f}]), spikes "
                      f"{m(D[0], 'spikes'):.0f} -> espejo {m(D[0], 'espejo'):.0f} -> con costo {m(D[c], 'espejo'):.0f}: "
                      f"hace falta {m(D[c], 'espejo') / m(D[0], 'spikes'):.2f}{'' if lo > -0.01 else ' (NO demostrado: pierde o puede perder más de 0.01)'}")


if __name__ == "__main__":
    main(sys.argv[1])
