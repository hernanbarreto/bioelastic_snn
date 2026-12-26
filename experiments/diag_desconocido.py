"""Segundo diagnóstico previo (README, Curiosidad por progreso): el valor de lo desconocido, la forma que sigue si
el progreso medido no da señal. Descriptivo, en las mismas vidas del default que diag_progreso.py; no las cambia.

Un segundo crítico, sin premio propio, que nace en 1 en toda la entrada («todo por conocer») y aprende por TD
con premio 0: V(x) = suma x~_i u_i, con x~ = x / suma x, u_i = 1 al nacer; delta_u = gamma V(x') - V(x);
u <- u + eta delta_u traza / |x~|^2. Lo conocido vale 0, lo que lleva a lo desconocido vale (los valores E de
Choshen, Fox y Loewenstein 2018). La red lo leería como delta_u, el cambio de lo que queda por conocer, y no como
un premio por estar: la suma de delta_u en una vida no puede ser grande.

Qué se mira: que el valor suba con la energía mecánica en MountainCar, y que |delta_u| sea casi nulo contra el
|delta| del default en Pong y CartPole aprendidos. Con la novedad de C al lado, w 9.

    python experiments/diag_desconocido.py correr {montana|carro|pong} A-B
    python experiments/diag_desconocido.py informe
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]

import diag_progreso as D  # noqa: E402

SALIDA = RAIZ / "results" / "progreso" / "diagnostico_desconocido"
ETAS = (0.02, 0.1)           # 0.02: la tasa del crítico del genoma
GAMMAS = (0.97, 0.0)         # 0.97: la del crítico; 0: un contador local, sin propagar
LAM = 0.85


def valor(X: np.ndarray, eta: float, gamma: float):
    n = X.shape[1]
    u, e = np.ones(n), np.zeros(n)
    V, dl = np.zeros(len(X)), np.zeros(len(X))
    Z = X / np.maximum(X.sum(1, keepdims=True), 1e-9)
    mapas = {}
    v = 0.0
    for t in range(len(Z)):
        z = Z[t].astype(np.float64)
        v1 = float(z @ u)
        if t:
            d = gamma * v1 - v
            u += eta * d * e / n2
            np.clip(u, 0.0, 1.0, out=u)
            dl[t] = d
        e = gamma * LAM * e + z
        n2 = max(float(z @ z), 1e-9)
        v = float(z @ u)
        V[t] = v
        if t in (4000, 10000, 30000):
            mapas[t] = u.copy()
    return V, dl, mapas


def resumen(mundo: str, d: dict) -> dict:
    X, U, P = d["x"], d["util"], len(d["x"])
    tramos = {"0-4k": (1, 4000), "4k-20k": (4000, 20000), "20k-fin": (20000, P), "ultimo": (int(0.8 * P), P)}
    out = {"delta": {k: float(d["delta"][a:b].mean()) for k, (a, b) in tramos.items()}}
    nov = D.novedad(X)
    sen = {f"u|{eta}|{g}": valor(X, eta, g) for eta in ETAS for g in GAMMAS}
    sen["novedad"] = (nov, nov, {})
    if mundo == "montana":
        g = np.array([(x, v) for x in np.linspace(-1.2, 0.5, 35) for v in np.linspace(-0.07, 0.07, 29)])
        phi = np.array([D.MC.potencial(x, v) for x, v in g])
        G = np.array([D.MC.lugar(x, v) for x, v in g])
    for n, (V, dl, M) in sen.items():
        r = {}
        for k, (a, b) in tramos.items():
            r[k] = {"V": float(V[a:b].mean()), "delta": float(dl[a:b].mean()), "abs": float(np.abs(dl[a:b]).mean())}
            if mundo == "montana":
                u = U[a:b]
                q = np.quantile(u, [0.25, 0.9])
                r[k].update(rho=D.spearman(V[a:b], u),
                            alta_menos_baja=float(V[a:b][u >= q[1]].mean() - V[a:b][u <= q[0]].mean()))
        if M and mundo == "montana":
            r["mapa"] = {str(t): [float((G[f] @ m[:D.MC.N_LUGAR] / G[f].sum(1)).mean()) for f in
                                  [(phi >= lo) & (phi < hi) for lo, hi in zip(D.BANDAS, D.BANDAS[1:])]]
                         for t, m in M.items()}
        out[n] = r
    return out


def informe() -> None:
    from leer_diag_progreso import f
    for dm in sorted(p for p in SALIDA.iterdir() if p.is_dir()):
        R = [json.loads(x.read_text()) for x in sorted(dm.glob("s*.json"))]
        print(f"\n## {dm.name}, {len(R)} vidas; |delta| del default",
              {k: round(float(np.mean([r['delta'][k] for r in R])), 4) for k in R[0]["delta"]})
        for n in [k for k in R[0] if k != "delta"]:
            for k in ("0-4k", "4k-20k", "20k-fin", "ultimo"):
                print(f"  {n:12s}{k:8s}", " ".join(f"{m} {f([r[n][k][m] for r in R])}" for m in R[0][n][k]))
            for t in R[0][n].get("mapa", {}):
                print("     mapa por banda de energía", t, np.round(np.mean([r[n]["mapa"][t] for r in R], 0), 3).tolist())


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    if sys.argv[1] == "correr":
        for s in D.C._rango(sys.argv[3]):
            fi = SALIDA / sys.argv[2] / f"s{s}.json"
            if not fi.exists():
                D.C._guardar(fi, resumen(sys.argv[2], D.vida(sys.argv[2], s)))
                print("desconocido", sys.argv[2], s, flush=True)
    else:
        informe()
