"""¿Qué forma por acto del valor de lo desconocido señala qué hacer? (README, Explorar en la elección). Descriptivo,
en vidas del default de MountainCar y CartPole, semillas piloto desde 230; solo lee. Dos formas:

  valor    U(x, a) = suma x~_i u_{a,i}: nace en 1, TD sin premio sobre el acto elegido (SARSA; los valores E). El
           sesgo es U(x, a) menos su media entre actos
  actor    un segundo actor que aprende solo con delta_u, el cambio de V_u, con la regla del primero; el sesgo son
           sus preferencias

En MountainCar lo útil se conoce: empujar en el sentido de la velocidad suma energía. Se mira en qué fracción de los
pasos la preferencia por derecha contra izquierda tiene el signo de la velocidad, y su tamaño. Un sesgo que no
acierta más que el azar no puede llevar a la cima.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import diag_progreso as D
from leer_diag_progreso import f

SALIDA = D.RAIZ / "results" / "progreso" / "diagnostico_por_acto"
GL, G, ETA = 0.97 * 0.85, 0.97, 0.02


def leer(s: int) -> dict:
    d = D.vida("montana", s)
    X, A = d["x"].astype(np.float64), d["a"]
    v = np.array([(x[:81].reshape(9, 9).sum(0) @ np.linspace(-1, 1, 9)) / x[:81].sum() for x in X])  # velocidad codificada
    n, na = X.shape[1], 3
    Z = X / X.sum(1, keepdims=True)
    U, EU = np.ones((na, n)), np.zeros((na, n))
    u, e = np.ones(n), np.zeros(n)
    Wx, Ex = np.zeros((na, n)), np.zeros((na, n))
    pv, pa = np.zeros(len(X)), np.zeros(len(X))
    q0 = v0 = None
    for t in range(len(X)):
        z, a = Z[t], A[t]
        p2 = float(z @ z)
        q = U @ z
        if t:
            dq = G * q[a] - q0
            U = np.clip(U + ETA * dq / p2 * EU, 0, 1)
            du = G * float(z @ u) - v0
            u = np.clip(u + ETA * du / p2 * e, 0, 1)
            Wx += ETA * du / (1 + 1.0) * Ex / np.sqrt(p2)
        q = U @ z
        pv[t] = q[2] - q[0]
        h = Wx @ z / np.sqrt(p2)
        pa[t] = h[2] - h[0]
        EU *= GL
        EU[a] += z
        e = GL * e + z
        Ex *= GL
        Ex += np.outer(np.eye(na)[a] - 1 / na, z / np.sqrt(p2))
        q0, v0 = q[a], float(z @ u)
    out = {}
    for k, (i, j) in {"0-4k": (100, 4000), "4k-20k": (4000, 20000), "20k-fin": (20000, len(X))}.items():
        for nom, p in (("valor", pv), ("actor", pa)):
            ok = np.abs(v[i:j]) > 0.02
            out[f"{nom}|{k}"] = {"acierta": float(np.mean(np.sign(p[i:j][ok]) == np.sign(v[i:j][ok]))),
                                 "tamano": float(np.abs(p[i:j]).mean())}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "correr":
        for s in D.C._rango(sys.argv[2]):
            fi = SALIDA / f"s{s}.json"
            if not fi.exists():
                D.C._guardar(fi, leer(s))
                print("por acto", s, flush=True)
    R = [json.loads(x.read_text()) for x in sorted(SALIDA.glob("s*.json"))]
    for k in R[0]:
        print(k, "acierta", f([r[k]["acierta"] for r in R], 3), "tamaño", f([r[k]["tamano"] for r in R], 4))
