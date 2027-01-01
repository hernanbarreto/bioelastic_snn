"""¿Una llegada barata en MountainCar es un camino mejor o una salida con suerte? Mínimo posible desde cada salida, por programación dinámica, contra lo que tardó.

    python experiments/diag_salida_montana.py carpeta        # las vidas de exp_rival.py: carpeta/<condición>/s<semilla>.json
"""
import glob
import json
import sys

import numpy as np

xs, vs = np.linspace(-1.2, 0.5, 1361), np.linspace(-0.07, 0.07, 561)
X, V = np.meshgrid(xs, vs, indexing="ij")
T, sigue = np.full(X.shape, 200.0), []                    # lo que falta hasta la cima, interpolado
for a in (0, 1, 2):
    v = np.clip(V + (a - 1) * 0.001 - 0.0025 * np.cos(3 * X), -0.07, 0.07)
    x = np.clip(X + v, -1.2, 0.6)
    v = np.where((x <= -1.2) & (v < 0), 0, v)
    i = np.clip((x + 1.2) / (xs[1] - xs[0]), 0, len(xs) - 1.001)
    j = np.clip((v + 0.07) / (vs[1] - vs[0]), 0, len(vs) - 1.001)
    i0, j0 = i.astype(int), j.astype(int)
    sigue.append((x >= 0.5, i0, j0, i - i0, j - j0))
for _ in range(260):
    N = np.full(X.shape, np.inf)
    for m, i, j, p, q in sigue:
        t = T[i, j] * (1 - p) * (1 - q) + T[i + 1, j] * p * (1 - q) + T[i, j + 1] * (1 - p) * q + T[i + 1, j + 1] * p * q
        N = np.minimum(N, 1 + np.where(m, 0, t))
    if np.abs(N - T).max() < 1e-6:
        break
    T = N


def minimo(x):
    return np.interp(x, xs, T[:, 280])


z = np.linspace(-0.6, -0.4, 9)
print("mínimo por salida", dict(zip(z.round(3).tolist(), minimo(z).round(1).tolist())), "media", minimo(np.linspace(-0.6, -0.4, 400)).mean().round(1))
for c in ("nadie", "rapido"):
    cerca, lejos, baratas = [], [], []
    for p in sorted(glob.glob(f"{sys.argv[1]}/{c}/s*.json")):
        ep = np.array(json.load(open(p))["ep"])
        sem = np.random.SeedSequence([int(p[-10:-5]), 6060]).generate_state(1)[0]            # la salida de cada intento no depende de la red
        x0 = np.random.default_rng(int(sem)).uniform(-0.6, -0.4, len(ep))
        f, n, de_mas = (ep[:, 0] >= 150_000) & (ep[:, 2] == 1), ep[:, 1], ep[:, 1] - minimo(x0)
        if f.sum() < 20:
            continue
        cerca.append((de_mas[f] < 20).mean())
        lejos.append((de_mas[f & (x0 < -0.45)] < 20).mean())
        baratas += list(x0[f & (n <= 90)])
    print(f"{c}, {len(cerca)} vidas, último cuarto: a menos de 20 pasos del mínimo de su salida {np.mean(cerca):.3f}; saliendo de más lejos que -0.45 {np.mean(lejos):.3f}; "
          f"llegadas de 90 o menos {len(baratas)}, de más cerca que -0.45 {np.mean(np.array(baratas) > -0.45):.3f}")
