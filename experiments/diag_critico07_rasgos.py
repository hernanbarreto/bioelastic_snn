"""¿El crítico no ve a 4 a 6 pasos de la caída porque sus rasgos no alcanzan o porque su regla no lo aprende? Con las ocultas enseñadas y quietas, los rasgos son fijos: se ajusta fuera de línea
la mejor lectura lineal del premio que de verdad siguió, y se le hace la misma pregunta que al crítico. Se ajusta con los primeros dos tercios y se pregunta en el resto.

También, lo mismo con una capa oculta propia del crítico.

    python experiments/diag_critico07_rasgos.py semilla,...
"""
import json
import sys

import diag_breakout07 as D
import diag_critico07 as C
import numpy as np

c, A, B = "ocultas enseñadas quietas, sin marco", 225_000, 300_000


def rasgos(X, e):
    """Entrada normalizada y ocultas, como en Cerebro::percibir."""
    ns, h, out = D.BK.N_SENTIDOS, X[:, :D.BK.N_SENTIDOS].clip(0, 1), []
    for w, b in zip(e["W"][:2], e["b"]):
        w = np.array(w, np.float32).reshape(len(b), -1)
        h = 1 / (1 + np.exp(-(4 * (h @ w.T + np.array(b, np.float32)) - 2)))
        out.append(h)
    assert w.shape[0] == 32 and X.shape[1] == ns + 2
    return np.concatenate([3 * X / np.linalg.norm(X, axis=1, keepdims=True), *out], 1)


def pregunta(R, V):
    """Con V (pasos x actos): en los decisivos, si espera más del bueno que del fatal, por cuántos pasos faltan."""
    dist, falta = R[:, 2], R[:, 3]
    fatal = (falta - 1)[:, None] - np.abs(dist[:, None] - (np.arange(3) - 1)) < 0
    dec = (falta - np.abs(dist) >= 0) & fatal.any(1) & ~fatal.all(1) & (falta > 1)
    s = {}
    for n, a, b in (("2-3", 2, 3), ("4-6", 4, 6), ("7+", 7, 99), ("todos", 2, 99)):
        i = np.nonzero(dec & (falta >= a) & (falta <= b))[0]
        s[n] = float(np.mean([(V[k, ~fatal[k]][:, None] > V[k, fatal[k]][None]).mean() for k in i]))
    return s


def capa_propia(X, G, Q, m, n=64, vueltas=6, paso=3e-3, semilla=0):
    """Una capa oculta solo para el crítico, ajustada por descenso (Adam) a lo que siguió: si ni así distingue, tampoco lo hará con una regla local."""
    r = np.random.default_rng(semilla)
    P = [r.standard_normal((X.shape[1], n)) / np.sqrt(8), np.zeros(n), np.zeros(n), np.zeros(1)]
    M, S, t = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P], 0
    f = lambda x: np.maximum(0, x @ P[0] + P[1]) @ P[2] + P[3][0]  # noqa: E731
    for _ in range(vueltas):
        o = r.permutation(m)
        for k in range(0, m - 63, 64):
            x, y = X[o[k:k + 64]], G[o[k:k + 64]]
            h = np.maximum(0, x @ P[0] + P[1])
            d = (h @ P[2] + P[3][0] - y) / 64
            e = d[:, None] * P[2] * (h > 0)
            g, t = [x.T @ e, e.sum(0), h.T @ d, np.array([d.sum()])], t + 1
            for p, q, a, b in zip(P, g, M, S):
                a += 0.1 * (q - a)
                b += 0.001 * (q * q - b)
                p -= paso * (a / (1 - 0.9**t)) / (np.sqrt(b / (1 - 0.999**t)) + 1e-8)
    return np.stack([f(q) for q in Q], 1), f(X)


for s in (int(x) for x in sys.argv[1].split(",")):
    r = D.vida(c, s, D.T0, decisiones=(A, B))
    R, n = np.array(r["decisiones"], np.float32), D.BK.N_SENTIDOS + 2
    X = np.zeros((4, len(R), n), np.float32)
    for t, q in enumerate(r["entradas"]):
        for k, z in enumerate(q):
            for i, v in z:
                X[k, t, i] = v
    e = D.ensenada(430_000 + s % 4)
    P = [rasgos(x, e) for x in X]
    prem, V = np.append(R[1:, 5], 0), R[:, [11, 14, 17]]
    m = 2 * len(R) // 3
    print(s, "el crítico            ", {k: round(v, 3) for k, v in pregunta(R[m:], V[m:]).items()}, flush=True)
    for g in (0.97, 0.9):
        G = np.zeros(len(R))
        for i in range(len(R) - 2, -1, -1):
            G[i] = prem[i] + g * G[i + 1]
        W, z = capa_propia(3 * X[0] / np.linalg.norm(X[0], axis=1, keepdims=True), G, [3 * x / np.linalg.norm(x, axis=1, keepdims=True) for x in X[1:]], m)
        print(s, f"capa propia, gamma {g}", {k: round(v, 3) for k, v in pregunta(R[m:], W[m:]).items()}, "explica %.3f" % (1 - np.var(G[m:] - z[m:]) / np.var(G[m:])), flush=True)
        for nom, F, Q in (("mejor lectura lineal", P[0], P[1:]), ("solo la entrada", P[0][:, :n], [p[:, :n] for p in P[1:]])):
            M = F[:m].astype(np.float64)
            w = np.linalg.solve(M.T @ M + 1e-2 * np.eye(M.shape[1]), M.T @ G[:m])
            z = F[m:] @ w
            print(s, f"{nom}, gamma {g}", {k: round(v, 3) for k, v in pregunta(R[m:], np.stack([q @ w for q in Q], 1)[m:]).items()}, "explica %.3f de lo que siguió" % (1 - np.var(G[m:] - z) / np.var(G[m:])), flush=True)
