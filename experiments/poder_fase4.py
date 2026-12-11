"""Análisis de poder de la fase 4, sin red (sólo genes y aptitud).

1. Gradiente de selección empírico sobre la plasticidad (Lande y Arnold 1983) en las corridas de
   la semilla 0: regresión de la aptitud relativa (hijos por individuo) sobre el rasgo compuesto
   z = media de log(gen / valor inicial) de los genes de plasticidad, por tasa de cambio.
2. Simulación Wright-Fisher del rasgo con N, generaciones, paso de mutación logarítmico y número
   de semillas; selección w = exp(beta * g(tasa) * z) con un patrón de U conocido; poder de la regla
   de la U preinscrita contra la referencia neutra (beta = 0, el análogo de Baldwin).
"""
import json
import pathlib
import pickle
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from bioelastic.mundo.genoma import DEFECTO, NOMBRES, PLASTICIDAD  # noqa: E402

IDX = [NOMBRES.index(p) for p in PLASTICIDAD]
OUT = RAIZ / "results" / "mundo"


def rasgo(g):
    v = np.maximum(np.asarray(g.v)[IDX], 1e-3 * DEFECTO[IDX])
    return float(np.mean(np.log(v / DEFECTO[IDX])))


def gradiente(nombre):
    with open(OUT / f"{nombre}.pkl", "rb") as fh:
        ev = pickle.load(fh)
    z, w = [], []
    for n in ev.nichos:
        for r in n.mundo.muertos:
            if r.get("genoma") is not None:
                z.append(rasgo(r["genoma"]))
                w.append(r["hijos"])
    z, w = np.array(z), np.array(w, dtype=float)
    if len(z) < 50 or w.mean() == 0:
        return None
    wr = w / w.mean()
    zs = (z - z.mean()) / (z.std() + 1e-12)
    b = float(np.cov(wr, zs)[0, 1] / np.var(zs))           # gradiente por desvío del rasgo
    # error estándar por bootstrap
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(500):
        i = rng.integers(0, len(z), len(z))
        bs.append(np.cov(wr[i], zs[i])[0, 1] / np.var(zs[i]))
    return {"n": int(len(z)), "beta_por_desvio": b, "ee": float(np.std(bs)),
            "desvio_rasgo": float(z.std()), "beta_por_unidad_log": b / (z.std() + 1e-12)}


def simular(beta, patron, N, G, sigma, K, rng, rango=3.0):
    """Devuelve (P[tasa, semilla], B[semilla]): media final del rasgo log por tasa y la neutra."""
    T = len(patron)
    P = np.zeros((T, K))
    B = np.zeros(K)
    for k in range(K):
        for t in range(T + 1):
            s = 0.0 if t == T else beta * patron[t]
            z = np.zeros(N)
            for _ in range(G):
                w = np.exp(s * z)
                hijos = rng.choice(N, N, p=w / w.sum())
                z = np.clip(z[hijos] + rng.normal(0, sigma, N), -rango, rango)
            if t == T:
                B[k] = z.mean()
            else:
                P[t, k] = z.mean()
    return P, B


def regla_U(P, B):
    """Regla preinscrita v2: (i) el máximo de la media entre semillas está en una tasa interior;
    (ii) supera a ambas tasas extremas por más de 2 errores estándar de la diferencia (entre
    semillas); (iii) supera a la referencia neutra (Baldwin) por más de 2 errores estándar."""
    m = P.mean(1)
    K = P.shape[1]
    j = int(np.argmax(m))
    if j in (0, len(m) - 1) or K < 2:
        return False
    for e in (0, len(m) - 1):
        d = P[j] - P[e]
        if d.mean() <= 2 * d.std(ddof=1) / np.sqrt(K):
            return False
    d = P[j] - B
    return bool(d.mean() > 2 * d.std(ddof=1) / np.sqrt(K))


def poder(beta, N, G, sigma, K, reps=200, semilla=0):
    rng = np.random.default_rng(semilla)
    patron = np.array([-1.0, 0.0, 1.0, 0.0, -1.0])     # U verdadera: plasticidad favorecida al medio
    return float(np.mean([regla_U(*simular(beta, patron, N, G, sigma, K, rng)) for _ in range(reps)]))


if __name__ == "__main__":
    res = {"gradientes_semilla0": {}}
    for r in ("tasa0", "tasa0.3", "tasa1", "tasa3", "tasa10", "aptitud", "baldwin"):
        g = gradiente(f"f4r_{r}_s0")
        res["gradientes_semilla0"][r] = g
        print(r, g, flush=True)
    grid = []
    for beta in (0.05, 0.1, 0.2, 0.4):
        for G in (25, 50, 100, 200):
            for sigma in (0.05, 0.1, 0.2):
                for K in (3, 5, 8):
                    p = poder(beta, 20, G, sigma, K, reps=100)
                    grid.append({"beta": beta, "G": G, "sigma": sigma, "K": K, "poder": p})
                    print(grid[-1], flush=True)
    fp = {f"G{G}_K{K}": poder(0.0, 20, G, 0.1, K, reps=200) for G in (50, 100) for K in (3, 5)}
    res["poder"] = grid
    res["falsos_positivos_beta0_sigma0.1"] = fp
    print(fp)
    (OUT / "f4_poder.json").write_text(json.dumps(res, indent=1))
