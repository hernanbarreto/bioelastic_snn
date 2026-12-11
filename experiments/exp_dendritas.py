"""Prototipo de piramidales de dos compartimentos (paquete bioelastic.dendritas).

Protocolo común (el de diag_depth.py): Fashion-MNIST, una sola pasada online sobre las
primeras 55 000 de entrenamiento en el orden de la semilla; se mide sobre la validación
(últimas 5 000 de entrenamiento). El test no se toca. Sonda lineal: ridge sobre 5 000 códigos
de imágenes ya vistas (congelado), medida en la validación.

  fase1   la red actual (FeatureArea V1, V2, V3) por profundidad
  fase3   red dendrítica por profundidad, reservorio, backprop, XOR / paridad
  fase4   señal autosupervisada en lugar de etiquetas

Resultados en caché reanudable: results/dendritas/<fase>_<config>_s<semilla>.json

  python experiments/exp_dendritas.py fase1 --seeds 0,1,2,3,4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
OUT = ROOT / "results" / "dendritas"

N_TRAIN, N_PROBE = 55_000, 5_000


def cached(name: str, fn):
    """Ejecuta fn() salvo que results/dendritas/<name>.json ya exista (reanudable)."""
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    t0 = time.time()
    res = fn()
    res["seconds"] = round(time.time() - t0, 1)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(p)
    print(name, json.dumps(res), flush=True)
    return res


def fashion_split(seed: int):
    from bioelastic.datasets import load_fashion
    Xtr, ytr, _, _ = load_fashion()
    order = np.random.default_rng(seed).permutation(N_TRAIN)
    return Xtr[order], ytr[order], Xtr[N_TRAIN:], ytr[N_TRAIN:]


def ridge_dense(Ztr, ytr, Zva, yva, C=10, lams=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Sonda lineal: mínimos cuadrados regularizados con sesgo; el mejor lambda en validación
    (cota optimista e igual para todos los modelos)."""
    Ztr = np.asarray(Ztr, np.float64); Zva = np.asarray(Zva, np.float64)
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    A = np.hstack([(Ztr - mu) / sd, np.ones((len(Ztr), 1))])
    B = np.hstack([(Zva - mu) / sd, np.ones((len(Zva), 1))])
    Y = np.eye(C)[ytr]
    best = 0.0
    if A.shape[1] <= A.shape[0]:
        G = A.T @ A; R = A.T @ Y
        for lam in lams:
            W = np.linalg.solve(G + lam * len(A) / 100 * np.eye(len(G)), R)
            best = max(best, float(np.mean((B @ W).argmax(1) == yva)))
    else:
        K = A @ A.T; Kb = B @ A.T
        for lam in lams:
            al = np.linalg.solve(K + lam * len(A) / 100 * np.eye(len(K)), Y)
            best = max(best, float(np.mean((Kb @ al).argmax(1) == yva)))
    return best


# --------------------------------------------------------------------------------------------
# Fase 1: la red actual (áreas FeatureArea de diag_depth.py), sonda por profundidad
# --------------------------------------------------------------------------------------------

def fase1_seed(seed: int):
    from scipy import sparse
    from diag_depth import V1, V2, encoder, online_readout, ridge, unit_sparse
    from bioelastic import FeatureArea
    E = encoder()
    Xtr, ytr, Xva, yva = fashion_split(seed)
    specs = [V1, V2, V2]                       # V3 = mismas constantes que V2, sobre V2
    areas, shape = [], (28, 28, 1)
    for s in specs:
        a = FeatureArea(shape, **s); areas.append(a); shape = a.out_shape
    t0 = time.time()
    for x in Xtr:                              # una sola pasada online, de abajo hacia arriba
        X = E(x)
        for a in areas:
            X = a.encode(X); a.learn()
    t_train = time.time() - t0
    for a in areas:
        a.plastic = False

    def codes(Xs):
        out = [[] for _ in areas]
        for x in Xs:
            X = E(x)
            for i, a in enumerate(areas):
                X = a.encode(X); out[i].append(sparse.csr_matrix(X.reshape(1, -1)))
        return [unit_sparse(sparse.vstack(o).tocsr()) for o in out]

    tr = codes(Xtr[N_TRAIN - N_PROBE:])        # imágenes ya vistas, red congelada
    va = codes(Xva)
    ytp = ytr[N_TRAIN - N_PROBE:]
    res = dict(seed=seed, n_train=N_TRAIN, train_seconds=round(t_train, 1), levels={})
    for i, name in enumerate(("V1", "V2", "V3")):
        res["levels"][name] = dict(
            dims=int(tr[i].shape[1]),
            density=float(va[i].nnz / np.prod(va[i].shape)),
            alive=int(areas[i].alive.sum()),
            ridge=ridge(tr[i], ytp, va[i], yva),
            online=online_readout(tr[i], ytp, va[i], yva))
    return res


def fase1(seeds):
    rows = [cached(f"fase1_s{s}", lambda s=s: fase1_seed(s)) for s in seeds]
    for lv in ("V1", "V2", "V3"):
        r = np.array([x["levels"][lv]["ridge"] for x in rows])
        o = np.array([x["levels"][lv]["online"] for x in rows])
        print(f"{lv}: ridge {100 * r.mean():.2f} ± {100 * r.std():.2f}  "
              f"online {100 * o.mean():.2f} ± {100 * o.std():.2f}  ({len(rows)} semillas)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fase")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    args, rest = ap.parse_known_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.fase == "fase1":
        fase1(seeds)
    else:
        raise SystemExit(f"fase desconocida: {args.fase}")


if __name__ == "__main__":
    main()
