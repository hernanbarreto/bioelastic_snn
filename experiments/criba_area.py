"""Criba del área visual contra la capa de SoftHebb (Journé et al. 2023, arXiv 2209.11883).

Mismo protocolo que `softhebb_ref.py`: CIFAR-10, las primeras `--train` imágenes del orden de la
semilla en una pasada, ridge cerrada por nivel ajustada con las últimas `--n-ridge` de esas y
evaluada en las primeras `--val` de validación (filas de norma 1, mejor lambda). Sólo la pila de
áreas sensoriales (`FeatureArea`), sin el resto de la red: cada área codifica la lámina que le
sube la anterior y después todas aprenden (como en `Cortex`).

Cada condición es una lista JSON de especificaciones de área (V1, V2, ...). Con `random` en una
especificación el área arranca llena de rasgos aleatorios (gaussianos de norma 1; con `nonneg`,
su valor absoluto) y no aprende nada salvo las estadísticas de `bn`: es el control de «la
arquitectura sola». Con `"init": "random"` arranca igual pero aprende con su regla. `local` en
la especificación activa el error local con las etiquetas.

Las condiciones de la criba f10c (results/criba4/) se corrieron con nombres de opción previos
a la limpieza: `tri` (triángulo; `dot` = sobre W x) y `sh` (SoftHebb) son hoy `soft`, que
implica el triángulo sobre W x; `tri` sin `sh` era el triángulo con el diccionario por STDP
(descartado) y el triángulo sobre el coseno (descartado: V1 -2.0 con pesos aleatorios).

  python experiments/criba_area.py --cond base \
      --areas '[{"rf":5,"pool":2,"max_features":256,"theta":0.95,"floor":0.3,"k":8}, ...]'
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from scipy import sparse

from common import RESULTS
from exp_predictive import _ridge_dual, unit_sparse_vec
from exp_vision import encoder, sheet_shape, split
from bioelastic.area import FeatureArea

OUT = RESULTS / "criba4"


def fill_random(a: FeatureArea, rng, nonneg: bool):
    """Llena el diccionario con rasgos aleatorios (gaussianos de norma 1; con `nonneg`, |.|)."""
    W = rng.standard_normal((a.F, a.D)).astype(np.float32)
    if nonneg:
        W = np.abs(W)
    a.W[:] = W / np.linalg.norm(W, axis=1, keepdims=True)
    a.alive[:] = True; a.n = a.F
    if a.soft is not None:                                 # nace joven (norma R)
        a.gn[:] = np.float32(a.soft["R"])


def make_random(a: FeatureArea, rng, nonneg: bool):
    """Área llena de rasgos aleatorios que no cambian (sólo se mueve la estadística de `bn`)."""
    fill_random(a, rng, nonneg)
    a.lr = 0.0; a.lr_min = 0.0; a.neurogenesis = False; a.maintain_every = 0
    a.local = None


def build(specs, shape, seed):
    areas = []; rng = np.random.default_rng(seed + 12345)
    for i, s in enumerate(specs):
        s = dict(s); rnd = bool(s.pop("random", False)); init = s.pop("init", "")
        extra = dict(n_classes=10, seed=seed + 100 + i) if s.get("local") else {}
        a = FeatureArea(shape, **s, **extra)
        if rnd:
            make_random(a, rng, bool(s.get("nonneg")))
        elif init == "random":                             # arranca aleatorio y aprende
            fill_random(a, rng, bool(s.get("nonneg")))
        a.random = rnd
        areas.append(a); shape = a.out_shape
    return areas


def levels(areas, x):
    out = [x]
    for a in areas:
        x = a.encode(x)
        out.append(x)
    return out


def rows_of(areas, E, X):
    rows = None
    for img in X:
        lv = levels(areas, E(img))
        if rows is None:
            rows = [[] for _ in lv]
        for k, L in enumerate(lv):
            idx, h = unit_sparse_vec(L)
            rows[k].append(sparse.csr_matrix((h, (np.zeros(len(idx), int), idx)), shape=(1, L.size)))
    return [sparse.vstack(r).tocsr() for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    ap.add_argument("--areas", required=True, help="lista JSON de especificaciones de área")
    ap.add_argument("--name", default="cifar10")
    ap.add_argument("--train", type=int, default=5000)
    ap.add_argument("--n-ridge", type=int, default=2000)
    ap.add_argument("--val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="f10c")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{args.tag}_{args.name}_{args.cond}_s{args.seed}.json"
    if args.skip_existing and out.exists():
        print("ya está", out); return
    specs = json.loads(args.areas)
    E = encoder(args.name)
    (Xtr, ytr), (Xva, yva), _ = split(args.name, args.seed)
    Xtr, ytr = Xtr[:args.train], ytr[:args.train]
    areas = build(specs, sheet_shape(args.name), args.seed)
    t0 = time.time()
    for i in range(args.train):
        x = E(Xtr[i])
        for a in areas:
            x = a.encode(x)
        for a in areas:                                    # aprenden después del pase completo
            if a.random:
                if a.bn is not None and a._bnx is not None:       # sólo la estadística de la entrada
                    a.bn_n += 1
                    r = np.float32(1.0 / min(a.bn_n, float(a.bn["tau"])))
                    a.bn_mu += r * (a._bnx[0] - a.bn_mu); a.bn_m2 += r * (a._bnx[1] - a.bn_m2)
                    a._bnx = None
                a._cache = None
            else:
                a.learn(int(ytr[i]) if a.local is not None else None)
        if (i + 1) % 1000 == 0:
            print(json.dumps(dict(cond=args.cond, step=i + 1, secs=round(time.time() - t0),
                                  features=[int(a.alive.sum()) for a in areas])), flush=True)
    train_secs = time.time() - t0
    for a in areas:
        a.plastic = False; a._cache = None
    t1 = time.time()
    lo = args.train - args.n_ridge
    A = rows_of(areas, E, Xtr[lo:]); B = rows_of(areas, E, Xva[:args.val])
    enc_ms = (time.time() - t1) / (args.n_ridge + args.val) * 1000
    names = ["pix"] + [f"V{j + 1}" for j in range(len(areas))]
    ridge = {nm: _ridge_dual(a, ytr[lo:], b, yva[:args.val]) for nm, a, b in zip(names, A, B)}
    dens = {nm: float(b.nnz / (b.shape[0] * b.shape[1])) for nm, b in zip(names, B)}
    res = dict(tag=args.tag, cond=args.cond, name=args.name, seed=args.seed, n_train=args.train,
               n_ridge=args.n_ridge, n_val=args.val, areas=specs, ridge=ridge, density=dens,
               dims={nm: int(b.shape[1]) for nm, b in zip(names, B)},
               features=[int(a.alive.sum()) for a in areas], created=[int(a.created) for a in areas],
               pruned=[int(a.pruned) for a in areas], train_secs=train_secs, ms_per_step=train_secs / args.train * 1000,
               enc_ms=enc_ms)
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("cond", "ridge", "density", "features", "ms_per_step")}), flush=True)


if __name__ == "__main__":
    main()
