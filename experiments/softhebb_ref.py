"""Control de referencia: SoftHebb mínimo en numpy (Journé et al. 2023, arXiv 2209.11883).

Reproduce lo que el artículo describe como causa de que la profundidad sume con Hebb local, para
medir con nuestro presupuesto y nuestra sonda si la profundidad suma ahí:
  capa      BN (media y varianza por canal, en línea) -> conv (stride 1, relleno "same")
            -> triángulo (u - media de canales, rectificado, ^potencia) -> pooling
  regla     y = softmax(u / tau) entre canales en cada posición; anti-Hebb blando: el signo de
            y se invierte para todos menos el que más responde; dW_k = eta_k * <y_k (x - u_k W_k)>
            (suma sobre lote y posiciones, dividida por su máximo absoluto en la capa),
            eta_k = eta * |r_k - 1|^q con r_k = |W_k|. La normalización del paso por su máximo
            es un supuesto: la recordamos del código publicado, que no pudimos abrir; sin ella,
            con |W| ~ R la regla de Oja diverge (u grande).
  CIFAR-10  (Tabla 4) 96 rasgos 5x5, MaxPool 4x4/2; 384 3x3, MaxPool 4x4/2; 1536 3x3,
            AvgPool 2x2/2; potencias 0.7, 1.4, 1.0; eta 0.08, 0.005, 0.01; q 0.5; lote 10
  init      W ~ N(0, s^2), s = R sqrt(pi / (2 N)) (todas las neuronas aprenden con R > 2.5)
Diferencias con el artículo (decisiones nuestras): todas las capas aprenden a la vez en una sola
pasada (es nuestro protocolo); el BN usa medias móviles (constante `bn_tau`), sin parámetros
aprendidos; tau = 1 en todas las capas (el artículo da 1/tau = 1 sólo para la primera); la
lectura es la ridge cerrada de `exp_predictive` (últimas `n_ridge` de entrenamiento, filas de
norma 1), no el clasificador lineal con dropout de 50 épocas del artículo.

  python experiments/softhebb_ref.py --train 45000 --layers 3 --seed 0 --tag f9d
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from common import RESULTS

SPECS = [dict(cout=96, k=5, pool=("max", 4, 2, 1), power=0.7, eta=0.08),
         dict(cout=384, k=3, pool=("max", 4, 2, 1), power=1.4, eta=0.005),
         dict(cout=1536, k=3, pool=("avg", 2, 2, 0), power=1.0, eta=0.01)]


def im2col(X, k):
    """(B, H, W, C) -> (B*H*W, k*k*C) con relleno de ceros k // 2 (salida del mismo tamaño)."""
    p = k // 2
    Xp = np.pad(X, ((0, 0), (p, p), (p, p), (0, 0)))
    v = sliding_window_view(Xp, (k, k), axis=(1, 2))         # (B, H, W, C, k, k)
    B, H, W, C = X.shape
    return np.ascontiguousarray(v.transpose(0, 1, 2, 4, 5, 3)).reshape(B * H * W, k * k * C)


def pool(A, kind, size, stride, pad):
    if kind == "max":
        A = np.pad(A, ((0, 0), (pad, pad), (pad, pad), (0, 0)), constant_values=-np.inf)
        v = sliding_window_view(A, (size, size), axis=(1, 2))[:, ::stride, ::stride]
        return v.max(axis=(4, 5))
    v = sliding_window_view(A, (size, size), axis=(1, 2))[:, ::stride, ::stride]
    return v.mean(axis=(4, 5))


class SoftHebbLayer:
    def __init__(self, cin, cout, k, pool, power, eta, tau=1.0, q=0.5, R=25.0, bn_tau=1000.0,
                 anti=True, seed=0):
        self.cin, self.cout, self.k = cin, cout, k
        self.pool_spec = pool; self.power = power; self.eta = eta; self.tau = tau; self.q = q
        self.anti = anti
        N = k * k * cin
        rng = np.random.default_rng(seed)
        self.W = (rng.standard_normal((cout, N)) * R * np.sqrt(np.pi / (2 * N))).astype(np.float32)
        self.mu = np.zeros(cin, np.float32); self.m2 = np.ones(cin, np.float32); self.nb = 0
        self.bn_tau = bn_tau

    def forward(self, X, learn=False):
        B, H, W, C = X.shape
        Xf = X.reshape(-1, C)
        if learn:                                              # estadísticas en línea del BN
            self.nb += 1
            r = np.float32(1.0 / min(self.nb, self.bn_tau))
            self.mu += r * (Xf.mean(0) - self.mu); self.m2 += r * ((Xf * Xf).mean(0) - self.m2)
        sd = np.sqrt(np.maximum(self.m2 - self.mu ** 2, 0.0) + 1e-5)
        cols = im2col(((X - self.mu) / sd).astype(np.float32), self.k)
        u = cols @ self.W.T                                    # (B*H*W, cout)
        if learn:
            z = u / np.float32(self.tau); z -= z.max(1, keepdims=True)
            y = np.exp(z); y /= y.sum(1, keepdims=True)
            if self.anti:
                top = u.argmax(1); rows = np.arange(len(u))
                keep = y[rows, top].copy(); y = -y; y[rows, top] = keep
            dW = y.T @ cols - (y * u).sum(0)[:, None] * self.W
            dW /= np.float32(np.abs(dW).max() + 1e-30)         # paso normalizado (supuesto: ver arriba)
            r = np.linalg.norm(self.W, axis=1)
            eta = np.float32(self.eta) * np.abs(r - 1.0) ** np.float32(self.q)
            self.W += (eta[:, None] * dW).astype(np.float32)
        t = u - u.mean(1, keepdims=True)                       # triángulo
        np.maximum(t, 0.0, out=t)
        if self.power != 1.0:
            t = t ** np.float32(self.power)
        return pool(t.reshape(B, H, W, self.cout), *self.pool_spec).astype(np.float32)


def build(layers, seed=0, **kw):
    out = []; cin = 3
    for i, s in enumerate(SPECS[:layers]):
        out.append(SoftHebbLayer(cin, s["cout"], s["k"], s["pool"], s["power"], s["eta"],
                                 seed=seed + i, **kw))
        cin = s["cout"]
    return out


def features(net, X, batch=50):
    """Salida de cada capa (y los píxeles), aplanada, para todas las imágenes de X."""
    outs = [[] for _ in range(len(net) + 1)]
    for i in range(0, len(X), batch):
        A = X[i:i + batch].astype(np.float32) / 255.0
        outs[0].append(A.reshape(len(A), -1))
        for j, L in enumerate(net):
            A = L.forward(A)
            outs[j + 1].append(A.reshape(len(A), -1))
    return [np.concatenate(o) for o in outs]


def unit_rows(M):
    return M / np.maximum(np.sqrt((M * M).sum(1, keepdims=True)), 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=45000)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val", type=int, default=2000)
    ap.add_argument("--n-ridge", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--R", type=float, default=25.0)
    ap.add_argument("--no-anti", action="store_true")
    ap.add_argument("--random", action="store_true", help="control: pesos aleatorios sin aprender")
    ap.add_argument("--tag", default="f9d")
    ap.add_argument("--cond", default="base")
    args = ap.parse_args()
    from exp_predictive import _ridge_dual
    from exp_vision import split
    (Xtr, ytr), (Xva, yva), _ = split("cifar10", args.seed)
    Xtr, ytr = Xtr[:args.train], ytr[:args.train]
    net = build(args.layers, seed=args.seed, tau=args.tau, R=args.R, anti=not args.no_anti)
    t0 = time.time(); log = []
    for i in range(0, 0 if args.random else args.train, args.batch):
        A = Xtr[i:i + args.batch].astype(np.float32) / 255.0
        for L in net:
            A = L.forward(A, learn=True)
        if (i // args.batch + 1) % 500 == 0:
            row = dict(step=i + args.batch, secs=round(time.time() - t0),
                       norm=[float(np.median(np.linalg.norm(L.W, axis=1))) for L in net])
            log.append(row); print(json.dumps(row), flush=True)
    if args.random:                                            # BN con las estadísticas reales
        for i in range(0, min(args.train, 5000), args.batch):
            A = Xtr[i:i + args.batch].astype(np.float32) / 255.0
            for L in net:
                eta = L.eta; L.eta = 0.0
                A = L.forward(A, learn=True); L.eta = eta
    train_secs = time.time() - t0
    lo = args.train - args.n_ridge
    Ftr = features(net, Xtr[lo:]); Fva = features(net, Xva[:args.val])
    names = ["pix"] + [f"L{j + 1}" for j in range(len(net))]
    ridge = {}
    for nm, a, b in zip(names, Ftr, Fva):
        ridge[nm] = _ridge_dual(unit_rows(a), ytr[lo:], unit_rows(b), yva[:args.val])
        print(nm, a.shape[1], ridge[nm], flush=True)
    res = dict(tag=args.tag, cond=args.cond, seed=args.seed, n_train=args.train, n_ridge=args.n_ridge,
               n_val=args.val, layers=args.layers, batch=args.batch, tau=args.tau, R=args.R,
               anti=not args.no_anti, random=args.random, ridge=ridge, train_secs=train_secs,
               dims={nm: int(a.shape[1]) for nm, a in zip(names, Ftr)}, log=log,
               specs=SPECS[:args.layers])
    out = RESULTS / f"softhebb_{args.tag}_{args.cond}_s{args.seed}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("cond", "ridge", "train_secs")}, default=float))


if __name__ == "__main__":
    main()
