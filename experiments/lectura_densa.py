"""¿Cómo lee una sinapsis local un código denso? Lecturas en línea de 3 factores sobre áreas congeladas.

Las áreas (V1, V2) aprenden sin etiquetas en una pasada sobre las primeras `--train` imágenes
(como `criba_area.py`); después se congelan y, en una segunda pasada sobre las mismas imágenes,
cada variante de lectura aprende en línea (regla delta de 3 factores de `Readout`, lr 0.5, una
pasada) sobre el código de cada nivel; se evalúa en las primeras `--val` de validación.
Variantes (entrada de la lectura, siempre con norma 1 antes de leer):
  plano     el código tal cual (la sonda de exp_predictive)
  centro    h - mu, mu media móvil por unidad (regla de covarianza; las lecturas de la red)
  zscore    (h - mu) / sd por unidad, mu y sd móviles (Efficient BackProp, LeCun et al. 1998)
  topk      sólo los k rasgos más activos por posición (código disperso; Babadi y Sompolinsky
            2014; Litwin-Kumar et al. 2017), centrado
  decor     canales decorrelacionados por posición con una matriz lateral aprendida en línea
            R <- R + eta (I - y y^T) R, y = R (h_p - mu) (regla de blanqueo simétrico; Dalm et
            al. 2024 la usan por parche en capas convolucionales)

  python experiments/lectura_densa.py --name fashion --areas nuevo|base
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from common import RESULTS
from criba_area import OUT, build
from exp_vision import V1, V2, V1_V02, V2_V02, encoder, sheet_shape, split
from bioelastic import Readout

AREAS = dict(nuevo=[V1, V2], base=[V1_V02, dict(V2_V02, nonneg=True)])


def unit(v):
    n = float(np.sqrt(v @ v))
    return v / np.float32(max(n, 1e-6))


class Lector:
    def __init__(self, kind, shape, k=8, rate=0.001, eta_dec=1e-3):
        self.kind = kind; self.shape = shape; D = int(np.prod(shape))
        self.R = Readout(10, capacity=D, consolidation=0.0, lr=0.5)
        self.R.n = D
        self.rate = rate; self.k = k; self.t = 0
        self.mu = np.zeros(D, np.float32); self.m2 = np.zeros(D, np.float32)
        if kind == "decor":
            F = shape[2]
            self.Rd = np.eye(F, dtype=np.float32); self.eta = eta_dec
            self.cmu = np.zeros(F, np.float32); self.cs = np.float32(0.0)
            self.every = 1 if F <= 256 else 8                 # V2 ancho: se actualiza cada 8 imágenes
            self.acc = np.zeros((F, F), np.float32); self.nacc = 0

    def _x(self, code, learn):
        h = code.ravel().astype(np.float32)
        if self.kind == "topk":
            c = code.reshape(-1, code.shape[2])
            kth = np.partition(c, c.shape[1] - self.k, axis=1)[:, c.shape[1] - self.k]
            h = np.where(c >= np.maximum(kth[:, None], 1e-12), c, 0.0).ravel().astype(np.float32)
        if self.kind == "decor":
            P = code.reshape(-1, code.shape[2]).astype(np.float32)
            if learn:
                r = np.float32(max(self.rate, 1.0 / (self.t + 1)))
                self.cmu += r * (P.mean(axis=0) - self.cmu)
                self.cs += r * (np.float32(((P - self.cmu) ** 2).sum(axis=1).mean()) - self.cs)
            Y = ((P - self.cmu) / np.sqrt(max(float(self.cs), 1e-12))) @ self.Rd.T
            if learn and self.t > 50:                    # blanqueo simétrico en línea
                self.acc += (Y.T @ Y) / np.float32(len(Y)); self.nacc += 1
                if self.nacc == self.every:
                    C = self.acc / np.float32(self.nacc); F = len(C)
                    self.Rd += np.float32(self.eta * self.every) * (np.eye(F, dtype=np.float32) - C) @ self.Rd
                    self.acc[:] = 0.0; self.nacc = 0
            return unit(Y.ravel())
        if self.kind == "plano":
            return unit(h)
        h = unit(h)
        if learn:
            r = np.float32(max(self.rate, 1.0 / (self.t + 1)))
            self.mu += r * (h - self.mu); self.m2 += r * (h * h - self.m2)
        x = h - self.mu
        if self.kind == "zscore":
            x = x / np.sqrt(np.maximum(self.m2 - self.mu ** 2, 0.0) + np.float32(1e-8))
        return unit(x)

    def step(self, code, y):
        x = self._x(code, True); self.t += 1
        idx = np.arange(len(x))
        pred = int(np.argmax(self.R.potentials(idx, x)))
        self.R.learn(idx, x, int(y))
        return pred == y

    def predict(self, code):
        x = self._x(code, False)
        return int(np.argmax(self.R.potentials(np.arange(len(x)), x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="fashion")
    ap.add_argument("--areas", default="nuevo")
    ap.add_argument("--train", type=int, default=10000)
    ap.add_argument("--val", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", default="plano,centro,zscore,topk,decor")
    ap.add_argument("--tag", default="f10l")
    args = ap.parse_args()
    E = encoder(args.name)
    (Xtr, ytr), (Xva, yva), _ = split(args.name, args.seed)
    areas = build(AREAS[args.areas], sheet_shape(args.name), args.seed)
    t0 = time.time()
    for i in range(args.train):                            # 1) las áreas aprenden sin etiquetas
        x = E(Xtr[i])
        for a in areas:
            x = a.encode(x)
        for a in areas:
            a.learn()
    for a in areas:
        a.plastic = False; a._cache = None
    kinds = args.kinds.split(",")
    L = [{k: Lector(k, a.out_shape) for k in kinds} for a in areas]
    hits = [{k: 0 for k in l} for l in L]
    for i in range(args.train):                            # 2) lecturas en línea, una pasada
        x = E(Xtr[i])
        for j, a in enumerate(areas):
            x = a.encode(x)
            for k in L[j]:
                hits[j][k] += L[j][k].step(x, int(ytr[i]))
    val = [{k: 0 for k in l} for l in L]
    for i in range(args.val):
        x = E(Xva[i])
        for j, a in enumerate(areas):
            x = a.encode(x)
            for k in L[j]:
                val[j][k] += L[j][k].predict(x) == int(yva[i])
    res = dict(name=args.name, areas=args.areas, seed=args.seed, n_train=args.train, n_val=args.val,
               preq=[{k: v / args.train for k, v in h.items()} for h in hits],
               val=[{k: v / args.val for k, v in h.items()} for h in val], secs=time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.tag}_{args.name}_{args.areas}_s{args.seed}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["val"]), flush=True)


if __name__ == "__main__":
    main()
