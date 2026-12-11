"""Etapa 2: una capa en spikes contra controles del mismo tamaño.

Hipótesis: una capa de piramidales de dos compartimentos, con crédito local por el apical
(regla de ráfagas con meseta graduada y ganancia apical normalizada), aprende representaciones
mejores que un reservorio del mismo número de neuronas y sinapsis, y que Hebb convencional con
k-WTA, con costo en spikes acotado.

Protocolo: una pasada online sobre las primeras 55 000 imágenes de entrenamiento en el orden de
la semilla; validación = últimas 5 000; sonda ridge sobre 5 000 imágenes ya vistas, red congelada.
Criterios en results/dendritas/criterios_etapa2.json (fijados antes de medir).

Modelos (300 neuronas ocultas, 784 x 300 sinapsis):
  spk      regla completa (meseta graduada K y gnorm según kw)
  spk_res  la misma red con la capa oculta fija al azar (sólo aprende la salida)
  hebb     Hebb convencional con k-WTA (instar sobre las k ganadoras), en tasas

Métricas: sonda (y en entrada con ruido gaussiano 0.2), precisión de la salida, dimensión
efectiva, deriva de la tasa media entre el primer y el último 10 % del flujo, spikes por
inferencia.

  python experiments/exp_etapa2.py --data fashion --models spk,spk_res,hebb --seeds 0-9 --kw ...
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from exp_dendritas import N_PROBE, N_TRAIN, _kw, cached, ridge_dense  # noqa: E402

H = 300


def load(name):
    from bioelastic.datasets import load_fashion, load_mnist
    X, y, _, _ = load_mnist() if name == "mnist" else load_fashion()
    return X.reshape(len(X), -1).astype(np.float32) / 255.0, y


def part_ratio(Z):
    Z = np.asarray(Z, float); Z = Z - Z.mean(0)
    ev = np.clip(np.linalg.eigvalsh(np.cov(Z.T)), 0, None)
    return float(ev.sum() ** 2 / (np.sum(ev ** 2) + 1e-12))


class HebbKWTA:
    """Hebb convencional con k-WTA: las k neuronas con mayor activación mueven sus pesos hacia la
    entrada (instar, W_i += eta (x - W_i)); el código es la activación de las ganadoras."""

    def __init__(self, n_in, n, k=15, eta=0.02, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.random((n, n_in)).astype(np.float32)
        self.W /= np.linalg.norm(self.W, axis=1, keepdims=True)
        self.k, self.eta = k, eta

    def code(self, x):
        a = self.W @ x
        out = np.zeros_like(a); top = np.argpartition(a, -self.k)[-self.k:]
        out[top] = a[top]
        return out, top

    def learn(self, x):
        _, top = self.code(x)
        xn = x / (np.linalg.norm(x) + 1e-6)
        self.W[top] += self.eta * (xn - self.W[top])


def run(data, model, seed, kw):
    from bioelastic.dendritas import DendriticNet, Params
    X, y = load(data)
    order = np.random.default_rng(seed).permutation(N_TRAIN)
    va = np.arange(N_TRAIN, N_TRAIN + 5000)
    noise = np.random.default_rng(1000 + seed)
    Xn = np.clip(X[va] + noise.normal(0, 0.2, X[va].shape).astype(np.float32), 0, 1)
    t0 = time.time()
    rates = []
    if model == "hebb":
        net = HebbKWTA(784, H, seed=seed, **{k: v for k, v in kw.items() if k in ("k", "eta")})
        for i in order:
            net.learn(X[i])
        enc = lambda x: net.code(x)[0]
        acc, spikes = None, None
    else:
        p = Params(**kw)
        net = DendriticNet([784, H, 100], 10, p, seed=seed, reservoir=(model == "spk_res"))
        for n, i in enumerate(order):
            net.step(X[i], int(y[i]))
            if n < 5500 or n >= N_TRAIN - 5500:
                rates.append(float(net.cnt_e[1].mean()))
        def enc(x):
            net.step(x, -1, learn=False)
            return net.unit_counts(1)[0]
        preds, sp = [], []
        for i in va:
            out = net.step(X[i], -1, learn=False)
            preds.append(int(np.argmax(out + 1e-3 * np.random.default_rng(int(i)).random(10))))
            sp.append(net.spikes())
        acc, spikes = float(np.mean(np.array(preds) == y[va])), float(np.mean(sp))
    t_train = time.time() - t0
    tr = order[-N_PROBE:]
    Ztr = np.array([enc(X[i]) for i in tr]); Zva = np.array([enc(X[i]) for i in va])
    Zn = np.array([enc(x) for x in Xn])
    res = dict(data=data, model=model, seed=seed, kw=kw, H=H, synapses=784 * H,
               probe=ridge_dense(Ztr, y[tr], Zva, y[va]),
               probe_noise=ridge_dense(Ztr, y[tr], Zn, y[va]),
               val_acc=acc, dim=part_ratio(Zva), spikes_per_inference=spikes,
               rate_drift=(float(np.mean(rates[-5500:]) / max(np.mean(rates[:5500]), 1e-9)) if rates else None),
               seconds=round(t_train, 1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="fashion")
    ap.add_argument("--models", default="spk,spk_res,hebb")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--kw", default="")
    a = ap.parse_args()
    lo, hi = (a.seeds.split("-") + [None])[:2]
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(s) for s in a.seeds.split(",")]
    kw = _kw(a.kw)
    tag = "_".join(f"{k}{v}" for k, v in sorted(kw.items()))
    for m in a.models.split(","):
        k = {} if m == "hebb" else kw
        t = "" if m == "hebb" else tag
        for s in seeds:
            cached(f"e2_{a.data}_{m}" + (f"_{t}" if t else "") + f"_s{s}", lambda: run(a.data, m, s, k))


if __name__ == "__main__":
    main()
