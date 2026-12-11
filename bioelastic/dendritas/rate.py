"""Versión de tasas (valor esperado) de la misma red, y su techo con retropropagación.

Sirve para separar las causas: lo que falla en la red de spikes y no acá es ruido de spikes;
lo que falla acá también es la regla (o el alineamiento del feedback).

  e_l = f(W_l e_{l-1} + b_l)          tasa de eventos (f: sigmoide de tasa máxima 1)
  salida: p_k = sigmoide(alpha g (y_k - e_k) + logit pb)          enseñanza en el apical
  oculta: u_l - c = Y_l (b_{l+1} - pb e_{l+1}),  p_l = sigmoide(alpha (u_l - c) + logit pb)
  regla:  dW_l = eta (p_l - pb) e_l  e_{l-1}^T      (ráfagas menos pb por eventos)

mode="bp": la misma arquitectura con el gradiente exacto del error cuadrático (referencia).
mode="fixed": sólo aprende la salida (reservorio al azar).
"""
from __future__ import annotations

import numpy as np


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class RateNet:
    def __init__(self, sizes, mode="burst", eta=0.05, alpha=1.0, g=4.0, pb=0.3, y0=0.5,
                 seed=0, gain=4.0, gate="e"):
        self.gate = gate
        rng = np.random.default_rng(seed)
        self.sizes, self.mode, self.eta, self.alpha, self.g, self.pb = sizes, mode, eta, alpha, g, pb
        self.gain = gain
        L = len(sizes) - 1; self.L = L
        self.W = [None] + [rng.standard_normal((sizes[l], sizes[l - 1])) / np.sqrt(sizes[l - 1])
                           for l in range(1, L + 1)]
        self.b = [None] + [np.zeros(sizes[l]) for l in range(1, L + 1)]
        self.Y = [None] + [rng.standard_normal((sizes[l], sizes[l + 1])) * y0 for l in range(1, L)]
        self.lpb = np.log(pb / (1 - pb))

    def forward(self, x):
        e = [np.asarray(x, float)]
        for l in range(1, self.L + 1):
            e.append(_sig(self.gain * (self.W[l] @ e[-1] + self.b[l]) - 2.0))
        return e

    def predict(self, x):
        return int(np.argmax(self.forward(x)[-1]))

    def codes(self, x):
        return self.forward(x)[1:-1]

    def step(self, x, target):
        e = self.forward(x)
        L = self.L
        d = [None] * (L + 1)
        if self.mode == "bp":
            fp = lambda a: self.gain * a * (1 - a)
            d[L] = (target - e[L]) * fp(e[L])
            for l in range(L - 1, 0, -1):
                d[l] = (self.W[l + 1].T @ d[l + 1]) * fp(e[l])
        else:
            p = _sig(self.alpha * self.g * (target - e[L]) + self.lpb)
            d[L] = (p - self.pb) * e[L]
            for l in range(L - 1, 0, -1):
                p = _sig(self.alpha * (self.Y[l] @ d[l + 1]) + self.lpb)
                d[l] = (p - self.pb) * (e[l] if self.gate == "e" else self.gain * e[l] * (1 - e[l]))
        first = L if self.mode == "fixed" else 1
        for l in range(first, L + 1):
            self.W[l] += self.eta * np.outer(d[l], e[l - 1])
            self.b[l] += self.eta * d[l]
        return e
