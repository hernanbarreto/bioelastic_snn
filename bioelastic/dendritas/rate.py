"""Versión de tasas (valor esperado) de la misma red, y su techo con retropropagación.

Sirve para separar las causas: lo que falla en la red de spikes y no acá es ruido de spikes;
lo que falla acá también es la regla (o el alineamiento del feedback).

  e_l = f(W_l e_{l-1} + b_l)          tasa de eventos (f: sigmoide de tasa máxima 1)
  salida: p_k = sigmoide(alpha g (y_k - e_k) + logit pb)          enseñanza en el apical
  oculta: u_l - c = Y_l (b_{l+1} - pb e_{l+1}),  p_l = sigmoide(alpha h_l (u_l - c) + logit pb)
  regla:  dW_l = eta (p_l - pb) e_l  e_{l-1}^T      (ráfagas menos pb por eventos)

Y ~ N(0, y0^2 / n_l), la escala de W_{l+1}^T. Con alpha pb (1 - pb) = 1 la regla tiene, en su
régimen lineal, la misma escala que el gradiente (ganancia unitaria).
h_l es la ganancia apical. gate="fp": h = gain (1 - e), el SST local que deriva el apical
según la tasa propia (así e h = f'); gate="e": h = 1 (sin ese SST).

mode="bp": la misma arquitectura con el gradiente exacto del error cuadrático (referencia).
mode="fa": el límite lineal (alineamiento de feedback con compuerta f').
mode="fixed": sólo aprende la salida (reservorio al azar).
fb="kp": Y aprende con el mismo producto local que W (Kolen-Pollack) y ambos decaen.
"""
from __future__ import annotations

import numpy as np


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class RateNet:
    def __init__(self, sizes, mode="burst", eta=0.05, alpha=4.76, g=1.0, pb=0.3, y0=1.0,
                 seed=0, gain=4.0, gate="fp", fb="random", decay=0.0, eta_layers=None,
                 credit_noise=0.0):
        rng = np.random.default_rng(seed)
        self.sizes, self.mode, self.eta, self.alpha, self.g, self.pb = sizes, mode, eta, alpha, g, pb
        self.gain, self.gate, self.fb, self.decay = gain, gate, fb, decay
        L = len(sizes) - 1; self.L = L
        f32 = np.float32
        self.W = [None] + [(rng.standard_normal((sizes[l], sizes[l - 1])) / np.sqrt(sizes[l - 1])).astype(f32)
                           for l in range(1, L + 1)]
        self.b = [None] + [np.zeros(sizes[l], f32) for l in range(1, L + 1)]
        self.Y = [None] + [(rng.standard_normal((sizes[l], sizes[l + 1])) * y0 / np.sqrt(sizes[l])).astype(f32)
                           for l in range(1, L)]
        self.lpb = np.log(pb / (1 - pb))
        self.eta_l = eta_layers or [1.0] * (L + 1)
        # diagnóstico: ruido gaussiano en la señal de crédito de cada capa (desvío relativo a
        # su norma), para medir cuánta correlación hace falta (umbral de señal)
        self.credit_noise = credit_noise
        self._nrng = np.random.default_rng(seed + 777)

    def forward(self, x):
        e = [np.asarray(x, self.W[1].dtype)]
        for l in range(1, self.L + 1):
            e.append(_sig(self.gain * (self.W[l] @ e[-1] + self.b[l]) - 2.0).astype(self.W[l].dtype))
        return e

    def predict(self, x):
        return int(np.argmax(self.forward(x)[-1]))

    def codes(self, x):
        return self.forward(x)[1:-1]

    def deltas(self, e, target, mode=None):
        mode = mode or self.mode
        L = self.L
        d = [None] * (L + 1)
        fp = lambda a: self.gain * a * (1 - a)
        if mode == "bp":
            d[L] = (target - e[L]) * fp(e[L])
            for l in range(L - 1, 0, -1):
                d[l] = (self.W[l + 1].T @ d[l + 1]) * fp(e[l])
        elif mode == "fa":                  # límite lineal de la regla: alineamiento de feedback
            d[L] = (target - e[L]) * fp(e[L])
            for l in range(L - 1, 0, -1):
                d[l] = (self.Y[l] @ d[l + 1]) * fp(e[l])
        else:
            h = self.gain * (1 - e[L]) if self.gate == "fp" else 1.0
            p = _sig(self.alpha * h * self.g * (target - e[L]) + self.lpb)
            d[L] = self._noisy((p - self.pb) * e[L])
            for l in range(L - 1, 0, -1):
                h = self.gain * (1 - e[l]) if self.gate == "fp" else 1.0
                p = _sig(self.alpha * h * (self.Y[l] @ d[l + 1]) + self.lpb)
                d[l] = self._noisy((p - self.pb) * e[l])
        return d

    def _noisy(self, d):
        if not self.credit_noise:
            return d
        rms = np.sqrt(np.mean(d ** 2)) + 1e-12
        return d + self.credit_noise * rms * self._nrng.standard_normal(d.shape).astype(d.dtype)

    def alignment(self, x, target):
        """Coseno, por capa oculta, entre el cambio que pide la regla local y el gradiente
        exacto en el mismo estado (diagnóstico: no se usa para aprender)."""
        e = self.forward(x)
        d, g = self.deltas(e, target), self.deltas(e, target, "bp")
        return [float(d[l] @ g[l] / (np.linalg.norm(d[l]) * np.linalg.norm(g[l]) + 1e-12))
                for l in range(1, self.L)]

    def step(self, x, target):
        e = self.forward(x)
        L = self.L
        d = self.deltas(e, target)
        first = L if self.mode == "fixed" else 1
        for l in range(first, L + 1):
            eta = self.eta * self.eta_l[l]
            if self.decay:
                self.W[l] *= (1 - eta * self.decay)
            self.W[l] += eta * np.outer(d[l], e[l - 1])
            self.b[l] += eta * d[l]
            if self.fb == "kp" and l > 1 and self.mode in ("burst", "fa"):
                if self.decay:
                    self.Y[l - 1] *= (1 - eta * self.decay)
                self.Y[l - 1] += eta * np.outer(e[l - 1], d[l])
        return e


class LPLNet:
    """Aprendizaje local y predictivo por capa (tasas), sin etiqueta.

    Cada capa es una lámina de piramidales de dos compartimentos: el basal recibe la capa de
    abajo; el apical lleva la predicción de la propia neurona, su actividad en la vista anterior
    del mismo objeto (Urbanczik y Senn 2014: la dendrita predice al soma). La plasticidad basal de
    cada capa sigue a LPL (Halvagal y Zenke 2023), con señales sólo de la neurona y su sinapsis:

      dW_ij = eta f'(a_i) x_j [ (zpred_i - z_i)                     predictivo (apical - soma)
                              + lam1 (z_i - zbar_i) / (var_i + eps)  hebbiano (evita colapso)
                              - lam2 sum_k Q_ik (z_k - zbar_k) ]     decorrelación (lateral)

    zbar, var: medias móviles de la propia neurona. Q: inhibición lateral cuyo peso aprende la
    correlación (anti-hebbiana), así la decorrelación es local. Nada viaja entre capas hacia
    abajo: cada capa aprende con su objetivo propio. pair_step(v1, v2): dos vistas del mismo
    objeto; el término predictivo usa la vista 1 como predicción de la 2 (sólo dentro del objeto).
    terms: subconjunto de {"pred", "hebb", "dec"} (ablaciones).
    """

    def __init__(self, sizes, eta=0.01, lam1=1.0, lam2=1.0, tau=0.001, gain=4.0, seed=0,
                 terms=("pred", "hebb", "dec"), eps=1e-3, center=False):
        rng = np.random.default_rng(seed)
        self.sizes, self.eta, self.lam1, self.lam2, self.tau, self.gain = sizes, eta, lam1, lam2, tau, gain
        self.terms, self.eps = set(terms), eps
        L = len(sizes) - 1; self.L = L
        f32 = np.float32
        self.W = [None] + [(rng.standard_normal((sizes[l], sizes[l - 1])) / np.sqrt(sizes[l - 1])).astype(f32)
                           for l in range(1, L + 1)]
        self.b = [None] + [np.zeros(sizes[l], f32) for l in range(1, L + 1)]
        self.zbar = [None] + [np.full(sizes[l], 0.12, f32) for l in range(1, L + 1)]
        self.var = [None] + [np.full(sizes[l], 0.01, f32) for l in range(1, L + 1)]
        self.Q = [None] + [np.zeros((sizes[l], sizes[l]), f32) for l in range(1, L + 1)]
        # center: cada línea presináptica transmite su desvío respecto de su media móvil
        # (adaptación presináptica, como la de la retina); la media de la entrada es local a cada
        # píxel y la de las capas es zbar, que ya lleva cada neurona.
        self.center = center
        self.xbar = np.full(sizes[0], 0.5, f32)

    def _pre(self, e, l):
        if not self.center:
            return e
        return e - (self.xbar if l == 1 else self.zbar[l - 1])

    def forward(self, x):
        e = [np.asarray(x, np.float32)]; pre = []
        for l in range(1, self.L + 1):
            pre.append(self._pre(e[-1], l))
            e.append(_sig(self.gain * (self.W[l] @ pre[-1] + self.b[l]) - 2.0).astype(np.float32))
        self._last_pre = pre
        return e

    def codes(self, x):
        return self.forward(x)[1:]

    def pair_step(self, v1, v2):
        z1 = self.forward(v1)                 # la predicción apical: la vista anterior
        z2 = self.forward(v2)
        pre = self._last_pre
        if self.center:
            self.xbar += self.tau * (z2[0] - self.xbar)
        for l in range(1, self.L + 1):
            z, x = z2[l], pre[l - 1]
            fp = self.gain * z * (1 - z)
            c = z - self.zbar[l]
            sig = np.zeros_like(z)
            if "pred" in self.terms:
                sig += z1[l] - z
            if "hebb" in self.terms:
                sig += self.lam1 * c / (self.var[l] + self.eps)
            if "dec" in self.terms:      # sobre correlaciones (normalizadas por el desvío)
                sd = np.sqrt(self.var[l] + self.eps)
                sig -= self.lam2 * (self.Q[l] @ (c / sd)) / sd
            d = sig * fp
            self.W[l] += self.eta * np.outer(d, x)
            self.b[l] += self.eta * d
            # estadísticas propias y covarianza lateral (anti-hebbiana), con fuga
            self.zbar[l] += self.tau * (z - self.zbar[l])
            self.var[l] += self.tau * (c * c - self.var[l])
            cn = c / np.sqrt(self.var[l] + self.eps)
            C = np.outer(cn, cn); np.fill_diagonal(C, 0.0)
            self.Q[l] += self.tau * (C - self.Q[l])
        return z2
