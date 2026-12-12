"""Capas con campos receptivos locales y pesos propios por neurona (conectividad local, sin pesos
compartidos), en tasas.

Cada capa es una grilla retinotópica de posiciones; en cada posición hay C neuronas, cada una con
su propio parche de la capa de abajo y sus propios pesos. No hay convolución: dos neuronas en
posiciones distintas no comparten pesos (las neuronas reales no pueden; Pogodin et al. 2021).

Modos de aprendizaje:
  bp     gradiente exacto del error cuadrático de una lectura lineal (referencia, con etiqueta)
  lpl    LPL por capa, sin etiqueta (Halvagal y Zenke 2023): término predictivo (el apical lleva
         la respuesta de la propia neurona a la vista anterior del mismo objeto), hebbiano
         normalizado por la varianza propia y decorrelación por inhibición lateral entre las C
         neuronas de la misma posición (local)
  fixed  pesos al azar (reservorio local)
  burst  regla de ráfagas en valor esperado (la misma de rate.RateNet, ganancia unitaria):
         enseñanza en el apical de la salida; cada oculta recibe por su apical las desviaciones
         de ráfagas de arriba a través de un feedback fijo al azar con la misma conectividad
         local que W (sin transporte de pesos): u = B^T d_arriba, p = sig(alpha h u + logit pb),
         d = (p - pb) z, h = gain (1 - z) (SST local según la tasa propia)
  fa     límite lineal de la anterior (alineamiento de feedback con compuerta f')
  burst_lin   (H3a) la de ráfagas con la SST de cada capa dividiendo el apical por su RMS, para
              que la probabilidad de ráfaga trabaje en su régimen lineal (amplitud kappa)
  burst_sym   (H3c) meseta lineal con punto de trabajo simétrico (pb 0.5) y amplitud amp:
              p = clip(pb + amp h u); la plasticidad usa (p - pb) z / amp (la tasa de aprendizaje
              absorbe 1 / amp). Sin recorte mientras |h u| <= 0.5 / amp
  burst_plat  (H3b) meseta lineal recortada: p = pb + pb (1 - pb) alpha h u, en [0, 1]; con
              alpha pb (1 - pb) = 1 reproduce fa mientras no recorta

Adaptación de la entrada (adapt): cada píxel transmite su desvío respecto de su media móvil,
dividido por su desvío móvil (adaptación de luminancia y de contraste, local a cada línea).
"""
from __future__ import annotations

import numpy as np


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def grid_layer(in_hw, in_c, patch, stride, C):
    """Índices de entrada de cada neurona. Devuelve (idx (n_out, fan_in), out_hw)."""
    H, W = in_hw
    oh = (H - patch) // stride + 1; ow = (W - patch) // stride + 1
    rows = []
    for i in range(oh):
        for j in range(ow):
            ys = np.arange(i * stride, i * stride + patch); xs = np.arange(j * stride, j * stride + patch)
            pos = (ys[:, None] * W + xs[None, :]).ravel()
            base = (pos[:, None] * in_c + np.arange(in_c)[None, :]).ravel()
            for _ in range(C):
                rows.append(base)
    return np.array(rows, np.int64), (oh, ow)


class LocalNet:
    """specs: lista de (patch, stride, C) por capa, sobre una imagen (H, W) de 1 canal.
    n_out: clases de la lectura (sólo bp la entrena; en los otros modos se mide con la sonda)."""

    def __init__(self, img_hw, specs, mode="lpl", n_out=10, eta=0.01, lam1=1.0, lam2=1.0,
                 tau=0.001, gain=4.0, seed=0, terms=("pred", "hebb", "dec"), eps=1e-3,
                 adapt=True, alpha=4.76, pb=0.3, homeo=0.0, rho=0.2, kappa=0.5, tau_lin=0.01, amp=0.125):
        rng = np.random.default_rng(seed)
        self.mode, self.eta, self.lam1, self.lam2, self.tau, self.gain = mode, eta, lam1, lam2, tau, gain
        self.terms, self.eps, self.adapt = set(terms), eps, adapt
        self.idx, self.W, self.b, self.C, self.n = [], [], [], [], [img_hw[0] * img_hw[1]]
        hw, c = img_hw, 1
        for patch, stride, C in specs:
            idx, hw = grid_layer(hw, c, patch, stride, C)
            self.idx.append(idx); self.C.append(C)
            fan = idx.shape[1]
            self.W.append((rng.standard_normal(idx.shape) / np.sqrt(fan)).astype(np.float32))
            self.b.append(np.zeros(len(idx), np.float32))
            self.n.append(len(idx)); c = C
        self.L = len(specs)
        self.Wout = np.zeros((n_out, self.n[-1]), np.float32); self.bout = np.zeros(n_out, np.float32)
        self.zbar = [np.full(n, 0.12, np.float32) for n in self.n[1:]]
        self.var = [np.full(n, 0.01, np.float32) for n in self.n[1:]]
        self.Q = [np.zeros((n // C, C, C), np.float32) for n, C in zip(self.n[1:], self.C)]
        self.xbar = np.full(self.n[0], 0.45, np.float32); self.xvar = np.full(self.n[0], 0.06, np.float32)
        # feedback fijo al azar: misma conectividad local que W, valores independientes
        self.B = [(rng.standard_normal(w.shape) / np.sqrt(w.shape[1])).astype(np.float32) for w in self.W]
        self.Wo = (rng.standard_normal((n_out, self.n[-1])) / np.sqrt(self.n[-1])).astype(np.float32)
        self.bo = np.zeros(n_out, np.float32)
        self.Bo = (rng.standard_normal((n_out, self.n[-1])) / np.sqrt(self.n[-1])).astype(np.float32)
        self.alpha, self.pb, self.lpb = alpha, pb, float(np.log(pb / (1 - pb)))
        # homeostasis intrínseca por neurona: el sesgo lleva la tasa media propia a rho
        self.homeo, self.rho = homeo, rho
        # H3a: RMS móvil del argumento apical por capa (la SST de la capa lo divide)
        self.kappa, self.tau_lin = kappa, tau_lin
        self.amp = amp            # H3c: amplitud de la meseta (el error entra sin recorte si |h u| <= (1 - pb) / amp)
        self.arms = [1.0] * (self.L + 1)

    def synapses(self):
        return int(sum(w.size for w in self.W))

    def _input(self, x):
        x = np.asarray(x, np.float32).ravel()
        return (x - self.xbar) / np.sqrt(self.xvar + 1e-3) if self.adapt else x

    def forward(self, x):
        z = [self._input(x)]
        for l in range(self.L):
            a = np.einsum("ij,ij->i", self.W[l], z[-1][self.idx[l]]) + self.b[l]
            z.append(_sig(self.gain * a - 2.0).astype(np.float32))
        return z

    def codes(self, x):
        return self.forward(x)[1:]

    def predict(self, x):
        return int(np.argmax(self.Wout @ self.forward(x)[-1] + self.bout))

    def _adapt_stats(self, x):
        if self.adapt:
            x = np.asarray(x, np.float32).ravel()
            self.xbar += self.tau * (x - self.xbar)
            self.xvar += self.tau * ((x - self.xbar) ** 2 - self.xvar)

    def step_bp(self, x, target):
        """Un ejemplo con etiqueta: gradiente exacto (lectura lineal y capas locales)."""
        self._adapt_stats(x)
        z = self.forward(x)
        y = self.Wout @ z[-1] + self.bout
        dy = target - y
        g = self.Wout.T @ dy
        self.Wout += self.eta * np.outer(dy, z[-1]); self.bout += self.eta * dy
        if self.mode != "bp":
            return
        for l in range(self.L - 1, -1, -1):
            d = g * self.gain * z[l + 1] * (1 - z[l + 1])
            if l > 0:
                g = np.bincount(self.idx[l].ravel(), weights=(self.W[l] * d[:, None]).ravel(),
                                minlength=self.n[l]).astype(np.float32)
            self.W[l] += self.eta * d[:, None] * z[l][self.idx[l]]
            self.b[l] += self.eta * d

    def predict_out(self, x):
        z = self.forward(x)[-1]
        return int(np.argmax(self.Wo @ z + self.bo))

    def _burst_p(self, a, l, update):
        """Probabilidad de ráfaga a partir del argumento apical a = alpha h u (capa l; l = L es la
        salida). burst: sigmoide; burst_lin (H3a): la SST divide el apical de la capa por su
        RMS para dejarlo en el régimen lineal (amplitud kappa); burst_plat (H3b): meseta lineal
        recortada, p = pb + pb (1 - pb) a."""
        if self.mode == "burst_plat":
            return np.clip(self.pb + self.pb * (1 - self.pb) * a, 0.0, 1.0)
        if self.mode == "burst_sym":
            # a llega como alpha h u; x = h u es la proyección del error (como fa)
            return np.clip(self.pb + self.amp * a / self.alpha, 0.0, 1.0)
        if self.mode == "burst_lin":
            r = self.arms[l]
            if update:
                self.arms[l] = r + self.tau_lin * (float(np.sqrt(np.mean(a * a))) - r)
            a = a * self.kappa / (r + 1e-6)
        return _sig(a + self.lpb)

    def _deltas(self, z, target, mode, update=False):
        """Señales de plasticidad de la salida y de cada capa (en valor esperado)."""
        zo = _sig(self.gain * (self.Wo @ z[-1] + self.bo) - 2.0)
        fpo = self.gain * zo * (1 - zo)
        if mode in ("fa", "bp"):
            do = (target - zo) * fpo
        else:
            do = (self._burst_p(self.alpha * self.gain * (1 - zo) * (target - zo), self.L, update) - self.pb) * zo
            if mode == "burst_sym":
                do = do / self.amp
        ds = [None] * self.L
        u = (self.Wo if mode == "bp" else self.Bo).T @ do
        for l in range(self.L - 1, -1, -1):
            zl = z[l + 1]
            if mode in ("fa", "bp"):
                d = u * self.gain * zl * (1 - zl)
            else:
                d = (self._burst_p(self.alpha * self.gain * (1 - zl) * u, l, update) - self.pb) * zl
                if mode == "burst_sym":
                    d = d / self.amp
            ds[l] = d
            if l > 0:
                M = self.W[l] if mode == "bp" else self.B[l]
                u = np.bincount(self.idx[l].ravel(), weights=(M * d[:, None]).ravel(),
                                minlength=self.n[l]).astype(np.float32)
        return do, ds

    def step_sup(self, x, target):
        """Un ejemplo con etiqueta (fa, burst, burst_lin, burst_plat): enseñanza sólo en la salida."""
        self._adapt_stats(x)
        z = self.forward(x)
        do, ds = self._deltas(z, target, self.mode, update=True)
        self.Wo += self.eta * np.outer(do, z[-1]); self.bo += self.eta * do
        for l in range(self.L - 1, -1, -1):
            d = ds[l]
            self.W[l] += self.eta * d[:, None] * z[l][self.idx[l]]
            self.b[l] += self.eta * d
            if self.homeo:
                zl = z[l + 1]
                self.zbar[l] += self.tau * (zl - self.zbar[l])
                self.b[l] -= self.homeo * (self.zbar[l] - self.rho)

    def clipping(self, x, target):
        """Razón entre la norma de la señal de la regla y la de fa, en la salida y en cada capa,
        en el mismo estado (medida del recorte)."""
        z = self.forward(x)
        do, d = self._deltas(z, target, self.mode)
        dof, df = self._deltas(z, target, "fa")
        r = [float(np.linalg.norm(do) / (np.linalg.norm(dof) + 1e-12))]
        return r + [float(np.linalg.norm(a) / (np.linalg.norm(b) + 1e-12)) for a, b in zip(d, df)]

    def alignment(self, x, target, ref="bp"):
        """Coseno por capa entre el cambio que pide la regla y el de la referencia (bp: gradiente
        exacto; fa: alineamiento de feedback con el mismo B) en el mismo estado (no aprende)."""
        z = self.forward(x)
        _, d = self._deltas(z, target, self.mode)
        _, g = self._deltas(z, target, ref)
        return [float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)) for a, b in zip(d, g)]

    def pair_step(self, v1, v2):
        """Dos vistas del mismo objeto, sin etiqueta: LPL por capa."""
        self._adapt_stats(v2)
        z1 = self.forward(v1); z2 = self.forward(v2)
        for l in range(self.L):
            z, x = z2[l + 1], z2[l][self.idx[l]]
            C = self.C[l]
            fp = self.gain * z * (1 - z)
            c = z - self.zbar[l]
            sd = np.sqrt(self.var[l] + self.eps)
            sig = np.zeros_like(z)
            if "pred" in self.terms:
                sig += z1[l + 1] - z
            if "hebb" in self.terms:
                sig += self.lam1 * c / (self.var[l] + self.eps)
            cn = (c / sd).reshape(-1, C)
            if "dec" in self.terms:
                sig -= self.lam2 * np.einsum("pij,pj->pi", self.Q[l], cn).ravel() / sd
            d = sig * fp
            self.W[l] += self.eta * d[:, None] * x
            self.b[l] += self.eta * d
            self.zbar[l] += self.tau * (z - self.zbar[l])
            self.var[l] += self.tau * (c * c - self.var[l])
            Cm = np.einsum("pi,pj->pij", cn, cn)
            Cm[:, np.arange(C), np.arange(C)] = 0.0
            self.Q[l] += self.tau * (Cm - self.Q[l])
